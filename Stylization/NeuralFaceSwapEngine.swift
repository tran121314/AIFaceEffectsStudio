import Foundation
import CoreML
import CoreVideo
import CoreGraphics
import simd

/// Output packet produced asynchronously by the Apple Neural Engine InSwapper-128 generator.
public struct NeuralSwappedPatch: @unchecked Sendable {
    public let width: Int = 128
    public let height: Int = 128
    /// Contiguous 128x128x4 RGBA8 bytes ready for direct upload into reusable 128x128 MTLTexture.
    public let rgbaBytes: [UInt8]
    public let inferenceTimeMs: Double
    public let maskID: UUID
}

/// Native Apple CoreML Neural Engine (ANE) DeepFace Swapper implementing Apple's official MLModel best practices:
/// - Asynchronous `MLModel.load(contentsOf:configuration:)` so hardware ANE plan compilation never blocks threads.
/// - `.cpuAndNeuralEngine` dedicated ANE scheduling so CoreML never contends with the 60 FPS Metal GPU camera shaders.
/// - Zero-allocation `MLPredictionOptions.outputBackings` reusing a persistent `[1, 3, 128, 128]` output backing buffer.
/// - Supports on-device compiled models via `ModelManager.resolveCompiledModelURL`.
public final class NeuralFaceSwapEngine: @unchecked Sendable {
    private let inferenceQueue = DispatchQueue(label: "com.aifaceeffects.neural.inswapper", qos: .userInteractive)
    private let aligner = UmeyamaAligner()
    private let modelManager: ModelManager
    private let lock = NSLock()

    private var arcFaceModel: MLModel?
    private var inSwapperModel: MLModel?
    private var isBusy: Bool = false
    private var reusableCrop128: CVPixelBuffer?
    private var reusableOutputBacking: MLMultiArray?

    private var cachedLatentArray: MLMultiArray?
    private var cachedLatentMaskID: UUID?

    public var preferDedicatedANE: Bool = true
    public private(set) var isReady: Bool = false
    public private(set) var loadStatusMessage: String = "Compiling Neural Engine Plan..."

    public init(modelManager: ModelManager = .shared) {
        self.modelManager = modelManager
        self.reusableOutputBacking = try? MLMultiArray(shape: [1, 3, 128, 128], dataType: .float32)
        loadModelsAsync()
    }

    private func makeOptimalConfiguration() -> MLModelConfiguration {
        let config = MLModelConfiguration()
        // Dedicated ANE (.cpuAndNeuralEngine) leaves 100% of the Metal GPU free for 60 FPS MTKView rendering
        config.computeUnits = preferDedicatedANE ? .cpuAndNeuralEngine : .all
        config.allowLowPrecisionAccumulationOnGPU = true
        return config
    }

    public func reloadModels() {
        lock.lock()
        isReady = false
        arcFaceModel = nil
        inSwapperModel = nil
        loadStatusMessage = "Reloading Neural Engine Plan..."
        lock.unlock()
        loadModelsAsync()
    }

    private func loadModelsAsync() {
        let arcURL = modelManager.resolveCompiledModelURL(resourceName: "ArcFaceLatent")
        let swapURL = modelManager.resolveCompiledModelURL(resourceName: "InSwapper128")

        guard let arcURL, let swapURL else {
            lock.lock()
            isReady = false
            loadStatusMessage = "Neural CoreML models not found."
            lock.unlock()
            return
        }

        let config = makeOptimalConfiguration()
        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            do {
                async let loadedArc = MLModel.load(contentsOf: arcURL, configuration: config)
                async let loadedSwap = MLModel.load(contentsOf: swapURL, configuration: config)
                let (arc, swap) = try await (loadedArc, loadedSwap)

                self.lock.lock()
                self.arcFaceModel = arc
                self.inSwapperModel = swap
                self.isReady = true
                self.loadStatusMessage = "InSwapper-128 Dedicated ANE Active"
                self.lock.unlock()
            } catch {
                // Fallback to .all if a specific Simulator/device lacks ANE support for a subgraph
                let fallbackConfig = MLModelConfiguration()
                fallbackConfig.computeUnits = .all
                fallbackConfig.allowLowPrecisionAccumulationOnGPU = true
                do {
                    let arc = try await MLModel.load(contentsOf: arcURL, configuration: fallbackConfig)
                    let swap = try await MLModel.load(contentsOf: swapURL, configuration: fallbackConfig)
                    self.lock.lock()
                    self.arcFaceModel = arc
                    self.inSwapperModel = swap
                    self.isReady = true
                    self.loadStatusMessage = "InSwapper-128 ANE+GPU Active"
                    self.lock.unlock()
                } catch {
                    self.lock.lock()
                    self.isReady = false
                    self.loadStatusMessage = "Neural load error: \(error.localizedDescription)"
                    self.lock.unlock()
                }
            }
        }
    }

    /// Ensures models are loaded synchronously when called immediately during Photo/Video export or Face Import.
    public func ensureLoadedSync() -> Bool {
        lock.lock()
        if isReady {
            lock.unlock()
            return true
        }
        lock.unlock()

        guard let arcURL = modelManager.resolveCompiledModelURL(resourceName: "ArcFaceLatent"),
              let swapURL = modelManager.resolveCompiledModelURL(resourceName: "InSwapper128") else {
            return false
        }
        let config = makeOptimalConfiguration()
        do {
            let loadedArc = try MLModel(contentsOf: arcURL, configuration: config)
            let loadedSwap = try MLModel(contentsOf: swapURL, configuration: config)
            lock.lock()
            self.arcFaceModel = loadedArc
            self.inSwapperModel = loadedSwap
            self.isReady = true
            self.loadStatusMessage = "InSwapper-128 Dedicated ANE Active"
            lock.unlock()
            return true
        } catch {
            return false
        }
    }

    /// Computes the 512-D `inswapper` identity latent vector once when importing a source face photo.
    public func extractSourceLatent(cgImage: CGImage, face: TrackedFace) -> [Float]? {
        guard ensureLoadedSync() else { return nil }
        lock.lock()
        let model = arcFaceModel
        lock.unlock()
        guard let model else { return nil }

        guard let kps5 = aligner.extractFiveKeypoints(from: face, imageWidth: cgImage.width, imageHeight: cgImage.height) else {
            return nil
        }
        let m112 = aligner.estimateSimilarity(source5: kps5, targetSize: 112)
        guard let crop112 = aligner.warpCropCGImageToPixelBuffer(cgImage: cgImage, forwardMatrix: m112, outputSize: 112) else {
            return nil
        }

        do {
            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "faceImage": MLFeatureValue(pixelBuffer: crop112)
            ])
            let out = try model.prediction(from: provider)
            guard let multi = out.featureValue(for: "latent")?.multiArrayValue,
                  multi.count == 512 else {
                return nil
            }
            return readFloats(from: multi, count: 512)
        } catch {
            return nil
        }
    }

    /// Non-blocking real-time inference: drops request immediately if ANE is currently busy with the previous frame,
    /// keeping camera & Metal rendering locked at 60 FPS with zero frame queue buildup.
    public func submitRealtimeSwapIfIdle(
        pixelBuffer: CVPixelBuffer,
        liveFace: TrackedFace,
        mask: CustomCharacterMask,
        completion: @escaping @Sendable (NeuralSwappedPatch) -> Void
    ) {
        guard mask.sourceLatent512.count == 512 else { return }

        lock.lock()
        guard isReady, !isBusy else {
            lock.unlock()
            return
        }
        isBusy = true
        lock.unlock()

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        guard let kps5 = aligner.extractFiveKeypoints(from: liveFace, imageWidth: w, imageHeight: h) else {
            lock.lock()
            isBusy = false
            lock.unlock()
            return
        }
        let m128 = aligner.estimateSimilarity(source5: kps5, targetSize: 128)

        inferenceQueue.async { [weak self] in
            guard let self else { return }
            defer {
                self.lock.lock()
                self.isBusy = false
                self.lock.unlock()
            }

            let t0 = CFAbsoluteTimeGetCurrent()
            guard let crop128 = self.aligner.warpCropToPixelBuffer(
                from: pixelBuffer,
                forwardMatrix: m128,
                outputSize: 128,
                reusableOutput: self.reusableCrop128
            ) else { return }
            self.reusableCrop128 = crop128

            guard let rgba = self.runInSwapperLocked(crop128: crop128, maskID: mask.id, latent512: mask.sourceLatent512) else {
                return
            }
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            completion(NeuralSwappedPatch(rgbaBytes: rgba, inferenceTimeMs: elapsedMs, maskID: mask.id))
        }
    }

    /// Synchronous swap for offline Photo Mode & Video Mode frame-accurate export.
    public func swapFaceSync(
        cgImage: CGImage,
        face: TrackedFace,
        mask: CustomCharacterMask
    ) -> (rgba128: [UInt8], matrix128: AffineMatrix2x3)? {
        guard mask.sourceLatent512.count == 512, ensureLoadedSync() else { return nil }
        guard let kps5 = aligner.extractFiveKeypoints(from: face, imageWidth: cgImage.width, imageHeight: cgImage.height) else {
            return nil
        }
        let m128 = aligner.estimateSimilarity(source5: kps5, targetSize: 128)
        guard let crop128 = aligner.warpCropCGImageToPixelBuffer(cgImage: cgImage, forwardMatrix: m128, outputSize: 128),
              let rgba = runInSwapperLocked(crop128: crop128, maskID: mask.id, latent512: mask.sourceLatent512) else {
            return nil
        }
        return (rgba, m128)
    }

    private func runInSwapperLocked(crop128: CVPixelBuffer, maskID: UUID, latent512: [Float]) -> [UInt8]? {
        lock.lock()
        let model = inSwapperModel
        let backing = reusableOutputBacking
        lock.unlock()
        guard let model else { return nil }

        let latentMulti: MLMultiArray
        if cachedLatentMaskID == maskID, let existing = cachedLatentArray {
            latentMulti = existing
        } else {
            guard let arr = try? MLMultiArray(shape: [1, 512, 1, 1], dataType: .float32) else { return nil }
            for i in 0..<512 {
                arr[[0, NSNumber(value: i), 0, 0]] = NSNumber(value: latent512[i])
            }
            cachedLatentArray = arr
            cachedLatentMaskID = maskID
            latentMulti = arr
        }

        do {
            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "targetFace": MLFeatureValue(pixelBuffer: crop128),
                "sourceLatent": MLFeatureValue(multiArray: latentMulti)
            ])
            let options = MLPredictionOptions()
            if let backing {
                options.outputBackings = ["swappedFace": backing]
            }
            let prediction = try model.prediction(from: provider, options: options)
            guard let outMulti = prediction.featureValue(for: "swappedFace")?.multiArrayValue else {
                return nil
            }
            return convertNCHWMultiArrayToRGBA8(outMulti)
        } catch {
            return nil
        }
    }

    private func readFloats(from array: MLMultiArray, count: Int) -> [Float] {
        var result = [Float](repeating: 0, count: count)
        if array.dataType == .float32 {
            let ptr = array.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<count { result[i] = ptr[i] }
        } else if array.dataType == .float16 {
            let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<count { result[i] = Float(ptr[i]) }
        } else {
            for i in 0..<count { result[i] = array[i].floatValue }
        }
        return result
    }

    private func convertNCHWMultiArrayToRGBA8(_ array: MLMultiArray) -> [UInt8]? {
        let h = 128
        let w = 128
        let pixelCount = h * w
        guard array.count >= 3 * pixelCount else { return nil }

        let strides = array.strides.map { $0.intValue }
        let cStride = strides.count >= 4 ? strides[1] : pixelCount
        let yStride = strides.count >= 4 ? strides[2] : w
        let xStride = strides.count >= 4 ? strides[3] : 1

        var rgba = [UInt8](repeating: 255, count: pixelCount * 4)

        if array.dataType == .float16 {
            let base = array.dataPointer.assumingMemoryBound(to: Float16.self)
            let rPlane = base
            let gPlane = base + cStride
            let bPlane = base + cStride * 2
            for y in 0..<h {
                let rowOff = y * yStride
                let outRow = y * w * 4
                for x in 0..<w {
                    let idx = rowOff + x * xStride
                    let outIdx = outRow + x * 4
                    rgba[outIdx]     = UInt8(clamping: Int(Float(rPlane[idx]) * 255.0 + 0.5))
                    rgba[outIdx + 1] = UInt8(clamping: Int(Float(gPlane[idx]) * 255.0 + 0.5))
                    rgba[outIdx + 2] = UInt8(clamping: Int(Float(bPlane[idx]) * 255.0 + 0.5))
                }
            }
            return rgba
        } else if array.dataType == .float32 {
            let base = array.dataPointer.assumingMemoryBound(to: Float.self)
            let rPlane = base
            let gPlane = base + cStride
            let bPlane = base + cStride * 2
            for y in 0..<h {
                let rowOff = y * yStride
                let outRow = y * w * 4
                for x in 0..<w {
                    let idx = rowOff + x * xStride
                    let outIdx = outRow + x * 4
                    rgba[outIdx]     = UInt8(clamping: Int(rPlane[idx] * 255.0 + 0.5))
                    rgba[outIdx + 1] = UInt8(clamping: Int(gPlane[idx]) * 255.0 + 0.5))
                    rgba[outIdx + 2] = UInt8(clamping: Int(bPlane[idx] * 255.0 + 0.5))
                }
            }
            return rgba
        }

        return nil
    }
}
