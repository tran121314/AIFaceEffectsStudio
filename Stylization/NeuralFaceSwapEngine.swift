import Foundation
import CoreML
import CoreVideo
import CoreGraphics
import simd

/// Frame-synchronized 256x256 output packet produced by HyperSwap-1A-256 on Apple Metal GPU.
/// Pairs the exact source camera frame & 5-point Umeyama pose with the 256x256 RGBA neural patch
/// (where Alpha carries HyperSwap's built-in neural face/hair/glasses occlusion mask) so there is
/// zero pose/blink/mouth lag between camera and swapped face.
public struct NeuralSwappedPatch: @unchecked Sendable {
    public let width: Int
    public let height: Int
    /// Contiguous 256x256x4 RGBA8 bytes: RGB = swapped face, A = neural occlusion mask.
    public let rgbaBytes: [UInt8]
    public let inferenceTimeMs: Double
    public let maskID: UUID
    public let sourcePixelBuffer: CVPixelBuffer?
    public let liveFace: TrackedFace?
    public let matrix256: AffineMatrix2x3
    public let captureTimestamp: TimeInterval

    public init(
        width: Int = 256,
        height: Int = 256,
        rgbaBytes: [UInt8],
        inferenceTimeMs: Double,
        maskID: UUID,
        sourcePixelBuffer: CVPixelBuffer? = nil,
        liveFace: TrackedFace? = nil,
        matrix256: AffineMatrix2x3 = .identity,
        captureTimestamp: TimeInterval = 0
    ) {
        self.width = width
        self.height = height
        self.rgbaBytes = rgbaBytes
        self.inferenceTimeMs = inferenceTimeMs
        self.maskID = maskID
        self.sourcePixelBuffer = sourcePixelBuffer
        self.liveFace = liveFace
        self.matrix256 = matrix256
        self.captureTimestamp = captureTimestamp
    }
}

/// Native Apple CoreML HyperSwap-256 Engine:
/// - Uses `.cpuAndGPU` (FaceFusion's proven Apple Silicon MLProgram setting) so 1024-ch layers
///   execute on Metal MPSGraph FP16 (~20-35ms) instead of falling back to CPU (3000ms).
/// - Zero-allocation `MLPredictionOptions.outputBackings` reusing a persistent `[1, 4, 256, 256]` buffer.
/// - Outputs full 256x256 RGB + built-in neural occlusion mask (4x pixel density vs 128x128).
public final class NeuralFaceSwapEngine: @unchecked Sendable {
    public static let patchSize: Int = 256

    private let inferenceQueue = DispatchQueue(label: "com.aifaceeffects.neural.hyperswap256", qos: .userInteractive)
    private let aligner = UmeyamaAligner()
    private let modelManager: ModelManager
    private let lock = NSLock()

    private var arcFaceModel: MLModel?
    private var hyperSwapModel: MLModel?
    private var isBusy: Bool = false
    private var reusableCrop256: CVPixelBuffer?
    private var reusableOutputBacking: MLMultiArray?

    private var cachedLatentArray: MLMultiArray?
    private var cachedLatentMaskID: UUID?

    public var preferMetalGPU: Bool = true
    public private(set) var isReady: Bool = false
    public private(set) var loadStatusMessage: String = "Compiling CoreML GPU Plan..."

    public init(modelManager: ModelManager = .shared) {
        self.modelManager = modelManager
        self.reusableOutputBacking = try? MLMultiArray(shape: [1, 4, 256, 256], dataType: .float32)
        loadModelsAsync()
    }

    private func makeOptimalConfiguration() -> MLModelConfiguration {
        let config = MLModelConfiguration()
        // CRITICAL: .cpuAndGPU runs FP16 MLProgram on Apple Metal MPSGraph without ANE SRAM spill -> CPU fallback.
        config.computeUnits = preferMetalGPU ? .cpuAndGPU : .all
        config.allowLowPrecisionAccumulationOnGPU = true
        return config
    }

    public func reloadModels() {
        lock.lock()
        isReady = false
        arcFaceModel = nil
        hyperSwapModel = nil
        loadStatusMessage = "Reloading HyperSwap-256 GPU Plan..."
        lock.unlock()
        loadModelsAsync()
    }

    private func updateLoadedState(arc: MLModel?, swap: MLModel?, ready: Bool, message: String) {
        lock.lock()
        self.arcFaceModel = arc
        self.hyperSwapModel = swap
        self.isReady = ready
        self.loadStatusMessage = message
        lock.unlock()
    }

    private func loadModelsAsync() {
        let arcURL = modelManager.resolveCompiledModelURL(resourceName: "ArcFaceEmbedder")
        let swapURL = modelManager.resolveCompiledModelURL(resourceName: "HyperSwap256")

        guard let arcURL, let swapURL else {
            updateLoadedState(arc: nil, swap: nil, ready: false, message: "CoreML HyperSwap-256 models not found.")
            return
        }

        let config = makeOptimalConfiguration()
        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            do {
                let arc = try await MLModel.load(contentsOf: arcURL, configuration: config)
                let swap = try await MLModel.load(contentsOf: swapURL, configuration: config)
                self.updateLoadedState(arc: arc, swap: swap, ready: true, message: "HyperSwap-256 Metal GPU Active")
            } catch {
                let fallback = MLModelConfiguration()
                fallback.computeUnits = .all
                fallback.allowLowPrecisionAccumulationOnGPU = true
                do {
                    let arc = try await MLModel.load(contentsOf: arcURL, configuration: fallback)
                    let swap = try await MLModel.load(contentsOf: swapURL, configuration: fallback)
                    self.updateLoadedState(arc: arc, swap: swap, ready: true, message: "HyperSwap-256 CoreML Active")
                } catch {
                    self.updateLoadedState(arc: nil, swap: nil, ready: false, message: "Neural load error: \(error.localizedDescription)")
                }
            }
        }
    }

    public func ensureLoadedSync() -> Bool {
        lock.lock()
        if isReady {
            lock.unlock()
            return true
        }
        lock.unlock()

        guard let arcURL = modelManager.resolveCompiledModelURL(resourceName: "ArcFaceEmbedder"),
              let swapURL = modelManager.resolveCompiledModelURL(resourceName: "HyperSwap256") else {
            return false
        }
        let config = makeOptimalConfiguration()
        do {
            let loadedArc = try MLModel(contentsOf: arcURL, configuration: config)
            let loadedSwap = try MLModel(contentsOf: swapURL, configuration: config)
            updateLoadedState(arc: loadedArc, swap: loadedSwap, ready: true, message: "HyperSwap-256 Metal GPU Active")
            return true
        } catch {
            return false
        }
    }

    /// Computes the 512-D L2-normalized ArcFace identity vector once when importing a source face photo.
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

    /// Non-blocking real-time inference: drops request immediately if GPU is busy with the previous frame.
    /// Pairs the exact `pixelBuffer` and `m256` with the output patch for zero-lag synchronized rendering.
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
        let m256 = aligner.estimateSimilarity(source5: kps5, targetSize: Self.patchSize)

        inferenceQueue.async { [weak self] in
            guard let self else { return }
            defer {
                self.lock.lock()
                self.isBusy = false
                self.lock.unlock()
            }

            let t0 = CFAbsoluteTimeGetCurrent()
            guard let crop256 = self.aligner.warpCropToPixelBuffer(
                from: pixelBuffer,
                forwardMatrix: m256,
                outputSize: Self.patchSize,
                reusableOutput: self.reusableCrop256
            ) else { return }
            self.reusableCrop256 = crop256

            guard let rgba = self.runHyperSwapLocked(crop256: crop256, maskID: mask.id, latent512: mask.sourceLatent512) else {
                return
            }
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            completion(NeuralSwappedPatch(
                width: Self.patchSize,
                height: Self.patchSize,
                rgbaBytes: rgba,
                inferenceTimeMs: elapsedMs,
                maskID: mask.id,
                sourcePixelBuffer: pixelBuffer,
                liveFace: liveFace,
                matrix256: m256,
                captureTimestamp: liveFace.timestamp
            ))
        }
    }

    /// Synchronous 256x256 swap for offline Photo Mode & Video Mode frame-accurate export.
    public func swapFaceSync(
        cgImage: CGImage,
        face: TrackedFace,
        mask: CustomCharacterMask
    ) -> (rgba256: [UInt8], matrix256: AffineMatrix2x3)? {
        guard mask.sourceLatent512.count == 512, ensureLoadedSync() else { return nil }
        guard let kps5 = aligner.extractFiveKeypoints(from: face, imageWidth: cgImage.width, imageHeight: cgImage.height) else {
            return nil
        }
        let m256 = aligner.estimateSimilarity(source5: kps5, targetSize: Self.patchSize)
        guard let crop256 = aligner.warpCropCGImageToPixelBuffer(cgImage: cgImage, forwardMatrix: m256, outputSize: Self.patchSize),
              let rgba = runHyperSwapLocked(crop256: crop256, maskID: mask.id, latent512: mask.sourceLatent512) else {
            return nil
        }
        return (rgba, m256)
    }

    private func runHyperSwapLocked(crop256: CVPixelBuffer, maskID: UUID, latent512: [Float]) -> [UInt8]? {
        lock.lock()
        let model = hyperSwapModel
        let backing = reusableOutputBacking
        lock.unlock()
        guard let model else { return nil }

        let latentMulti: MLMultiArray
        if cachedLatentMaskID == maskID, let existing = cachedLatentArray {
            latentMulti = existing
        } else {
            guard let arr = try? MLMultiArray(shape: [1, 512], dataType: .float32) else { return nil }
            for i in 0..<512 {
                arr[[0, NSNumber(value: i)]] = NSNumber(value: latent512[i])
            }
            cachedLatentArray = arr
            cachedLatentMaskID = maskID
            latentMulti = arr
        }

        do {
            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "targetFace": MLFeatureValue(pixelBuffer: crop256),
                "sourceLatent": MLFeatureValue(multiArray: latentMulti)
            ])
            let options = MLPredictionOptions()
            if let backing {
                options.outputBackings = ["swappedRGBA": backing]
            }
            let prediction = try model.prediction(from: provider, options: options)
            guard let outMulti = prediction.featureValue(for: "swappedRGBA")?.multiArrayValue else {
                return nil
            }
            return convertNCHW4ToRGBA8(outMulti)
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

    private func convertNCHW4ToRGBA8(_ array: MLMultiArray) -> [UInt8]? {
        let h = Self.patchSize
        let w = Self.patchSize
        let pixelCount = h * w
        guard array.count >= 4 * pixelCount else { return nil }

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
            let aPlane = base + cStride * 3
            for y in 0..<h {
                let rowOff = y * yStride
                let outRow = y * w * 4
                for x in 0..<w {
                    let idx = rowOff + x * xStride
                    let outIdx = outRow + x * 4
                    rgba[outIdx]     = UInt8(clamping: Int(Float(rPlane[idx]) * 255.0 + 0.5))
                    rgba[outIdx + 1] = UInt8(clamping: Int(Float(gPlane[idx]) * 255.0 + 0.5))
                    rgba[outIdx + 2] = UInt8(clamping: Int(Float(bPlane[idx]) * 255.0 + 0.5))
                    rgba[outIdx + 3] = UInt8(clamping: Int(Float(aPlane[idx]) * 255.0 + 0.5))
                }
            }
            return rgba
        } else if array.dataType == .float32 {
            let base = array.dataPointer.assumingMemoryBound(to: Float.self)
            let rPlane = base
            let gPlane = base + cStride
            let bPlane = base + cStride * 2
            let aPlane = base + cStride * 3
            for y in 0..<h {
                let rowOff = y * yStride
                let outRow = y * w * 4
                for x in 0..<w {
                    let idx = rowOff + x * xStride
                    let outIdx = outRow + x * 4
                    rgba[outIdx]     = UInt8(clamping: Int(rPlane[idx] * 255.0 + 0.5))
                    rgba[outIdx + 1] = UInt8(clamping: Int(gPlane[idx] * 255.0 + 0.5))
                    rgba[outIdx + 2] = UInt8(clamping: Int(bPlane[idx] * 255.0 + 0.5))
                    rgba[outIdx + 3] = UInt8(clamping: Int(aPlane[idx] * 255.0 + 0.5))
                }
            }
            return rgba
        }

        return nil
    }
}
