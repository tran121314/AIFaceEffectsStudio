import Foundation
import CoreML
import CoreVideo
import CoreGraphics
import simd

/// Frame-synchronized 256x256 output packet produced by HyperSwap-1A-256 on Apple CoreML (ANE + Metal GPU).
/// Pairs the exact source camera frame & 5-point Umeyama pose with the 256x256 RGBA neural patch
/// (where Alpha carries HyperSwap's built-in neural face/hair/glasses occlusion mask).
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

/// Native Apple CoreML HyperSwap-256 Engine with independent single-flight loading for
/// `ArcFaceEmbedder` (83 MB, <0.4s load) and `HyperSwap256` (384 MB, loaded strictly once).
public final class NeuralFaceSwapEngine: @unchecked Sendable {
    public static let patchSize: Int = 256

    private let inferenceQueue = DispatchQueue(label: "com.aifaceeffects.neural.hyperswap256", qos: .userInteractive)
    private let arcLoadQueue = DispatchQueue(label: "com.aifaceeffects.neural.arcloader", qos: .userInitiated)
    private let swapLoadQueue = DispatchQueue(label: "com.aifaceeffects.neural.swaploader", qos: .userInitiated)
    private let aligner = UmeyamaAligner()
    private let modelManager: ModelManager
    private let lock = NSLock()

    private var arcFaceModel: MLModel?
    private var hyperSwapModel: MLModel?
    private var isLoadingArcFace: Bool = false
    private var isLoadingHyperSwap: Bool = false
    private var isBusy: Bool = false
    private var reusableCrop256: CVPixelBuffer?

    private var cachedLatentArray: MLMultiArray?
    private var cachedLatentMaskID: UUID?

    /// Default `false` -> `.all` (Apple AOT ANE + Metal GPU hybrid, fast startup & low RAM).
    /// Set `true` in Settings to force `.cpuAndGPU` (dedicated Metal MPSGraph GPU).
    public var preferMetalGPU: Bool = false
    public private(set) var isArcFaceReady: Bool = false
    public private(set) var isReady: Bool = false
    public private(set) var loadStatusMessage: String = "Loading CoreML models..."
    public private(set) var lastInferenceError: String?

    public init(modelManager: ModelManager = .shared) {
        self.modelManager = modelManager
        loadModelsAsync()
    }

    private func makeArcFaceConfiguration() -> MLModelConfiguration {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        config.allowLowPrecisionAccumulationOnGPU = true
        return config
    }

    private func makeHyperSwapConfiguration() -> MLModelConfiguration {
        let config = MLModelConfiguration()
        config.computeUnits = preferMetalGPU ? .cpuAndGPU : .all
        config.allowLowPrecisionAccumulationOnGPU = true
        return config
    }

    public func reloadModels() {
        lock.lock()
        isReady = false
        isArcFaceReady = false
        arcFaceModel = nil
        hyperSwapModel = nil
        isLoadingArcFace = false
        isLoadingHyperSwap = false
        loadStatusMessage = "Reloading CoreML models..."
        lock.unlock()
        loadModelsAsync()
    }

    private func loadModelsAsync() {
        arcLoadQueue.async { [weak self] in
            _ = self?.loadArcFaceOnQueue()
        }
        swapLoadQueue.async { [weak self] in
            _ = self?.loadHyperSwapOnQueue()
        }
    }

    public func ensureArcFaceLoadedSync() -> Bool {
        lock.lock()
        if arcFaceModel != nil, isArcFaceReady {
            lock.unlock()
            return true
        }
        lock.unlock()

        return arcLoadQueue.sync {
            loadArcFaceOnQueue()
        }
    }

    private func loadArcFaceOnQueue() -> Bool {
        lock.lock()
        if arcFaceModel != nil, isArcFaceReady {
            lock.unlock()
            return true
        }
        isLoadingArcFace = true
        if !isReady {
            loadStatusMessage = "Loading ArcFace Embedder..."
        }
        lock.unlock()

        defer {
            lock.lock()
            isLoadingArcFace = false
            lock.unlock()
        }

        guard let arcURL = modelManager.resolveCompiledModelURL(resourceName: "ArcFaceEmbedder") else {
            lock.lock()
            loadStatusMessage = "ArcFaceEmbedder.mlmodelc missing from bundle."
            lock.unlock()
            return false
        }

        do {
            let loadedArc = try MLModel(contentsOf: arcURL, configuration: makeArcFaceConfiguration())
            lock.lock()
            self.arcFaceModel = loadedArc
            self.isArcFaceReady = true
            if !self.isReady {
                self.loadStatusMessage = "ArcFace Ready • Loading HyperSwap-256..."
            }
            lock.unlock()
            return true
        } catch {
            lock.lock()
            self.loadStatusMessage = "ArcFace load error: \(error.localizedDescription)"
            lock.unlock()
            return false
        }
    }

    public func ensureHyperSwapLoadedSync() -> Bool {
        lock.lock()
        if hyperSwapModel != nil, isReady {
            lock.unlock()
            return true
        }
        lock.unlock()

        return swapLoadQueue.sync {
            loadHyperSwapOnQueue()
        }
    }

    private func loadHyperSwapOnQueue() -> Bool {
        lock.lock()
        if hyperSwapModel != nil, isReady {
            lock.unlock()
            return true
        }
        isLoadingHyperSwap = true
        loadStatusMessage = "Loading HyperSwap-256 Engine..."
        lock.unlock()

        defer {
            lock.lock()
            isLoadingHyperSwap = false
            lock.unlock()
        }

        guard let swapURL = modelManager.resolveCompiledModelURL(resourceName: "HyperSwap256") else {
            lock.lock()
            loadStatusMessage = "HyperSwap256.mlmodelc missing from bundle."
            lock.unlock()
            return false
        }

        let modeLabel = preferMetalGPU ? "Metal GPU" : "ANE+GPU"
        do {
            let loadedSwap = try MLModel(contentsOf: swapURL, configuration: makeHyperSwapConfiguration())
            lock.lock()
            self.hyperSwapModel = loadedSwap
            self.isReady = true
            self.loadStatusMessage = "HyperSwap-256 \(modeLabel) Ready"
            self.lastInferenceError = nil
            lock.unlock()
            return true
        } catch {
            let fallbackConfig = MLModelConfiguration()
            fallbackConfig.computeUnits = .all
            fallbackConfig.allowLowPrecisionAccumulationOnGPU = true
            do {
                let loadedSwap = try MLModel(contentsOf: swapURL, configuration: fallbackConfig)
                lock.lock()
                self.hyperSwapModel = loadedSwap
                self.isReady = true
                self.loadStatusMessage = "HyperSwap-256 Fallback Ready"
                self.lastInferenceError = nil
                lock.unlock()
                return true
            } catch {
                lock.lock()
                self.isReady = false
                self.loadStatusMessage = "HyperSwap-256 load error: \(error.localizedDescription)"
                self.lastInferenceError = error.localizedDescription
                lock.unlock()
                return false
            }
        }
    }

    public func ensureLoadedSync() -> Bool {
        let arcOK = ensureArcFaceLoadedSync()
        let swapOK = ensureHyperSwapLoadedSync()
        return arcOK && swapOK
    }

    /// Computes the 512-D L2-normalized ArcFace identity vector (only requires lightweight `ArcFaceEmbedder`).
    public func extractSourceLatent(cgImage: CGImage, face: TrackedFace) -> [Float]? {
        guard ensureArcFaceLoadedSync() else { return nil }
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
            lock.lock()
            lastInferenceError = "ArcFace inference failed: \(error.localizedDescription)"
            lock.unlock()
            return nil
        }
    }

    /// Non-blocking real-time inference: drops request immediately if engine is still loading or busy.
    public func submitRealtimeSwapIfIdle(
        pixelBuffer: CVPixelBuffer,
        liveFace: TrackedFace,
        mask: CustomCharacterMask,
        completion: @escaping @Sendable (NeuralSwappedPatch) -> Void
    ) {
        guard mask.sourceLatent512.count == 512 else { return }

        lock.lock()
        guard hyperSwapModel != nil, !isBusy else {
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
        guard mask.sourceLatent512.count == 512, ensureHyperSwapLoadedSync() else { return nil }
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
        lock.unlock()
        guard let model else {
            lastInferenceError = "HyperSwap256 model not loaded."
            return nil
        }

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
            let prediction = try model.prediction(from: provider)
            guard let outMulti = prediction.featureValue(for: "swappedRGBA")?.multiArrayValue else {
                lastInferenceError = "Missing swappedRGBA output."
                return nil
            }
            lastInferenceError = nil
            return convertNCHW4ToRGBA8(outMulti)
        } catch {
            lastInferenceError = error.localizedDescription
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
