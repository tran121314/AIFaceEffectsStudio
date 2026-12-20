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

public enum NeuralComputePreference: String, CaseIterable, Identifiable, Sendable {
    case auto = "Auto (ANE + GPU)"
    case neuralEngine = "Neural Engine (.cpuAndNeuralEngine)"
    case metalGPU = "Metal GPU (.cpuAndGPU)"

    public var id: String { rawValue }
}

/// Native Apple CoreML HyperSwap-256 Engine with independent single-flight loading for
/// `ArcFaceEmbedder` (83 MB), `HyperConditioner` (30 MB INT8), and `HyperSwap256` (162 MB INT8/FP16 pure-4D ANE).
public final class NeuralFaceSwapEngine: @unchecked Sendable {
    public static let patchSize: Int = 256

    private let inferenceQueue = DispatchQueue(label: "com.aifaceeffects.neural.hyperswap256", qos: .userInteractive)
    private let arcLoadQueue = DispatchQueue(label: "com.aifaceeffects.neural.arcloader", qos: .userInitiated)
    private let swapLoadQueue = DispatchQueue(label: "com.aifaceeffects.neural.swaploader", qos: .userInitiated)
    private let aligner = UmeyamaAligner()
    private let modelManager: ModelManager
    private let lock = NSLock()

    private var arcFaceModel: MLModel?
    private var conditionerModel: MLModel?
    private var hyperSwapModel: MLModel?
    private var isLoadingArcFace: Bool = false
    private var isLoadingHyperSwap: Bool = false
    private var isBusy: Bool = false
    private var reusableCrop256: CVPixelBuffer?

    private var cachedMaskID: UUID?
    private var cachedZ0: MLMultiArray?
    private var cachedStyleVec: MLMultiArray?

    /// Optional zero-copy Metal GPU 256x256 affine cropper wired by `MetalRenderingEngine`.
    public var gpuWarpCropper: (@Sendable (CVPixelBuffer, AffineMatrix2x3, CVPixelBuffer) -> Bool)?

    public var computePreference: NeuralComputePreference = .neuralEngine
    public var preferMetalGPU: Bool {
        get { computePreference == .metalGPU }
        set { computePreference = newValue ? .metalGPU : .neuralEngine }
    }
    public private(set) var isArcFaceReady: Bool = false
    public private(set) var isReady: Bool = false
    public private(set) var loadStatusMessage: String = "Loading CoreML models..."
    public private(set) var lastInferenceError: String?

    public init(modelManager: ModelManager = .shared) {
        self.modelManager = modelManager
        self.reusableCrop256 = Self.makeIOSurfaceBGRA256()
        loadModelsAsync()
    }

    private static func makeIOSurfaceBGRA256() -> CVPixelBuffer? {
        var buf: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            patchSize,
            patchSize,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &buf
        )
        return status == kCVReturnSuccess ? buf : nil
    }

    private func makeArcFaceConfiguration() -> MLModelConfiguration {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        config.allowLowPrecisionAccumulationOnGPU = true
        return config
    }

    private func makeHyperSwapConfiguration() -> MLModelConfiguration {
        let config = MLModelConfiguration()
        switch computePreference {
        case .auto:         config.computeUnits = .all
        case .neuralEngine: config.computeUnits = .cpuAndNeuralEngine
        case .metalGPU:     config.computeUnits = .cpuAndGPU
        }
        config.allowLowPrecisionAccumulationOnGPU = true
        return config
    }

    public func reloadModels() {
        lock.lock()
        isReady = false
        isArcFaceReady = false
        arcFaceModel = nil
        conditionerModel = nil
        hyperSwapModel = nil
        cachedMaskID = nil
        cachedZ0 = nil
        cachedStyleVec = nil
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
        if conditionerModel != nil, hyperSwapModel != nil, isReady {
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
        if conditionerModel != nil, hyperSwapModel != nil, isReady {
            lock.unlock()
            return true
        }
        isLoadingHyperSwap = true
        loadStatusMessage = "Loading HyperSwap-256 INT8/FP16..."
        lock.unlock()

        defer {
            lock.lock()
            isLoadingHyperSwap = false
            lock.unlock()
        }

        guard let condURL = modelManager.resolveCompiledModelURL(resourceName: "HyperConditioner"),
              let swapURL = modelManager.resolveCompiledModelURL(resourceName: "HyperSwap256") else {
            lock.lock()
            loadStatusMessage = "HyperConditioner/HyperSwap256 missing from bundle."
            lock.unlock()
            return false
        }

        let modeLabel: String
        switch computePreference {
        case .auto:         modeLabel = "ANE+GPU"
        case .neuralEngine: modeLabel = "ANE"
        case .metalGPU:     modeLabel = "Metal GPU"
        }
        do {
            let loadedCond = try MLModel(contentsOf: condURL, configuration: makeArcFaceConfiguration())
            let loadedSwap = try MLModel(contentsOf: swapURL, configuration: makeHyperSwapConfiguration())
            lock.lock()
            self.conditionerModel = loadedCond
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
                let loadedCond = try MLModel(contentsOf: condURL, configuration: fallbackConfig)
                let loadedSwap = try MLModel(contentsOf: swapURL, configuration: fallbackConfig)
                lock.lock()
                self.conditionerModel = loadedCond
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

    /// Pre-warms `HyperConditioner` (`z0` + `styleVec`) once when a character is selected so frame 1 has zero stall.
    /// Waits safely on `inferenceQueue` for startup model loading to finish without raising a false error banner.
    public func prewarmConditioner(for mask: CustomCharacterMask) {
        guard mask.hasNeuralEmbedding else { return }
        inferenceQueue.async { [weak self] in
            guard let self else { return }
            guard self.ensureHyperSwapLoadedSync() else { return }
            _ = self.prepareConditionedTensors(maskID: mask.id, latent512: mask.sourceLatent512)
        }
    }

    /// Non-blocking real-time inference: drops request immediately if engine is still loading or busy.
    public func submitRealtimeSwapIfIdle(
        pixelBuffer: CVPixelBuffer,
        liveFace: TrackedFace,
        mask: CustomCharacterMask,
        completion: @escaping @Sendable (NeuralSwappedPatch) -> Void
    ) {
        guard mask.hasNeuralEmbedding else { return }

        lock.lock()
        guard conditionerModel != nil, hyperSwapModel != nil, !isBusy else {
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
        let colorStrength = mask.colorMatchStrength
        let gpuCropper = gpuWarpCropper

        let t0 = CFAbsoluteTimeGetCurrent()
        // Crop synchronously into our owned IOSurface 256x256 buffer BEFORE dispatching async,
        // so we NEVER retain the live camera CVPixelBuffer (zero camera buffer-pool starvation / lag!).
        guard let existing = self.reusableCrop256 ?? Self.makeIOSurfaceBGRA256() else {
            lock.lock(); isBusy = false; lock.unlock()
            return
        }
        self.reusableCrop256 = existing
        let croppedOK: Bool
        if let gpuCropper, gpuCropper(pixelBuffer, m256, existing) {
            croppedOK = true
        } else if self.aligner.warpCropToPixelBuffer(
            from: pixelBuffer,
            forwardMatrix: m256,
            outputSize: Self.patchSize,
            reusableOutput: existing
        ) != nil {
            croppedOK = true
        } else {
            croppedOK = false
        }
        guard croppedOK else {
            lock.lock(); isBusy = false; lock.unlock()
            return
        }

        inferenceQueue.async { [weak self] in
            guard let self else { return }
            defer {
                self.lock.lock()
                self.isBusy = false
                self.lock.unlock()
            }

            guard let rgba = self.runHyperSwapLocked(
                crop256: existing,
                maskID: mask.id,
                latent512: mask.sourceLatent512,
                colorMatchStrength: colorStrength
            ) else {
                return
            }
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            completion(NeuralSwappedPatch(
                width: Self.patchSize,
                height: Self.patchSize,
                rgbaBytes: rgba,
                inferenceTimeMs: elapsedMs,
                maskID: mask.id,
                sourcePixelBuffer: nil,
                liveFace: nil,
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
        guard mask.hasNeuralEmbedding, ensureHyperSwapLoadedSync() else { return nil }
        guard let kps5 = aligner.extractFiveKeypoints(from: face, imageWidth: cgImage.width, imageHeight: cgImage.height) else {
            return nil
        }
        let m256 = aligner.estimateSimilarity(source5: kps5, targetSize: Self.patchSize)
        guard let crop256 = aligner.warpCropCGImageToPixelBuffer(cgImage: cgImage, forwardMatrix: m256, outputSize: Self.patchSize),
              let rgba = runHyperSwapLocked(
                  crop256: crop256,
                  maskID: mask.id,
                  latent512: mask.sourceLatent512,
                  colorMatchStrength: mask.colorMatchStrength
              ) else {
            return nil
        }
        return (rgba, m256)
    }

    private func prepareConditionedTensors(maskID: UUID, latent512: [Float]) -> (MLMultiArray, MLMultiArray)? {
        lock.lock()
        if cachedMaskID == maskID, let z0 = cachedZ0, let sv = cachedStyleVec {
            lock.unlock()
            return (z0, sv)
        }
        let condModel = conditionerModel
        lock.unlock()

        // Ensure HyperConditioner finished loading on swapLoadQueue before failing
        guard let activeCondModel: MLModel = {
            if let condModel { return condModel }
            guard ensureHyperSwapLoadedSync() else { return nil }
            lock.lock()
            defer { lock.unlock() }
            return conditionerModel
        }(),
              let srcMulti = try? MLMultiArray(shape: [1, 512, 1, 1], dataType: .float32) else {
            return nil
        }
        let ptr = srcMulti.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<512 {
            ptr[i] = latent512[i]
        }

        do {
            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "sourceEmbedding": MLFeatureValue(multiArray: srcMulti)
            ])
            let out = try activeCondModel.prediction(from: provider)
            guard let z0 = out.featureValue(for: "z0")?.multiArrayValue,
                  let sv = out.featureValue(for: "styleVec")?.multiArrayValue else {
                lock.lock()
                lastInferenceError = "Missing HyperConditioner outputs."
                lock.unlock()
                return nil
            }
            lock.lock()
            cachedMaskID = maskID
            cachedZ0 = z0
            cachedStyleVec = sv
            lastInferenceError = nil
            lock.unlock()
            return (z0, sv)
        } catch {
            lock.lock()
            lastInferenceError = "HyperConditioner error: \(error.localizedDescription)"
            lock.unlock()
            return nil
        }
    }

    private func runHyperSwapLocked(
        crop256: CVPixelBuffer,
        maskID: UUID,
        latent512: [Float],
        colorMatchStrength: Float
    ) -> [UInt8]? {
        guard let (z0, styleVec) = prepareConditionedTensors(maskID: maskID, latent512: latent512) else {
            return nil
        }
        lock.lock()
        let model = hyperSwapModel
        lock.unlock()
        guard let model else {
            lastInferenceError = "HyperSwap256 model not loaded."
            return nil
        }

        do {
            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "targetFace": MLFeatureValue(pixelBuffer: crop256),
                "z0": MLFeatureValue(multiArray: z0),
                "styleVec": MLFeatureValue(multiArray: styleVec)
            ])
            let prediction = try model.prediction(from: provider)
            guard let outMulti = prediction.featureValue(for: "swappedRGBA")?.multiArrayValue else {
                lastInferenceError = "Missing swappedRGBA output."
                return nil
            }
            lastInferenceError = nil
            return convertNCHW4ToHarmonizedRGBA8(
                outMulti,
                targetCropBGRA: crop256,
                colorMatchStrength: colorMatchStrength
            )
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

    /// Fuses Masked Reinhard statistical skin-tone & lighting match (`neuralMask > 0.62`)
    /// with NCHW `[1, 4, 256, 256]` -> RGBA8 packing (<0.08ms).
    private func convertNCHW4ToHarmonizedRGBA8(
        _ array: MLMultiArray,
        targetCropBGRA: CVPixelBuffer,
        colorMatchStrength: Float
    ) -> [UInt8]? {
        let h = Self.patchSize
        let w = Self.patchSize
        let pixelCount = h * w
        guard array.count >= 4 * pixelCount else { return nil }

        let strides = array.strides.map { $0.intValue }
        let cStride = strides.count >= 4 ? strides[1] : pixelCount
        let yStride = strides.count >= 4 ? strides[2] : w
        let xStride = strides.count >= 4 ? strides[3] : 1

        let strength = min(max(colorMatchStrength, 0.0), 1.0) * 0.65
        var gainR: Float = 1.0, gainG: Float = 1.0, gainB: Float = 1.0
        var biasR: Float = 0.0, biasG: Float = 0.0, biasB: Float = 0.0

        if strength > 0.02 {
            CVPixelBufferLockBaseAddress(targetCropBGRA, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(targetCropBGRA, .readOnly) }
            if let bgraBase = CVPixelBufferGetBaseAddress(targetCropBGRA)?.assumingMemoryBound(to: UInt8.self) {
                let bgraBPR = CVPixelBufferGetBytesPerRow(targetCropBGRA)
                let inv255: Float = 1.0 / 255.0
                var sSumR: Float = 0, sSumG: Float = 0, sSumB: Float = 0
                var sSqR: Float = 0,  sSqG: Float = 0,  sSqB: Float = 0
                var tSumR: Float = 0, tSumG: Float = 0, tSumB: Float = 0
                var tSqR: Float = 0,  tSqG: Float = 0,  tSqB: Float = 0
                var count: Float = 0

                if array.dataType == .float32 {
                    let base = array.dataPointer.assumingMemoryBound(to: Float.self)
                    let rP = base, gP = base + cStride, bP = base + cStride * 2, mP = base + cStride * 3
                    for y in stride(from: 44, to: 224, by: 3) {
                        let mRow = y * yStride
                        let tRow = bgraBase + y * bgraBPR
                        for x in stride(from: 48, to: 208, by: 3) {
                            let idx = mRow + x * xStride
                            if mP[idx] > 0.62 {
                                let sr = rP[idx], sg = gP[idx], sb = bP[idx]
                                let px = tRow + x * 4
                                let tr = Float(px[2]) * inv255, tg = Float(px[1]) * inv255, tb = Float(px[0]) * inv255
                                sSumR += sr; sSumG += sg; sSumB += sb
                                sSqR += sr * sr; sSqG += sg * sg; sSqB += sb * sb
                                tSumR += tr; tSumG += tg; tSumB += tb
                                tSqR += tr * tr; tSqG += tg * tg; tSqB += tb * tb
                                count += 1.0
                            }
                        }
                    }
                } else if array.dataType == .float16 {
                    let base = array.dataPointer.assumingMemoryBound(to: Float16.self)
                    let rP = base, gP = base + cStride, bP = base + cStride * 2, mP = base + cStride * 3
                    for y in stride(from: 44, to: 224, by: 3) {
                        let mRow = y * yStride
                        let tRow = bgraBase + y * bgraBPR
                        for x in stride(from: 48, to: 208, by: 3) {
                            let idx = mRow + x * xStride
                            if Float(mP[idx]) > 0.62 {
                                let sr = Float(rP[idx]), sg = Float(gP[idx]), sb = Float(bP[idx])
                                let px = tRow + x * 4
                                let tr = Float(px[2]) * inv255, tg = Float(px[1]) * inv255, tb = Float(px[0]) * inv255
                                sSumR += sr; sSumG += sg; sSumB += sb
                                sSqR += sr * sr; sSqG += sg * sg; sSqB += sb * sb
                                tSumR += tr; tSumG += tg; tSumB += tb
                                tSqR += tr * tr; tSqG += tg * tg; tSqB += tb * tb
                                count += 1.0
                            }
                        }
                    }
                }

                if count >= 48.0 {
                    let invN = 1.0 / count
                    let sMuR = sSumR * invN, sMuG = sSumG * invN, sMuB = sSumB * invN
                    let tMuR = tSumR * invN, tMuG = tSumG * invN, tMuB = tSumB * invN
                    let sSdR = sqrt(max(1e-4, sSqR * invN - sMuR * sMuR))
                    let sSdG = sqrt(max(1e-4, sSqG * invN - sMuG * sMuG))
                    let sSdB = sqrt(max(1e-4, sSqB * invN - sMuB * sMuB))
                    let tSdR = sqrt(max(1e-4, tSqR * invN - tMuR * tMuR))
                    let tSdG = sqrt(max(1e-4, tSqG * invN - tMuG * tMuG))
                    let tSdB = sqrt(max(1e-4, tSqB * invN - tMuB * tMuB))

                    let rawGainR = min(max(tSdR / max(sSdR, 0.035), 0.74), 1.32)
                    let rawGainG = min(max(tSdG / max(sSdG, 0.035), 0.74), 1.32)
                    let rawGainB = min(max(tSdB / max(sSdB, 0.035), 0.74), 1.32)

                    gainR = (1.0 - strength) + strength * rawGainR
                    gainG = (1.0 - strength) + strength * rawGainG
                    gainB = (1.0 - strength) + strength * rawGainB
                    biasR = strength * (tMuR - rawGainR * sMuR)
                    biasG = strength * (tMuG - rawGainG * sMuG)
                    biasB = strength * (tMuB - rawGainB * sMuB)
                }
            }
        }

        let gR255 = gainR * 255.0, bR255 = biasR * 255.0 + 0.5
        let gG255 = gainG * 255.0, bG255 = biasG * 255.0 + 0.5
        let gB255 = gainB * 255.0, bB255 = biasB * 255.0 + 0.5
        var rgba = [UInt8](repeating: 255, count: pixelCount * 4)

        if array.dataType == .float16 {
            let base = array.dataPointer.assumingMemoryBound(to: Float16.self)
            let rPlane = base
            let gPlane = base + cStride
            let bPlane = base + cStride * 2
            let aPlane = base + cStride * 3
            rgba.withUnsafeMutableBufferPointer { outBuf in
                guard let dst = outBuf.baseAddress else { return }
                for y in 0..<h {
                    let rowOff = y * yStride
                    let outRow = y * w * 4
                    for x in 0..<w {
                        let idx = rowOff + x * xStride
                        let o = outRow + x * 4
                        dst[o]     = UInt8(clamping: Int(Float(rPlane[idx]) * gR255 + bR255))
                        dst[o + 1] = UInt8(clamping: Int(Float(gPlane[idx]) * gG255 + bG255))
                        dst[o + 2] = UInt8(clamping: Int(Float(bPlane[idx]) * gB255 + bB255))
                        dst[o + 3] = UInt8(clamping: Int(Float(aPlane[idx]) * 255.0 + 0.5))
                    }
                }
            }
            return rgba
        } else if array.dataType == .float32 {
            let base = array.dataPointer.assumingMemoryBound(to: Float.self)
            let rPlane = base
            let gPlane = base + cStride
            let bPlane = base + cStride * 2
            let aPlane = base + cStride * 3
            rgba.withUnsafeMutableBufferPointer { outBuf in
                guard let dst = outBuf.baseAddress else { return }
                for y in 0..<h {
                    let rowOff = y * yStride
                    let outRow = y * w * 4
                    for x in 0..<w {
                        let idx = rowOff + x * xStride
                        let o = outRow + x * 4
                        dst[o]     = UInt8(clamping: Int(rPlane[idx] * gR255 + bR255))
                        dst[o + 1] = UInt8(clamping: Int(gPlane[idx] * gG255 + bG255))
                        dst[o + 2] = UInt8(clamping: Int(bPlane[idx] * gB255 + bB255))
                        dst[o + 3] = UInt8(clamping: Int(aPlane[idx] * 255.0 + 0.5))
                    }
                }
            }
            return rgba
        }

        return nil
    }
}
