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
    public let wasEnhancedByGPEN: Bool

    public init(
        width: Int = 256,
        height: Int = 256,
        rgbaBytes: [UInt8],
        inferenceTimeMs: Double,
        maskID: UUID,
        sourcePixelBuffer: CVPixelBuffer? = nil,
        liveFace: TrackedFace? = nil,
        matrix256: AffineMatrix2x3 = .identity,
        captureTimestamp: TimeInterval = 0,
        wasEnhancedByGPEN: Bool = false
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
        self.wasEnhancedByGPEN = wasEnhancedByGPEN
    }
}

public enum NeuralComputePreference: String, CaseIterable, Identifiable, Sendable {
    case metalGPU = "Metal GPU (Fast Start)"
    case auto = "Auto (ANE + GPU)"
    case neuralEngine = "Neural Engine Only"

    public var id: String { rawValue }
}

/// Native Apple CoreML HyperSwap-1C-256 + GPEN-BFR-256 Engine.
/// Loads models strictly serially on one queue (`HyperConditioner -> HyperSwap256 -> ArcFaceEmbedder -> GPEN256`)
/// with `.cpuAndGPU` default so Apple's `aned` daemon never stalls startup for minutes after sideloading.
public final class NeuralFaceSwapEngine: @unchecked Sendable {
    public static let patchSize: Int = 256
    private static let computePrefKey = "aifaceeffects.neural.computePreference"

    private let inferenceQueue = DispatchQueue(label: "com.aifaceeffects.neural.hyperswap256", qos: .userInteractive)
    private let loaderQueue = DispatchQueue(label: "com.aifaceeffects.neural.serialLoader", qos: .userInitiated)
    private let aligner = UmeyamaAligner()
    private let modelManager: ModelManager
    private let lock = NSLock()
    private let predictLock = NSLock()

    private var arcFaceModel: MLModel?
    private var conditionerModel: MLModel?
    private var hyperSwapModel: MLModel?
    private var gpenModel: MLModel?
    private var isBusy: Bool = false
    private var reusableCrop256: CVPixelBuffer?
    private var reusableGpenInput: MLMultiArray?

    private var cachedMaskID: UUID?
    private var cachedZ0: MLMultiArray?
    private var cachedStyleVec: MLMultiArray?

    private var loadGeneration: Int = 0
    private var activeLoadStep: String = "Initializing..."
    private var activeLoadStart: TimeInterval = 0
    private var finishedLoadStatus: String?

    /// Optional zero-copy Metal GPU 256x256 affine cropper wired by `MetalRenderingEngine`.
    public var gpuWarpCropper: (@Sendable (CVPixelBuffer, AffineMatrix2x3, CVPixelBuffer) -> Bool)?

    /// Persisted compute backend. Default `.metalGPU` (`.cpuAndGPU`) skips `aned` cold-compilation stalls
    /// and loads HyperSwap-1C-256 in ~1-2s on iPhone GPU FP16 cores.
    public var computePreference: NeuralComputePreference {
        didSet {
            UserDefaults.standard.set(computePreference.rawValue, forKey: Self.computePrefKey)
        }
    }
    public var enhancerEnabledLive: Bool = true
    public var enhancerBlend: Float = 0.72
    public var preferMetalGPU: Bool {
        get { computePreference == .metalGPU }
        set { computePreference = newValue ? .metalGPU : .auto }
    }
    public private(set) var isArcFaceReady: Bool = false
    public private(set) var isGPENReady: Bool = false
    public private(set) var isReady: Bool = false
    public private(set) var lastInferenceError: String?
    public private(set) var gpenLoadError: String?

    public var loadStatusMessage: String {
        lock.lock()
        defer { lock.unlock() }
        if isReady {
            return finishedLoadStatus ?? "HyperSwap-1C Ready"
        }
        if let err = lastInferenceError, finishedLoadStatus?.hasPrefix("Load error") == true {
            return finishedLoadStatus ?? "Load error: \(err)"
        }
        if let fin = finishedLoadStatus {
            return fin
        }
        let elapsed = activeLoadStart > 0 ? max(0, CFAbsoluteTimeGetCurrent() - activeLoadStart) : 0
        return String(format: "%@ (%.0fs)", activeLoadStep, elapsed)
    }

    public init(modelManager: ModelManager = .shared) {
        self.modelManager = modelManager
        if let savedRaw = UserDefaults.standard.string(forKey: Self.computePrefKey),
           let saved = NeuralComputePreference(rawValue: savedRaw) {
            self.computePreference = saved
        } else {
            self.computePreference = .metalGPU
        }
        self.reusableCrop256 = Self.makeIOSurfaceBGRA256()
        self.reusableGpenInput = try? MLMultiArray(shape: [1, 3, 256, 256], dataType: .float32)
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

    private func makeConfig(for pref: NeuralComputePreference) -> MLModelConfiguration {
        let config = MLModelConfiguration()
        switch pref {
        case .metalGPU:     config.computeUnits = .cpuAndGPU
        case .auto:         config.computeUnits = .all
        case .neuralEngine: config.computeUnits = .cpuAndNeuralEngine
        }
        config.allowLowPrecisionAccumulationOnGPU = true
        return config
    }

    private func makeLabel(for pref: NeuralComputePreference) -> String {
        switch pref {
        case .metalGPU:     return "Metal GPU"
        case .auto:         return "ANE+GPU"
        case .neuralEngine: return "ANE"
        }
    }

    private func loadWithFallback(url: URL, preferred: NeuralComputePreference) throws -> (model: MLModel, label: String) {
        let order: [NeuralComputePreference]
        switch preferred {
        case .metalGPU:     order = [.metalGPU, .auto]
        case .auto:         order = [.auto, .metalGPU]
        case .neuralEngine: order = [.neuralEngine, .metalGPU, .auto]
        }
        var lastError: Error?
        for mode in order {
            do {
                let m = try MLModel(contentsOf: url, configuration: makeConfig(for: mode))
                return (m, makeLabel(for: mode))
            } catch {
                lastError = error
            }
        }
        throw lastError ?? NSError(domain: "NeuralFaceSwapEngine", code: -1, userInfo: [
            NSLocalizedDescriptionKey: "Failed to load \(url.lastPathComponent)"
        ])
    }

    public func reloadModels() {
        lock.lock()
        loadGeneration += 1
        let gen = loadGeneration
        isReady = false
        isArcFaceReady = false
        isGPENReady = false
        arcFaceModel = nil
        conditionerModel = nil
        hyperSwapModel = nil
        gpenModel = nil
        cachedMaskID = nil
        cachedZ0 = nil
        cachedStyleVec = nil
        lastInferenceError = nil
        gpenLoadError = nil
        activeLoadStart = CFAbsoluteTimeGetCurrent()
        activeLoadStep = "Starting \(makeLabel(for: computePreference))..."
        finishedLoadStatus = nil
        lock.unlock()
        loadModelsAsync(generation: gen)
    }

    private func loadModelsAsync(generation: Int? = nil) {
        let gen: Int
        if let generation {
            gen = generation
        } else {
            lock.lock()
            loadGeneration += 1
            gen = loadGeneration
            activeLoadStart = CFAbsoluteTimeGetCurrent()
            activeLoadStep = "Starting \(makeLabel(for: computePreference))..."
            finishedLoadStatus = nil
            lock.unlock()
        }

        // Strict serial order prevents CoreML/ANE compiler contention:
        // 1. HyperConditioner (30 MB) -> 2. HyperSwap-1C (162 MB, renders immediately!) -> 3. ArcFace -> 4. GPEN-256.
        loaderQueue.async { [weak self] in
            guard let self else { return }
            _ = self.loadHyperSwapOnQueue(generation: gen)
            _ = self.loadArcFaceOnQueue(generation: gen)
            self.loadGPENOnQueue(generation: gen)
        }
    }

    public func ensureArcFaceLoadedSync() -> Bool {
        lock.lock()
        if arcFaceModel != nil, isArcFaceReady {
            lock.unlock()
            return true
        }
        let gen = loadGeneration
        lock.unlock()

        return loaderQueue.sync {
            loadArcFaceOnQueue(generation: gen)
        }
    }

    private func loadArcFaceOnQueue(generation: Int) -> Bool {
        lock.lock()
        if generation != loadGeneration { lock.unlock(); return false }
        if arcFaceModel != nil, isArcFaceReady { lock.unlock(); return true }
        let pref = computePreference
        if !isReady {
            activeLoadStep = "Loading ArcFace (\(makeLabel(for: pref)))..."
        }
        lock.unlock()

        guard let arcURL = modelManager.resolveCompiledModelURL(resourceName: "ArcFaceEmbedder") else {
            lock.lock()
            if !isReady { finishedLoadStatus = "ArcFaceEmbedder.mlmodelc missing from bundle." }
            lock.unlock()
            return false
        }

        do {
            let loaded = try loadWithFallback(url: arcURL, preferred: pref)
            lock.lock()
            if generation == loadGeneration {
                self.arcFaceModel = loaded.model
                self.isArcFaceReady = true
            }
            lock.unlock()
            return true
        } catch {
            lock.lock()
            if generation == loadGeneration && !isReady {
                self.lastInferenceError = "ArcFace load error: \(error.localizedDescription)"
            }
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
        let gen = loadGeneration
        lock.unlock()

        return loaderQueue.sync {
            loadHyperSwapOnQueue(generation: gen)
        }
    }

    private func loadHyperSwapOnQueue(generation: Int) -> Bool {
        lock.lock()
        if generation != loadGeneration { lock.unlock(); return false }
        if conditionerModel != nil, hyperSwapModel != nil, isReady { lock.unlock(); return true }
        let pref = computePreference
        let modeLabel = makeLabel(for: pref)
        activeLoadStart = CFAbsoluteTimeGetCurrent()
        activeLoadStep = "Loading HyperConditioner (\(modeLabel))..."
        finishedLoadStatus = nil
        lock.unlock()

        let condURL = modelManager.resolveCompiledModelURL(resourceName: "HyperConditioner")
        let swapURL = modelManager.resolveCompiledModelURL(resourceName: "HyperSwap256")
        guard let condURL, let swapURL else {
            var missing: [String] = []
            if condURL == nil { missing.append("HyperConditioner.mlmodelc") }
            if swapURL == nil { missing.append("HyperSwap256.mlmodelc") }
            let msg = "Missing bundle: \(missing.joined(separator: ", "))"
            lock.lock()
            if generation == loadGeneration {
                finishedLoadStatus = msg
                lastInferenceError = msg
            }
            lock.unlock()
            return false
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        do {
            let condLoaded = try loadWithFallback(url: condURL, preferred: pref)
            lock.lock()
            guard generation == loadGeneration else { lock.unlock(); return false }
            self.conditionerModel = condLoaded.model
            self.activeLoadStep = "Loading HyperSwap-1C (\(modeLabel))..."
            lock.unlock()

            let swapLoaded = try loadWithFallback(url: swapURL, preferred: pref)
            let dt = CFAbsoluteTimeGetCurrent() - t0
            lock.lock()
            guard generation == loadGeneration else { lock.unlock(); return false }
            self.hyperSwapModel = swapLoaded.model
            self.isReady = true
            self.finishedLoadStatus = String(format: "HyperSwap-1C %@ Ready (%.1fs)", swapLoaded.label, dt)
            self.lastInferenceError = nil
            lock.unlock()
            return true
        } catch {
            lock.lock()
            if generation == loadGeneration {
                self.isReady = false
                self.isGPENReady = false
                let msg = "Load error: \(error.localizedDescription)"
                self.finishedLoadStatus = msg
                self.lastInferenceError = error.localizedDescription
            }
            lock.unlock()
            return false
        }
    }

    private func loadGPENOnQueue(generation: Int) {
        lock.lock()
        guard generation == loadGeneration, gpenModel == nil else {
            lock.unlock()
            return
        }
        let pref = computePreference
        lock.unlock()

        guard let gpenURL = modelManager.resolveCompiledModelURL(resourceName: "GPEN256") else {
            lock.lock()
            if generation == loadGeneration { gpenLoadError = "GPEN256.mlmodelc not in bundle" }
            lock.unlock()
            return
        }
        do {
            let loaded = try loadWithFallback(url: gpenURL, preferred: pref)
            lock.lock()
            if generation == loadGeneration {
                self.gpenModel = loaded.model
                self.isGPENReady = true
                self.gpenLoadError = nil
                if self.isReady {
                    self.finishedLoadStatus = "HyperSwap-1C + GPEN-256 (\(loaded.label)) Ready"
                }
            }
            lock.unlock()
        } catch {
            lock.lock()
            if generation == loadGeneration {
                self.gpenLoadError = error.localizedDescription
            }
            lock.unlock()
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

    /// Computes an L2-normalized running average embedding (matches FaceFusion `get_average_face`).
    public static func mergeAveragedLatent(existing: [Float], existingCount: Int, adding newLatent: [Float]) -> [Float] {
        guard existing.count == 512, newLatent.count == 512, existingCount >= 1 else {
            return newLatent
        }
        let wPrev = Float(existingCount)
        let wTotal = wPrev + 1.0
        var sum = [Float](repeating: 0, count: 512)
        var normSq: Float = 0
        for i in 0..<512 {
            let v = (existing[i] * wPrev + newLatent[i]) / wTotal
            sum[i] = v
            normSq += v * v
        }
        let invNorm = 1.0 / max(sqrt(normSq), 1e-6)
        for i in 0..<512 { sum[i] *= invNorm }
        return sum
    }

    public func invalidateConditionerCache(for maskID: UUID) {
        lock.lock()
        if cachedMaskID == maskID {
            cachedMaskID = nil
            cachedZ0 = nil
            cachedStyleVec = nil
        }
        lock.unlock()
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
        let useGPEN = enhancerEnabledLive
        let gpenBlendValue = enhancerBlend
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

            guard let result = self.runHyperSwapLocked(
                crop256: existing,
                maskID: mask.id,
                latent512: mask.sourceLatent512,
                colorMatchStrength: colorStrength,
                enableEnhancer: useGPEN,
                enhancerBlend: gpenBlendValue
            ) else {
                return
            }
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            completion(NeuralSwappedPatch(
                width: Self.patchSize,
                height: Self.patchSize,
                rgbaBytes: result.rgba,
                inferenceTimeMs: elapsedMs,
                maskID: mask.id,
                sourcePixelBuffer: nil,
                liveFace: nil,
                matrix256: m256,
                captureTimestamp: liveFace.timestamp,
                wasEnhancedByGPEN: result.enhanced
            ))
        }
    }

    /// Synchronous 256x256 swap + GPEN-BFR-256 enhancement for offline Photo Mode & Video Mode HD export.
    public func swapFaceSync(
        cgImage: CGImage,
        face: TrackedFace,
        mask: CustomCharacterMask
    ) -> (rgba256: [UInt8], matrix256: AffineMatrix2x3, enhanced: Bool)? {
        guard mask.hasNeuralEmbedding, ensureHyperSwapLoadedSync() else { return nil }
        guard let kps5 = aligner.extractFiveKeypoints(from: face, imageWidth: cgImage.width, imageHeight: cgImage.height) else {
            return nil
        }
        let m256 = aligner.estimateSimilarity(source5: kps5, targetSize: Self.patchSize)
        guard let crop256 = aligner.warpCropCGImageToPixelBuffer(cgImage: cgImage, forwardMatrix: m256, outputSize: Self.patchSize),
              let result = runHyperSwapLocked(
                  crop256: crop256,
                  maskID: mask.id,
                  latent512: mask.sourceLatent512,
                  colorMatchStrength: mask.colorMatchStrength,
                  enableEnhancer: true,
                  enhancerBlend: max(0.65, enhancerBlend)
              ) else {
            return nil
        }
        return (result.rgba, m256, result.enhanced)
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
        colorMatchStrength: Float,
        enableEnhancer: Bool,
        enhancerBlend: Float
    ) -> (rgba: [UInt8], enhanced: Bool)? {
        predictLock.lock()
        defer { predictLock.unlock() }

        guard let (z0, styleVec) = prepareConditionedTensors(maskID: maskID, latent512: latent512) else {
            return nil
        }
        lock.lock()
        let model = hyperSwapModel
        let activeGPEN = gpenModel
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

            var enhancedMulti: MLMultiArray?
            let blendClamped = min(max(enhancerBlend, 0.0), 1.0)
            if enableEnhancer, blendClamped > 0.02, let activeGPEN {
                enhancedMulti = runGPEN256(model: activeGPEN, swappedRGBA: outMulti)
            }

            guard let rgba = convertNCHW4ToHarmonizedRGBA8(
                outMulti,
                enhancedRGB: enhancedMulti,
                enhancerBlend: blendClamped,
                targetCropBGRA: crop256,
                colorMatchStrength: colorMatchStrength
            ) else {
                return nil
            }
            return (rgba, enhancedMulti != nil)
        } catch {
            lastInferenceError = error.localizedDescription
            return nil
        }
    }

    private func runGPEN256(model: MLModel, swappedRGBA: MLMultiArray) -> MLMultiArray? {
        let h = Self.patchSize
        let w = Self.patchSize
        let plane = h * w
        guard swappedRGBA.count >= 4 * plane else { return nil }
        let inputArr: MLMultiArray
        if let cached = reusableGpenInput {
            inputArr = cached
        } else if let created = try? MLMultiArray(shape: [1, 3, 256, 256], dataType: .float32) {
            reusableGpenInput = created
            inputArr = created
        } else {
            return nil
        }

        let sStrides = swappedRGBA.strides.map { $0.intValue }
        let scS = sStrides.count >= 4 ? sStrides[1] : plane
        let syS = sStrides.count >= 4 ? sStrides[2] : w
        let sxS = sStrides.count >= 4 ? sStrides[3] : 1

        let dPtr = inputArr.dataPointer.assumingMemoryBound(to: Float.self)
        if swappedRGBA.dataType == .float16 {
            let sBase = swappedRGBA.dataPointer.assumingMemoryBound(to: Float16.self)
            for c in 0..<3 {
                let sPlane = sBase + c * scS
                let dPlane = dPtr + c * plane
                for y in 0..<h {
                    let sRow = y * syS
                    let dRow = y * w
                    for x in 0..<w {
                        dPlane[dRow + x] = Float(sPlane[sRow + x * sxS]) * 2.0 - 1.0
                    }
                }
            }
        } else if swappedRGBA.dataType == .float32 {
            let sBase = swappedRGBA.dataPointer.assumingMemoryBound(to: Float.self)
            for c in 0..<3 {
                let sPlane = sBase + c * scS
                let dPlane = dPtr + c * plane
                for y in 0..<h {
                    let sRow = y * syS
                    let dRow = y * w
                    for x in 0..<w {
                        dPlane[dRow + x] = sPlane[sRow + x * sxS] * 2.0 - 1.0
                    }
                }
            }
        } else {
            return nil
        }

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
            "swappedFace": MLFeatureValue(multiArray: inputArr)
        ]),
              let out = try? model.prediction(from: provider),
              let enh = out.featureValue(for: "enhancedFace")?.multiArrayValue,
              enh.count >= 3 * plane else {
            return nil
        }
        return enh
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

    /// Fuses inner-face feathered GPEN-BFR-256 enhancement (`smoothstep(0.35, 0.85, neuralMask)`)
    /// with Masked Reinhard statistical skin-tone & lighting match (`neuralMask > 0.62`)
    /// and NCHW `[1, 4, 256, 256]` -> RGBA8 packing (<0.12ms).
    private func convertNCHW4ToHarmonizedRGBA8(
        _ array: MLMultiArray,
        enhancedRGB: MLMultiArray?,
        enhancerBlend: Float,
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

        let enhStrides = enhancedRGB?.strides.map { $0.intValue } ?? []
        let ecS = enhStrides.count >= 4 ? enhStrides[1] : pixelCount
        let eyS = enhStrides.count >= 4 ? enhStrides[2] : w
        let exS = enhStrides.count >= 4 ? enhStrides[3] : 1
        let useEnh = (enhancedRGB != nil && enhancerBlend > 0.02)

        @inline(__always)
        func innerFaceEnhWeight(_ m: Float) -> Float {
            // Smoothstep(0.35, 0.85, m) keeps GPEN inside the face so zero dark cheek seam appears
            let t = min(max((m - 0.35) / 0.50, 0.0), 1.0)
            return t * t * (3.0 - 2.0 * t) * enhancerBlend
        }

        let strength = min(max(colorMatchStrength, 0.0), 1.0) * 0.65
        var gainR: Float = 1.0, gainG: Float = 1.0, gainB: Float = 1.0
        var biasR: Float = 0.0, biasG: Float = 0.0, biasB: Float = 0.0

        @inline(__always)
        func readEnh(_ c: Int, _ y: Int, _ x: Int) -> Float {
            guard let enh = enhancedRGB else { return 0 }
            let idx = c * ecS + y * eyS + x * exS
            if enh.dataType == .float32 {
                return enh.dataPointer.assumingMemoryBound(to: Float.self)[idx]
            } else if enh.dataType == .float16 {
                return Float(enh.dataPointer.assumingMemoryBound(to: Float16.self)[idx])
            }
            return enh[idx].floatValue
        }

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
                            let mv = mP[idx]
                            if mv > 0.62 {
                                var sr = rP[idx], sg = gP[idx], sb = bP[idx]
                                if useEnh {
                                    let ew = innerFaceEnhWeight(mv)
                                    sr = sr * (1.0 - ew) + readEnh(0, y, x) * ew
                                    sg = sg * (1.0 - ew) + readEnh(1, y, x) * ew
                                    sb = sb * (1.0 - ew) + readEnh(2, y, x) * ew
                                }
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
                            let mv = Float(mP[idx])
                            if mv > 0.62 {
                                var sr = Float(rP[idx]), sg = Float(gP[idx]), sb = Float(bP[idx])
                                if useEnh {
                                    let ew = innerFaceEnhWeight(mv)
                                    sr = sr * (1.0 - ew) + readEnh(0, y, x) * ew
                                    sg = sg * (1.0 - ew) + readEnh(1, y, x) * ew
                                    sb = sb * (1.0 - ew) + readEnh(2, y, x) * ew
                                }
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
                        let mv = Float(aPlane[idx])
                        var r = Float(rPlane[idx])
                        var g = Float(gPlane[idx])
                        var b = Float(bPlane[idx])
                        if useEnh && mv > 0.35 {
                            let ew = innerFaceEnhWeight(mv)
                            r = r * (1.0 - ew) + readEnh(0, y, x) * ew
                            g = g * (1.0 - ew) + readEnh(1, y, x) * ew
                            b = b * (1.0 - ew) + readEnh(2, y, x) * ew
                        }
                        dst[o]     = UInt8(clamping: Int(r * gR255 + bR255))
                        dst[o + 1] = UInt8(clamping: Int(g * gG255 + bG255))
                        dst[o + 2] = UInt8(clamping: Int(b * gB255 + bB255))
                        dst[o + 3] = UInt8(clamping: Int(mv * 255.0 + 0.5))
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
                        let mv = aPlane[idx]
                        var r = rPlane[idx]
                        var g = gPlane[idx]
                        var b = bPlane[idx]
                        if useEnh && mv > 0.35 {
                            let ew = innerFaceEnhWeight(mv)
                            r = r * (1.0 - ew) + readEnh(0, y, x) * ew
                            g = g * (1.0 - ew) + readEnh(1, y, x) * ew
                            b = b * (1.0 - ew) + readEnh(2, y, x) * ew
                        }
                        dst[o]     = UInt8(clamping: Int(r * gR255 + bR255))
                        dst[o + 1] = UInt8(clamping: Int(g * gG255 + bG255))
                        dst[o + 2] = UInt8(clamping: Int(b * gB255 + bB255))
                        dst[o + 3] = UInt8(clamping: Int(mv * 255.0 + 0.5))
                    }
                }
            }
            return rgba
        }

        return nil
    }
}
