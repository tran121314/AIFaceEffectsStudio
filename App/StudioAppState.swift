import Foundation
import SwiftUI
import Combine
import CoreVideo
import CoreImage
import UIKit
import Photos

@MainActor
public final class StudioAppState: ObservableObject {
    @Published public var effectConfig: StudioEffectConfiguration = .default {
        didSet { syncConfigToBridge() }
    }
    @Published public var telemetry: PerformanceTelemetry = .initial
    @Published public var qualityTier: RenderQualityTier = .balanced
    @Published public var targetFPS: Int = 60
    @Published public var soundEffectsEnabled: Bool = true {
        didSet { audioEngine.isSoundEffectsEnabled = soundEffectsEnabled }
    }
    @Published public var customCharacterMasks: [CustomCharacterMask] = []
    @Published public var isRecordingLiveVideo: Bool = false
    @Published public var statusBanner: String?
    @Published public var storageUsageBytes: Int64 = 0
    @Published public var neuralEngineStatus: String = "Initializing..."

    private var cachedMaskThumbnails: [UUID: UIImage] = [:]
    private var bannerDismissTask: Task<Void, Never>?

    public let renderBridge = RealtimeRenderBridge()
    public let cameraCoordinator = CameraSessionCoordinator()
    public let trackingCoordinator = FaceTrackingCoordinator()
    public let neuralSwapEngine = NeuralFaceSwapEngine()
    public let metalEngine: MetalRenderingEngine?
    public let photoPipeline: PhotoEffectsPipeline
    public let videoPipeline: VideoProcessingPipeline
    public let liveVideoRecorder = LiveVideoRecorder()
    public let audioEngine = StudioAudioEngine()
    public let customMaskImporter: CustomCharacterMaskImporter
    public let performanceMonitor = PerformanceMonitor()
    public let privacyManager = PrivacyManager.shared
    public let storageManager = LocalStorageManager.shared
    public let modelManager = ModelManager.shared
    public let lifecycleManager = DataLifecycleManager()

    private let captureCIContext = CIContext(options: [.cacheIntermediates: false])
    private var telemetryTimer: Timer?

    public init() {
        let sharedMetal = MetalRenderingEngine()
        self.metalEngine = sharedMetal
        if let sharedMetal {
            self.neuralSwapEngine.gpuWarpCropper = { srcBuf, mat256, dstBuf in
                sharedMetal.warpCropToPixelBufferGPU(
                    sourceBuffer: srcBuf,
                    forwardMatrix256: mat256,
                    outputBuffer: dstBuf
                )
            }
        }
        let importer = CustomCharacterMaskImporter(storage: .shared, neuralEngine: neuralSwapEngine)
        self.customMaskImporter = importer
        let sharedPhoto = PhotoEffectsPipeline(
            customMaskImporter: importer,
            metalEngine: sharedMetal,
            neuralEngine: neuralSwapEngine
        )
        self.photoPipeline = sharedPhoto
        self.videoPipeline = VideoProcessingPipeline(photoPipeline: sharedPhoto)

        self.customCharacterMasks = storageManager.loadCustomMasksIndex()
        self.storageUsageBytes = storageManager.totalStorageBytes()
        preloadMaskThumbnails()
        syncConfigToBridge()
        wirePipelines()
        startTelemetryPolling()
    }

    public func setStatusBanner(_ message: String?, autoDismissSeconds: Double? = 3.5) {
        bannerDismissTask?.cancel()
        bannerDismissTask = nil
        if statusBanner != message {
            statusBanner = message
        }
        guard let message, let seconds = autoDismissSeconds, seconds > 0 else { return }
        bannerDismissTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
            guard !Task.isCancelled else { return }
            if self?.statusBanner == message {
                self?.statusBanner = nil
            }
        }
    }

    public func thumbnailImage(for mask: CustomCharacterMask) -> UIImage? {
        if let cached = cachedMaskThumbnails[mask.id] {
            return cached
        }
        guard let full = storageManager.loadCustomMaskImage(fileName: mask.imageFileName) else {
            return nil
        }
        let thumb = Self.makeSmallThumbnail(from: full, size: 96)
        cachedMaskThumbnails[mask.id] = thumb
        return thumb
    }

    private func preloadMaskThumbnails() {
        let masks = customCharacterMasks
        let storage = storageManager
        Task.detached(priority: .utility) { [weak self] in
            var loaded: [UUID: UIImage] = [:]
            for m in masks {
                if let full = storage.loadCustomMaskImage(fileName: m.imageFileName) {
                    loaded[m.id] = Self.makeSmallThumbnail(from: full, size: 96)
                }
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                for (k, v) in loaded {
                    self.cachedMaskThumbnails[k] = v
                }
            }
        }
    }

    nonisolated private static func makeSmallThumbnail(from image: UIImage, size: CGFloat) -> UIImage {
        let target = CGSize(width: size, height: size)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 2.0
        format.opaque = true
        return UIGraphicsImageRenderer(size: target, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: target))
        }
    }

    private func syncConfigToBridge() {
        neuralSwapEngine.enhancerEnabledLive = effectConfig.enhancerEnabledLive
        neuralSwapEngine.enhancerBlend = effectConfig.enhancerBlend
        var customCG: CGImage?
        if effectConfig.avatarEffect == .customCharacterMask, let mask = effectConfig.activeCustomMask {
            customCG = customMaskImporter.loadMaskCGImage(for: mask)
        }
        renderBridge.updateConfiguration(effectConfig, customCGImage: customCG)
    }

    private func startTelemetryPolling() {
        // Update SwiftUI telemetry UI at 2 Hz (500ms) and only publish on meaningful change
        // so SwiftUI never thrashes or flickers while Metal renders at 60 FPS.
        telemetryTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                let m = self.renderBridge.metrics()
                var next = self.telemetry
                let roundedFPS = m.fps.rounded()
                if next.fps != roundedFPS { next.fps = roundedFPS }
                let roundedRenderMs = (m.renderMs * 10.0).rounded() / 10.0
                if next.renderTimeMs != roundedRenderMs { next.renderTimeMs = roundedRenderMs }
                if m.neuralMs > 0 {
                    let roundedAI = (m.neuralMs * 10.0).rounded() / 10.0
                    if next.aiProcessingMs != roundedAI { next.aiProcessingMs = roundedAI }
                }
                if next.facesDetected != m.facesCount { next.facesDetected = m.facesCount }
                let drops = self.cameraCoordinator.droppedFrames
                if next.droppedFrames != drops { next.droppedFrames = drops }
                if next != self.telemetry {
                    self.telemetry = next
                }

                let statusMsg = self.neuralSwapEngine.loadStatusMessage
                if self.neuralEngineStatus != statusMsg {
                    self.neuralEngineStatus = statusMsg
                }

                guard self.effectConfig.avatarEffect == .customCharacterMask else { return }
                if let err = self.neuralSwapEngine.lastInferenceError {
                    let errBanner = "Neural error: \(err)"
                    if self.statusBanner != errBanner {
                        self.setStatusBanner(errBanner, autoDismissSeconds: nil)
                    }
                } else if !self.neuralSwapEngine.isReady {
                    // Keep loading banner steady (no 3.5s dismiss/reappear flicker loop!)
                    if self.statusBanner != statusMsg {
                        self.setStatusBanner(statusMsg, autoDismissSeconds: nil)
                    }
                } else if let current = self.statusBanner,
                          (current.contains("Loading") || current.contains("Starting") || current.hasPrefix("Neural error:")) {
                    self.setStatusBanner(statusMsg, autoDismissSeconds: 3.0)
                }
            }
        }
    }

    private func wirePipelines() {
        cameraCoordinator.onCameraSwitched = { [weak self] _ in
            self?.trackingCoordinator.resetStabilizer()
            self?.metalEngine?.resetStabilizer()
            self?.renderBridge.clearNeuralPatch()
        }

        // Zero-MainActor 60 FPS camera handoff directly on `sampleBufferQueue`:
        let bridge = renderBridge
        let camManager = cameraCoordinator.cameraManager
        let tracker = trackingCoordinator
        let neural = neuralSwapEngine
        let reportTrackMs: @Sendable (Double) -> Void = { [weak self] ms in
            guard let owner = self else { return }
            let rounded = (ms * 10.0).rounded() / 10.0
            Task { @MainActor in
                if abs(owner.telemetry.aiProcessingMs - rounded) >= 1.5 {
                    owner.telemetry.aiProcessingMs = rounded
                }
            }
        }

        cameraCoordinator.cameraManager.delegate = cameraCoordinator
        cameraCoordinator.setRealtimeFrameHandler { packet in
            bridge.updateCameraBuffer(packet.pixelBuffer)
            camManager.markFrameFinished()

            tracker.processIfIdle(packet: packet) { faces, trackMs in
                bridge.updateTrackedFaces(faces)

                let currentConfig = bridge.currentConfiguration()
                if currentConfig.avatarEffect == .customCharacterMask,
                   let activeMask = currentConfig.activeCustomMask,
                   activeMask.hasNeuralEmbedding,
                   let primaryFace = faces.first {
                    neural.submitRealtimeSwapIfIdle(
                        pixelBuffer: packet.pixelBuffer,
                        liveFace: primaryFace,
                        mask: activeMask
                    ) { patch in
                        bridge.updateNeuralPatch(patch)
                    }
                } else {
                    reportTrackMs(trackMs)
                }
            }
        }

        performanceMonitor.onThermalStateChanged = { [weak self] state, decision in
            Task { @MainActor in
                guard let self else { return }
                self.telemetry.thermalState = state
                if state == .serious || state == .critical {
                    self.cameraCoordinator.applyQuality(decision.recommendedQuality, fps: decision.recommendedFPS)
                    self.setStatusBanner("Thermal protection active: adapted quality.")
                }
            }
        }

        performanceMonitor.onMemoryWarning = { [weak self] in
            Task { @MainActor in
                self?.metalEngine?.handleMemoryWarning()
                self?.storageManager.cleanupTemporaryExports()
            }
        }
    }

    public func startLiveStudio() {
        cameraCoordinator.start(quality: qualityTier, fps: targetFPS)
    }

    public func stopLiveStudio() {
        cameraCoordinator.stop()
    }

    public func applyQualitySettings() {
        cameraCoordinator.applyQuality(qualityTier, fps: targetFPS)
        trackingCoordinator.updateSensitivity(effectConfig.trackingSensitivity)
    }

    public func captureLivePhoto() async {
        audioEngine.playShutterClick()
        let snap = renderBridge.snapshot()
        guard let buffer = snap.pixelBuffer else {
            setStatusBanner("No camera frame available yet.")
            return
        }
        let ci = CIImage(cvPixelBuffer: buffer)
        let ctx = captureCIContext
        let config = effectConfig
        let pipeline = photoPipeline
        let processed: UIImage? = await Task.detached(priority: .userInitiated) {
            guard let cg = ctx.createCGImage(ci, from: ci.extent) else { return nil }
            let ui = UIImage(cgImage: cg, scale: 1.0, orientation: .up)
            return pipeline.renderProcessedPhoto(
                source: ui,
                faces: snap.faces,
                effectConfig: config,
                editParams: PhotoEditParameters(),
                includeWatermark: true
            )
        }.value
        guard let processed else {
            setStatusBanner("Failed to render photo.")
            return
        }

        do {
            try await photoPipeline.saveToPhotoLibrary(processed)
            setStatusBanner("Photo saved with AI GENERATED EFFECT label.")
        } catch {
            setStatusBanner(error.localizedDescription)
        }
    }

    public func toggleLiveVideoRecording() async {
        audioEngine.playShutterClick()
        if !isRecordingLiveVideo {
            let outURL = storageManager.makeTemporaryExportURL(extension: "mp4")
            let recorder = liveVideoRecorder
            recorder.start(outputURL: outURL)
            metalEngine?.onRecordedFrame = { tex, ts in
                recorder.appendTexture(tex, timestamp: ts)
            }
            metalEngine?.isRecordingActive = true
            isRecordingLiveVideo = true
            setStatusBanner("Recording live MP4...", autoDismissSeconds: nil)
        } else {
            metalEngine?.isRecordingActive = false
            metalEngine?.onRecordedFrame = nil
            isRecordingLiveVideo = false
            setStatusBanner("Saving video...", autoDismissSeconds: nil)
            if let savedURL = await liveVideoRecorder.stop() {
                do {
                    try await saveVideoURLToPhotos(savedURL)
                    setStatusBanner("Live video saved to Photos.")
                } catch {
                    setStatusBanner(error.localizedDescription)
                }
                try? FileManager.default.removeItem(at: savedURL)
            } else {
                setStatusBanner("Recording stopped (no frames captured).")
            }
        }
    }

    public func saveVideoURLToPhotos(_ url: URL) async throws {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            throw NSError(domain: "StudioAppState", code: 403, userInfo: [
                NSLocalizedDescriptionKey: "Photo Library write permission denied."
            ])
        }
        try await PHPhotoLibrary.shared().performChanges {
            PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: url)
        }
    }

    /// Imports any person/character face with instant thumbnail insertion (<50ms) and async ArcFace 512-D extraction.
    public func importAndActivateCustomCharacter(image: UIImage, name: String) {
        setStatusBanner("Detecting face...", autoDismissSeconds: nil)
        let importer = customMaskImporter
        let neural = neuralSwapEngine
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let prepared = try importer.prepareFaceThumbnailOnly(from: image, name: name)
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.customCharacterMasks.insert(prepared.mask, at: 0)
                    self.cachedMaskThumbnails[prepared.mask.id] = Self.makeSmallThumbnail(from: prepared.previewImage, size: 96)
                    try? self.storageManager.saveCustomMasksIndex(self.customCharacterMasks)
                    if let cg = prepared.previewImage.cgImage {
                        self.metalEngine?.registerCustomMaskTexture(id: prepared.mask.id.uuidString, cgImage: cg)
                    }
                    self.renderBridge.clearNeuralPatch()
                    self.effectConfig.activeCustomMask = prepared.mask
                    self.effectConfig.avatarEffect = .customCharacterMask
                    self.storageUsageBytes = self.storageManager.totalStorageBytes()
                    self.setStatusBanner(prepared.detectedFace != nil
                        ? "Extracting ArcFace AI identity..."
                        : "No face detected in photo.", autoDismissSeconds: prepared.detectedFace != nil ? nil : 3.5)
                }

                guard let croppedCG = prepared.previewImage.cgImage,
                      let face = prepared.detectedFace,
                      let latent = neural.extractSourceLatent(cgImage: croppedCG, face: face) else {
                    return
                }

                await MainActor.run { [weak self] in
                    guard let self else { return }
                    var updated = prepared.mask
                    updated.sourceLatent512 = latent
                    updated.latentVersion = CustomCharacterMask.currentLatentVersion
                    neural.prewarmConditioner(for: updated)
                    if let idx = self.customCharacterMasks.firstIndex(where: { $0.id == prepared.mask.id }) {
                        self.customCharacterMasks[idx] = updated
                        try? self.storageManager.saveCustomMasksIndex(self.customCharacterMasks)
                    }
                    if self.effectConfig.activeCustomMask?.id == prepared.mask.id {
                        self.effectConfig.activeCustomMask = updated
                        self.effectConfig.avatarEffect = .customCharacterMask
                    }
                    self.setStatusBanner(neural.isReady
                        ? (neural.isGPENReady ? "HyperSwap-1C + GPEN-256 HD Active: '\(updated.name)'" : "HyperSwap-1C Active: '\(updated.name)'")
                        : "Identity ready • \(neural.loadStatusMessage)", autoDismissSeconds: neural.isReady ? 3.5 : nil)
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.setStatusBanner("Import failed: \(error.localizedDescription)")
                }
            }
        }
    }

    public func selectCustomCharacter(_ mask: CustomCharacterMask) {
        renderBridge.clearNeuralPatch()
        effectConfig.activeCustomMask = mask
        effectConfig.avatarEffect = .customCharacterMask
        if let cg = customMaskImporter.loadMaskCGImage(for: mask) {
            metalEngine?.registerCustomMaskTexture(id: mask.id.uuidString, cgImage: cg)
        }
        if mask.hasNeuralEmbedding {
            neuralSwapEngine.prewarmConditioner(for: mask)
            setStatusBanner(neuralSwapEngine.isReady
                ? (neuralSwapEngine.isGPENReady ? "HyperSwap-1C + GPEN-256 HD: '\(mask.name)'" : "HyperSwap-1C Active: '\(mask.name)'")
                : "Selected '\(mask.name)' • \(neuralSwapEngine.loadStatusMessage)", autoDismissSeconds: neuralSwapEngine.isReady ? 3.0 : nil)
        } else {
            let importer = customMaskImporter
            let neural = neuralSwapEngine
            setStatusBanner("Extracting ArcFace AI identity...", autoDismissSeconds: nil)
            Task.detached(priority: .userInitiated) { [weak self] in
                let upgraded = importer.upgradeMaskWithNeuralLatentIfNeeded(mask)
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    if upgraded.hasNeuralEmbedding {
                        if let idx = self.customCharacterMasks.firstIndex(where: { $0.id == mask.id }) {
                            self.customCharacterMasks[idx] = upgraded
                            try? self.storageManager.saveCustomMasksIndex(self.customCharacterMasks)
                        }
                        if self.effectConfig.activeCustomMask?.id == mask.id {
                            self.effectConfig.activeCustomMask = upgraded
                        }
                        self.setStatusBanner(neural.isReady
                            ? (neural.isGPENReady ? "HyperSwap-1C + GPEN-256 HD: '\(upgraded.name)'" : "HyperSwap-1C Active: '\(upgraded.name)'")
                            : "Identity ready • \(neural.loadStatusMessage)", autoDismissSeconds: neural.isReady ? 3.0 : nil)
                    } else {
                        self.setStatusBanner("Could not detect face for AI swap.")
                    }
                }
            }
        }
    }

    /// Fuses an additional photo/angle into an existing character's ArcFace 512-D embedding (FaceFusion `get_average_face`).
    public func addAngleToCustomCharacter(_ mask: CustomCharacterMask, image: UIImage) {
        setStatusBanner("Fusing new angle into '\(mask.name)'...", autoDismissSeconds: nil)
        let neural = neuralSwapEngine
        Task.detached(priority: .userInitiated) { [weak self] in
            let upright = image.normalizedUpImage(maxDimension: 1800)
            guard let cg = upright.cgImage else {
                await MainActor.run { [weak self] in
                    self?.setStatusBanner("Could not decode image.")
                }
                return
            }
            let tracker = VisionFaceTracker()
            let faces = tracker.detect(in: cg, orientation: .up)
            guard let best = faces.max(by: { ($0.boundingBox.width * $0.boundingBox.height) < ($1.boundingBox.width * $1.boundingBox.height) }),
                  let newLatent = neural.extractSourceLatent(cgImage: cg, face: best) else {
                await MainActor.run { [weak self] in
                    self?.setStatusBanner("No face detected in additional angle.")
                }
                return
            }
            let merged = mask.hasNeuralEmbedding
                ? NeuralFaceSwapEngine.mergeAveragedLatent(
                    existing: mask.sourceLatent512,
                    existingCount: mask.sourceAngleCount,
                    adding: newLatent
                )
                : newLatent
            var updated = mask
            updated.sourceLatent512 = merged
            updated.latentVersion = CustomCharacterMask.currentLatentVersion
            updated.sourceAngleCount = mask.hasNeuralEmbedding ? (mask.sourceAngleCount + 1) : 1

            neural.invalidateConditionerCache(for: updated.id)
            neural.prewarmConditioner(for: updated)

            await MainActor.run { [weak self] in
                guard let self else { return }
                if let idx = self.customCharacterMasks.firstIndex(where: { $0.id == updated.id }) {
                    self.customCharacterMasks[idx] = updated
                    try? self.storageManager.saveCustomMasksIndex(self.customCharacterMasks)
                }
                if self.effectConfig.activeCustomMask?.id == updated.id {
                    self.effectConfig.activeCustomMask = updated
                }
                self.setStatusBanner("Fused \(updated.sourceAngleCount) angles into '\(updated.name)' for sharper likeness!")
            }
        }
    }

    public func wipeAllLocalData() {
        do {
            try lifecycleManager.wipeAllUserData()
            customCharacterMasks.removeAll()
            cachedMaskThumbnails.removeAll()
            renderBridge.clearNeuralPatch()
            if effectConfig.avatarEffect == .customCharacterMask {
                effectConfig.avatarEffect = .none
                effectConfig.activeCustomMask = nil
            }
            storageUsageBytes = storageManager.totalStorageBytes()
            setStatusBanner("All local data and caches erased.")
        } catch {
            setStatusBanner("Failed to wipe data: \(error.localizedDescription)")
        }
    }
}
