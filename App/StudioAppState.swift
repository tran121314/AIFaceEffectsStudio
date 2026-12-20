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
    @Published public var statusBanner: String? {
        didSet {
            guard let msg = statusBanner else { return }
            Task { @MainActor [weak self] in
                try? await Task.sleep(nanoseconds: 3_500_000_000)
                if self?.statusBanner == msg {
                    self?.statusBanner = nil
                }
            }
        }
    }
    @Published public var storageUsageBytes: Int64 = 0
    @Published public var neuralEngineStatus: String = "Initializing..."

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
        syncConfigToBridge()
        wirePipelines()
        startTelemetryPolling()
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
        // Update SwiftUI telemetry UI at 4 Hz (250ms) so @Published never chokes 60 FPS Metal rendering
        telemetryTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                let m = self.renderBridge.metrics()
                self.telemetry.fps = m.fps
                self.telemetry.renderTimeMs = m.renderMs
                if m.neuralMs > 0 {
                    self.telemetry.aiProcessingMs = m.neuralMs
                }
                self.telemetry.facesDetected = m.facesCount
                self.telemetry.droppedFrames = self.cameraCoordinator.droppedFrames
                let statusMsg = self.neuralSwapEngine.loadStatusMessage
                if self.neuralEngineStatus != statusMsg {
                    self.neuralEngineStatus = statusMsg
                }
                if let err = self.neuralSwapEngine.lastInferenceError,
                   self.effectConfig.avatarEffect == .customCharacterMask,
                   self.statusBanner == nil {
                    self.statusBanner = "Neural error: \(err)"
                } else if self.effectConfig.avatarEffect == .customCharacterMask,
                          !self.neuralSwapEngine.isReady,
                          (self.statusBanner == nil || self.statusBanner?.contains("Loading") == true || self.statusBanner?.contains("Starting") == true) {
                    self.statusBanner = statusMsg
                } else if self.effectConfig.avatarEffect == .customCharacterMask,
                          self.neuralSwapEngine.isReady,
                          let current = self.statusBanner,
                          (current.contains("Loading") || current.contains("Starting")) {
                    self.statusBanner = statusMsg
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
            Task { @MainActor in
                owner.telemetry.aiProcessingMs = ms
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
                    self.statusBanner = "Thermal protection active: adapted quality."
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
            statusBanner = "No camera frame available yet."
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
            statusBanner = "Failed to render photo."
            return
        }

        do {
            try await photoPipeline.saveToPhotoLibrary(processed)
            statusBanner = "Photo saved with AI GENERATED EFFECT label."
        } catch {
            statusBanner = error.localizedDescription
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
            statusBanner = "Recording live MP4..."
        } else {
            metalEngine?.isRecordingActive = false
            metalEngine?.onRecordedFrame = nil
            isRecordingLiveVideo = false
            statusBanner = "Saving video..."
            if let savedURL = await liveVideoRecorder.stop() {
                do {
                    try await saveVideoURLToPhotos(savedURL)
                    statusBanner = "Live video saved to Photos."
                } catch {
                    statusBanner = error.localizedDescription
                }
                try? FileManager.default.removeItem(at: savedURL)
            } else {
                statusBanner = "Recording stopped (no frames captured)."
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
        statusBanner = "Detecting face..."
        let importer = customMaskImporter
        let neural = neuralSwapEngine
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let prepared = try importer.prepareFaceThumbnailOnly(from: image, name: name)
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.customCharacterMasks.insert(prepared.mask, at: 0)
                    try? self.storageManager.saveCustomMasksIndex(self.customCharacterMasks)
                    if let cg = prepared.previewImage.cgImage {
                        self.metalEngine?.registerCustomMaskTexture(id: prepared.mask.id.uuidString, cgImage: cg)
                    }
                    self.renderBridge.clearNeuralPatch()
                    self.effectConfig.activeCustomMask = prepared.mask
                    self.effectConfig.avatarEffect = .customCharacterMask
                    self.storageUsageBytes = self.storageManager.totalStorageBytes()
                    self.statusBanner = prepared.detectedFace != nil
                        ? "Extracting ArcFace AI identity..."
                        : "No face detected in photo."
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
                    self.statusBanner = neural.isReady
                        ? (neural.isGPENReady ? "HyperSwap-1C + GPEN-256 HD Active: '\(updated.name)'" : "HyperSwap-1C Active: '\(updated.name)'")
                        : "Identity ready • \(neural.loadStatusMessage)"
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.statusBanner = "Import failed: \(error.localizedDescription)"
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
            statusBanner = neuralSwapEngine.isReady
                ? (neuralSwapEngine.isGPENReady ? "HyperSwap-1C + GPEN-256 HD: '\(mask.name)'" : "HyperSwap-1C Active: '\(mask.name)'")
                : "Selected '\(mask.name)' • \(neuralSwapEngine.loadStatusMessage)"
        } else {
            let importer = customMaskImporter
            let neural = neuralSwapEngine
            statusBanner = "Extracting ArcFace AI identity..."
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
                        self.statusBanner = neural.isReady
                            ? (neural.isGPENReady ? "HyperSwap-1C + GPEN-256 HD: '\(upgraded.name)'" : "HyperSwap-1C Active: '\(upgraded.name)'")
                            : "Identity ready • \(neural.loadStatusMessage)"
                    } else {
                        self.statusBanner = "Could not detect face for AI swap."
                    }
                }
            }
        }
    }

    /// Fuses an additional photo/angle into an existing character's ArcFace 512-D embedding (FaceFusion `get_average_face`).
    public func addAngleToCustomCharacter(_ mask: CustomCharacterMask, image: UIImage) {
        statusBanner = "Fusing new angle into '\(mask.name)'..."
        let neural = neuralSwapEngine
        Task.detached(priority: .userInitiated) { [weak self] in
            let upright = image.normalizedUpImage(maxDimension: 1800)
            guard let cg = upright.cgImage else {
                await MainActor.run { [weak self] in
                    self?.statusBanner = "Could not decode image."
                }
                return
            }
            let tracker = VisionFaceTracker()
            let faces = tracker.detect(in: cg, orientation: .up)
            guard let best = faces.max(by: { ($0.boundingBox.width * $0.boundingBox.height) < ($1.boundingBox.width * $1.boundingBox.height) }),
                  let newLatent = neural.extractSourceLatent(cgImage: cg, face: best) else {
                await MainActor.run { [weak self] in
                    self?.statusBanner = "No face detected in additional angle."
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
                self.statusBanner = "Fused \(updated.sourceAngleCount) angles into '\(updated.name)' for sharper likeness!"
            }
        }
    }

    public func wipeAllLocalData() {
        do {
            try lifecycleManager.wipeAllUserData()
            customCharacterMasks.removeAll()
            renderBridge.clearNeuralPatch()
            if effectConfig.avatarEffect == .customCharacterMask {
                effectConfig.avatarEffect = .none
                effectConfig.activeCustomMask = nil
            }
            storageUsageBytes = storageManager.totalStorageBytes()
            statusBanner = "All local data and caches erased."
        } catch {
            statusBanner = "Failed to wipe data: \(error.localizedDescription)"
        }
    }
}
