import Foundation
import SwiftUI
import Combine
import CoreVideo
import CoreImage
import UIKit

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

    public let renderBridge = RealtimeRenderBridge()
    public let cameraCoordinator = CameraSessionCoordinator()
    public let trackingCoordinator = FaceTrackingCoordinator()
    public let neuralSwapEngine = NeuralFaceSwapEngine()
    public let metalEngine: MetalRenderingEngine?
    public let photoPipeline: PhotoEffectsPipeline
    public let videoPipeline: VideoProcessingPipeline
    public let audioEngine = StudioAudioEngine()
    public let customMaskImporter: CustomCharacterMaskImporter
    public let performanceMonitor = PerformanceMonitor()
    public let privacyManager = PrivacyManager.shared
    public let storageManager = LocalStorageManager.shared
    public let modelManager = ModelManager.shared
    public let lifecycleManager = DataLifecycleManager()

    private var telemetryTimer: Timer?

    public init() {
        let sharedMetal = MetalRenderingEngine()
        self.metalEngine = sharedMetal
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
                if let err = self.neuralSwapEngine.lastInferenceError,
                   self.effectConfig.avatarEffect == .customCharacterMask,
                   self.statusBanner == nil {
                    self.statusBanner = "Neural error: \(err)"
                }
            }
        }
    }

    private func wirePipelines() {
        cameraCoordinator.onCameraSwitched = { [weak self] _ in
            self?.trackingCoordinator.resetStabilizer()
            self?.renderBridge.clearNeuralPatch()
        }

        // Direct non-blocking 60 FPS camera handoff:
        // 1. Immediately publish camera buffer to RealtimeRenderBridge and release camera slot!
        // 2. Asynchronously trigger drop-if-busy Vision 5-point tracking + ANE InSwapper-128 inference!
        cameraCoordinator.cameraManager.delegate = nil
        cameraCoordinator.onFrameReady = nil

        // Hook CameraSessionCoordinator smoothly while releasing frame slots immediately
        cameraCoordinator.cameraManager.delegate = cameraCoordinator
        cameraCoordinator.onFrameReady = { [weak self] packet in
            guard let self else { return }
            self.handleIncomingCameraPacket(packet)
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

    private func handleIncomingCameraPacket(_ packet: VideoFramePacket) {
        // 1. Immediately push raw camera frame to 60 FPS Metal RenderBridge & free camera inflight slot!
        renderBridge.updateCameraBuffer(packet.pixelBuffer)
        cameraCoordinator.releaseFrameSlot()

        let bridge = renderBridge
        let activeConfig = bridge.currentConfiguration()
        let neural = neuralSwapEngine

        // 2. Non-blocking 5-point landmark tracking (drops immediately if busy -> zero queue lag)
        trackingCoordinator.processIfIdle(packet: packet) { [weak self] faces, trackMs in
            bridge.updateTrackedFaces(faces)

            // 3. Non-blocking Metal GPU HyperSwap-256 face synthesis (drops if GPU busy)
            if activeConfig.avatarEffect == .customCharacterMask,
               let activeMask = activeConfig.activeCustomMask,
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
                Task { @MainActor [weak self] in
                    self?.telemetry.aiProcessingMs = trackMs
                }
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
        let ctx = CIContext()
        guard let cg = ctx.createCGImage(ci, from: ci.extent) else { return }
        let ui = UIImage(cgImage: cg, scale: 1.0, orientation: .up)
        guard let processed = photoPipeline.renderProcessedPhoto(
            source: ui,
            faces: snap.faces,
            effectConfig: effectConfig,
            editParams: PhotoEditParameters(),
            includeWatermark: true
        ) else { return }

        do {
            try await photoPipeline.saveToPhotoLibrary(processed)
            statusBanner = "Photo saved with AI GENERATED EFFECT label."
        } catch {
            statusBanner = error.localizedDescription
        }
    }

    /// Imports any person/character face off the main thread, extracts its 512-D ArcFace identity, and activates HyperSwap-256.
    public func importAndActivateCustomCharacter(image: UIImage, name: String) {
        statusBanner = "Preparing AI face identity..."
        let importer = customMaskImporter
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let imported = try importer.importCharacterGraphic(from: image, name: name)
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.customCharacterMasks.insert(imported.mask, at: 0)
                    try? self.storageManager.saveCustomMasksIndex(self.customCharacterMasks)
                    if let cg = imported.previewImage.cgImage {
                        self.metalEngine?.registerCustomMaskTexture(id: imported.mask.id.uuidString, cgImage: cg)
                    }
                    self.renderBridge.clearNeuralPatch()
                    self.effectConfig.activeCustomMask = imported.mask
                    self.effectConfig.avatarEffect = .customCharacterMask
                    self.storageUsageBytes = self.storageManager.totalStorageBytes()
                    if imported.mask.hasNeuralEmbedding {
                        self.statusBanner = "HyperSwap-256 HD AI Active: '\(imported.mask.name)'"
                    } else {
                        self.statusBanner = "No neural embedding (\(self.neuralSwapEngine.loadStatusMessage))"
                    }
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.statusBanner = "Import failed: \(error.localizedDescription)"
                }
            }
        }
    }

    public func selectCustomCharacter(_ mask: CustomCharacterMask) {
        let upgraded = customMaskImporter.upgradeMaskWithNeuralLatentIfNeeded(mask)
        if upgraded != mask, let idx = customCharacterMasks.firstIndex(where: { $0.id == mask.id }) {
            customCharacterMasks[idx] = upgraded
            try? storageManager.saveCustomMasksIndex(customCharacterMasks)
        }
        renderBridge.clearNeuralPatch()
        effectConfig.activeCustomMask = upgraded
        effectConfig.avatarEffect = .customCharacterMask
        if let cg = customMaskImporter.loadMaskCGImage(for: upgraded) {
            metalEngine?.registerCustomMaskTexture(id: upgraded.id.uuidString, cgImage: cg)
        }
        if upgraded.hasNeuralEmbedding {
            statusBanner = "HyperSwap-256 HD AI: '\(upgraded.name)'"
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
