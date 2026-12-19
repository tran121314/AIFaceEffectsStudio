import Foundation
import SwiftUI
import Combine
import CoreVideo
import CoreImage
import UIKit

@MainActor
public final class StudioAppState: ObservableObject {
    @Published public var effectConfig: StudioEffectConfiguration = .default
    @Published public var telemetry: PerformanceTelemetry = .initial
    @Published public var qualityTier: RenderQualityTier = .balanced
    @Published public var targetFPS: Int = 30
    @Published public var soundEffectsEnabled: Bool = true {
        didSet { audioEngine.isSoundEffectsEnabled = soundEffectsEnabled }
    }
    @Published public var customCharacterMasks: [CustomCharacterMask] = []
    @Published public var isRecordingLiveVideo: Bool = false
    @Published public var statusBanner: String?
    @Published public var storageUsageBytes: Int64 = 0

    public var latestPixelBuffer: CVPixelBuffer?
    public var latestTrackedFaces: [TrackedFace] = []

    public let cameraCoordinator = CameraSessionCoordinator()
    public let trackingCoordinator = FaceTrackingCoordinator()
    public let metalEngine: MetalRenderingEngine?
    public let photoPipeline: PhotoEffectsPipeline
    public let videoPipeline: VideoProcessingPipeline
    public let audioEngine = StudioAudioEngine()
    public let customMaskImporter = CustomCharacterMaskImporter()
    public let performanceMonitor = PerformanceMonitor()
    public let privacyManager = PrivacyManager.shared
    public let storageManager = LocalStorageManager.shared
    public let modelManager = ModelManager.shared
    public let lifecycleManager = DataLifecycleManager()

    private var frameCounter: Int = 0
    private var inferenceStride: Int = 1

    public init() {
        let sharedMetal = MetalRenderingEngine()
        self.metalEngine = sharedMetal
        let sharedPhoto = PhotoEffectsPipeline(metalEngine: sharedMetal)
        self.photoPipeline = sharedPhoto
        self.videoPipeline = VideoProcessingPipeline(photoPipeline: sharedPhoto)

        self.customCharacterMasks = storageManager.loadCustomMasksIndex()
        self.storageUsageBytes = storageManager.totalStorageBytes()
        wirePipelines()
    }

    private func wirePipelines() {
        cameraCoordinator.onCameraSwitched = { [weak self] _ in
            self?.trackingCoordinator.resetStabilizer()
        }

        cameraCoordinator.onFrameReady = { [weak self] packet in
            guard let self else { return }
            self.handleIncomingCameraPacket(packet)
        }

        performanceMonitor.onThermalStateChanged = { [weak self] state, decision in
            Task { @MainActor in
                guard let self else { return }
                self.telemetry.thermalState = state
                self.inferenceStride = decision.inferenceStride
                if state == .serious || state == .critical {
                    self.cameraCoordinator.applyQuality(decision.recommendedQuality, fps: decision.recommendedFPS)
                    self.statusBanner = "Thermal protection active (\(state == .critical ? "Critical" : "Serious")): adapted quality."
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
        frameCounter += 1
        latestPixelBuffer = packet.pixelBuffer
        let w = CVPixelBufferGetWidth(packet.pixelBuffer)
        let h = CVPixelBufferGetHeight(packet.pixelBuffer)
        telemetry.activeResolution = CGSize(width: w, height: h)
        telemetry.droppedFrames = cameraCoordinator.droppedFrames

        if frameCounter % max(1, inferenceStride) == 0 {
            trackingCoordinator.process(packet: packet) { [weak self] faces, aiMs in
                Task { @MainActor in
                    guard let self else { return }
                    self.latestTrackedFaces = faces
                    self.telemetry.aiProcessingMs = aiMs
                    self.telemetry.facesDetected = faces.count
                    self.telemetry.trackingSource = faces.first?.source ?? self.trackingCoordinator.capabilities.activeSourceForFrontCamera
                    self.cameraCoordinator.releaseFrameSlot()
                }
            }
        } else {
            cameraCoordinator.releaseFrameSlot()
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
        guard let buffer = latestPixelBuffer else {
            statusBanner = "No camera frame available yet."
            return
        }
        let ci = CIImage(cvPixelBuffer: buffer)
        let ctx = CIContext()
        guard let cg = ctx.createCGImage(ci, from: ci.extent) else { return }
        let ui = UIImage(cgImage: cg, scale: 1.0, orientation: .up)
        guard let processed = photoPipeline.renderProcessedPhoto(
            source: ui,
            faces: latestTrackedFaces,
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

    /// Imports a face/character image, normalizes EXIF orientation, extracts 90 Delaunay landmarks, and activates live morphing.
    public func importAndActivateCustomCharacter(image: UIImage, name: String) {
        do {
            let imported = try customMaskImporter.importCharacterGraphic(from: image, name: name)
            customCharacterMasks.insert(imported.mask, at: 0)
            try storageManager.saveCustomMasksIndex(customCharacterMasks)
            if let cg = imported.previewImage.cgImage {
                metalEngine?.registerCustomMaskTexture(id: imported.mask.id.uuidString, cgImage: cg)
            }
            effectConfig.activeCustomMask = imported.mask
            effectConfig.avatarEffect = .customCharacterMask
            storageUsageBytes = storageManager.totalStorageBytes()
            if imported.mask.hasCanonicalLandmarks {
                statusBanner = "90-Point Face Morph & Relighting active: '\(imported.mask.name)'"
            } else {
                statusBanner = "No human landmarks in image — applied '\(imported.mask.name)' as AR mask."
            }
        } catch {
            statusBanner = "Import failed: \(error.localizedDescription)"
        }
    }

    public func selectCustomCharacter(_ mask: CustomCharacterMask) {
        effectConfig.activeCustomMask = mask
        effectConfig.avatarEffect = .customCharacterMask
        if let cg = customMaskImporter.loadMaskCGImage(for: mask) {
            metalEngine?.registerCustomMaskTexture(id: mask.id.uuidString, cgImage: cg)
        }
    }

    public func wipeAllLocalData() {
        do {
            try lifecycleManager.wipeAllUserData()
            customCharacterMasks.removeAll()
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
