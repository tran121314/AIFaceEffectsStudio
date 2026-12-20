import Foundation
import CoreVideo
import CoreGraphics

public struct RenderFrameSnapshot: @unchecked Sendable {
    public let pixelBuffer: CVPixelBuffer?
    public let faces: [TrackedFace]
    public let configuration: StudioEffectConfiguration
    public let customMaskCGImage: CGImage?
    public let neuralPatch: NeuralSwappedPatch?
}

/// High-throughput, lock-protected render bridge decoupling the 60 FPS MTKView render thread
/// from SwiftUI @MainActor state updates, Vision landmark tracking, and CoreML HyperSwap-256 GPU inference.
public final class RealtimeRenderBridge: @unchecked Sendable {
    private let lock = NSLock()

    private var latestPixelBuffer: CVPixelBuffer?
    private var latestFaces: [TrackedFace] = []
    private var consecutiveEmptyFaceFrames: Int = 0
    private var configuration: StudioEffectConfiguration = .default
    private var customMaskCGImage: CGImage?
    private var latestNeuralPatch: NeuralSwappedPatch?

    private var renderedFrameCount: Int = 0
    private var lastFPSWindowStart: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()
    private var currentFPS: Double = 0
    private var lastRenderMs: Double = 0
    private var lastNeuralMs: Double = 0

    public init() {}

    public func updateCameraBuffer(_ buffer: CVPixelBuffer) {
        lock.lock()
        latestPixelBuffer = buffer
        lock.unlock()
    }

    public func updateTrackedFaces(_ faces: [TrackedFace]) {
        lock.lock()
        latestFaces = faces
        if faces.isEmpty {
            consecutiveEmptyFaceFrames += 1
            if consecutiveEmptyFaceFrames >= 4 {
                latestNeuralPatch = nil
            }
        } else {
            consecutiveEmptyFaceFrames = 0
        }
        lock.unlock()
    }

    public func updateConfiguration(_ config: StudioEffectConfiguration, customCGImage: CGImage?) {
        lock.lock()
        let prevMaskID = configuration.activeCustomMask?.id
        configuration = config
        customMaskCGImage = customCGImage
        if config.activeCustomMask?.id != prevMaskID || config.avatarEffect != .customCharacterMask {
            latestNeuralPatch = nil
        }
        lock.unlock()
    }

    public func updateNeuralPatch(_ patch: NeuralSwappedPatch) {
        lock.lock()
        if configuration.avatarEffect == .customCharacterMask,
           configuration.activeCustomMask?.id == patch.maskID {
            latestNeuralPatch = patch
            lastNeuralMs = patch.inferenceTimeMs
        }
        lock.unlock()
    }

    public func clearNeuralPatch() {
        lock.lock()
        latestNeuralPatch = nil
        lock.unlock()
    }

    public func currentConfiguration() -> StudioEffectConfiguration {
        lock.lock()
        defer { lock.unlock() }
        return configuration
    }

    public func snapshot() -> RenderFrameSnapshot {
        lock.lock()
        defer { lock.unlock() }

        // Always return the fresh live 60 FPS camera buffer & live faces so the preview NEVER
        // stalls into a slideshow or starves AVCaptureSession's CVPixelBuffer pool!
        // `MetalRenderingEngine` reprojects `latestNeuralPatch` onto the live One-Euro-stabilized
        // 5-point Umeyama matrix every single frame for butter-smooth 60 FPS tracking.
        return RenderFrameSnapshot(
            pixelBuffer: latestPixelBuffer,
            faces: latestFaces,
            configuration: configuration,
            customMaskCGImage: customMaskCGImage,
            neuralPatch: latestNeuralPatch
        )
    }

    public func recordRenderCompleted(durationMs: Double) {
        let now = CFAbsoluteTimeGetCurrent()
        lock.lock()
        renderedFrameCount += 1
        lastRenderMs = durationMs
        let elapsed = now - lastFPSWindowStart
        if elapsed >= 0.5 {
            currentFPS = Double(renderedFrameCount) / elapsed
            renderedFrameCount = 0
            lastFPSWindowStart = now
        }
        lock.unlock()
    }

    public func metrics() -> (fps: Double, renderMs: Double, neuralMs: Double, facesCount: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (currentFPS, lastRenderMs, lastNeuralMs, latestFaces.count)
    }
}
