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
/// from SwiftUI @MainActor state updates, Vision landmark tracking, and CoreML ANE inference.
public final class RealtimeRenderBridge: @unchecked Sendable {
    private let lock = NSLock()

    private var latestPixelBuffer: CVPixelBuffer?
    private var latestFaces: [TrackedFace] = []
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
        lock.unlock()
    }

    public func updateConfiguration(_ config: StudioEffectConfiguration, customCGImage: CGImage?) {
        lock.lock()
        let prevMaskID = configuration.activeCustomMask?.id
        configuration = config
        customMaskCGImage = customCGImage
        if config.activeCustomMask?.id != prevMaskID {
            latestNeuralPatch = nil
        }
        lock.unlock()
    }

    public func updateNeuralPatch(_ patch: NeuralSwappedPatch) {
        lock.lock()
        if configuration.activeCustomMask?.id == patch.maskID {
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

    public func snapshot() -> RenderFrameSnapshot {
        lock.lock()
        defer { lock.unlock() }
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
