import Foundation
import CoreVideo

/// Device capability matrix clearly separating TrueDepth ARKit vs Vision fallback.
public struct DeviceTrackingCapabilities: Sendable {
    public let supportsTrueDepthARKit: Bool
    public let supportsVisionLandmarks: Bool
    public let activeSourceForFrontCamera: FaceTrackingSource
    public let activeSourceForBackCamera: FaceTrackingSource

    public static var current: DeviceTrackingCapabilities {
        let arSupported = ARKitFaceTracker.isHardwareSupported
        return DeviceTrackingCapabilities(
            supportsTrueDepthARKit: arSupported,
            supportsVisionLandmarks: true,
            activeSourceForFrontCamera: arSupported ? .arkitTrueDepth : .visionFallback,
            activeSourceForBackCamera: .visionFallback
        )
    }
}

/// Coordinates Vision and ARKit trackers with AdaptiveLandmarkStabilizer on a dedicated tracking queue.
public final class FaceTrackingCoordinator: @unchecked Sendable {
    private let trackingQueue = DispatchQueue(label: "com.aifaceeffects.tracking", qos: .userInteractive)
    private let visionTracker = VisionFaceTracker()
    private let stabilizer: AdaptiveLandmarkStabilizer
    private let busyLock = NSLock()
    private var isTrackingBusy: Bool = false

    public let capabilities = DeviceTrackingCapabilities.current

    public init(sensitivity: Float = 0.85) {
        self.stabilizer = AdaptiveLandmarkStabilizer(sensitivity: sensitivity)
    }

    public func resetStabilizer() {
        trackingQueue.async { [weak self] in
            self?.visionTracker.resetTemporalState()
            self?.stabilizer.reset()
        }
    }

    public func updateSensitivity(_ sensitivity: Float) {
        stabilizer.updateSensitivity(sensitivity)
    }

    /// Non-blocking real-time tracking: drops frame if trackingQueue is currently busy,
    /// ensuring camera preview always stays locked at 60 FPS without backlog lag.
    public func processIfIdle(
        packet: VideoFramePacket,
        completion: @escaping @Sendable ([TrackedFace], Double) -> Void
    ) {
        busyLock.lock()
        guard !isTrackingBusy else {
            busyLock.unlock()
            return
        }
        isTrackingBusy = true
        busyLock.unlock()

        trackingQueue.async { [weak self] in
            guard let self else { return }
            defer {
                self.busyLock.lock()
                self.isTrackingBusy = false
                self.busyLock.unlock()
            }
            let start = CFAbsoluteTimeGetCurrent()
            let rawFaces = self.visionTracker.track(
                pixelBuffer: packet.pixelBuffer,
                timestamp: packet.timestampSeconds,
                cameraPosition: packet.cameraPosition,
                orientation: packet.orientation,
                alreadyOrientedAndMirrored: true
            )

            let stabilized: [TrackedFace]
            if let primary = rawFaces.first {
                var list = rawFaces
                var smoothedPrimary = self.stabilizer.stabilize(primary)
                // Keep raw co-registered 76 landmarks for zero out-of-phase skew during fast blinks/smiles;
                // rigid 4-DOF similarity smoothing is performed by `UmeyamaMatrixStabilizer` in MetalRenderingEngine.
                smoothedPrimary.landmarks = primary.landmarks
                list[0] = smoothedPrimary
                stabilized = list
            } else {
                stabilized = []
            }

            let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            completion(stabilized, elapsedMs)
        }
    }

    public func detectInStaticImage(_ cgImage: CGImage) -> [TrackedFace] {
        visionTracker.detect(in: cgImage, orientation: .up)
    }
}
