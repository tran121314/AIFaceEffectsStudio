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

    public let capabilities = DeviceTrackingCapabilities.current

    public init(sensitivity: Float = 0.75) {
        self.stabilizer = AdaptiveLandmarkStabilizer(sensitivity: sensitivity)
    }

    public func resetStabilizer() {
        trackingQueue.async { [weak self] in
            self?.stabilizer.reset()
        }
    }

    public func updateSensitivity(_ sensitivity: Float) {
        stabilizer.updateSensitivity(sensitivity)
    }

    public func process(
        packet: VideoFramePacket,
        completion: @escaping @Sendable ([TrackedFace], Double) -> Void
    ) {
        trackingQueue.async { [weak self] in
            guard let self else { return }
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
                list[0] = self.stabilizer.stabilize(primary)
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
