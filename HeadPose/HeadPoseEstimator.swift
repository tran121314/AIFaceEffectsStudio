import Foundation
import Vision
import simd

/// Extracts 6-DoF / 3-DoF HeadPose from either ARKit 4x4 face anchor transforms
/// or Vision VNFaceObservation yaw/pitch/roll estimates.
public struct HeadPoseEstimator: Sendable {
    public init() {}

    /// Extracts yaw, pitch, roll, and translation from a 4x4 ARFaceAnchor transform matrix.
    public func estimate(fromARTransform transform: simd_float4x4) -> HeadPose {
        let translation = SIMD3<Float>(
            transform.columns.3.x,
            transform.columns.3.y,
            transform.columns.3.z
        )

        let sy = sqrt(
            transform.columns.0.x * transform.columns.0.x +
            transform.columns.1.x * transform.columns.1.x
        )
        let singular = sy < 1e-6

        let pitch: Float
        let yaw: Float
        let roll: Float

        if !singular {
            pitch = atan2(transform.columns.2.y, transform.columns.2.z)
            yaw = atan2(-transform.columns.2.x, sy)
            roll = atan2(transform.columns.1.x, transform.columns.0.x)
        } else {
            pitch = atan2(-transform.columns.1.z, transform.columns.1.y)
            yaw = atan2(-transform.columns.2.x, sy)
            roll = 0
        }

        return HeadPose(
            yaw: yaw,
            pitch: pitch,
            roll: roll,
            translation: translation,
            confidence: 0.95
        )
    }

    /// Extracts head pose from Vision VNFaceObservation (yaw, pitch, roll) and bounding box scale.
    public func estimate(fromVisionObservation observation: VNFaceObservation, normalizedBox: CGRect) -> HeadPose {
        let yaw = observation.yaw?.floatValue ?? 0
        let roll = observation.roll?.floatValue ?? 0
        let pitch: Float
        if #available(iOS 15.0, *) {
            pitch = observation.pitch?.floatValue ?? 0
        } else {
            pitch = 0
        }

        let centerX = Float(normalizedBox.midX - 0.5)
        let centerY = Float(0.5 - normalizedBox.midY)
        let depthEstimate = -max(0.25, min(1.5, 0.35 / max(Float(normalizedBox.width), 0.1)))

        return HeadPose(
            yaw: yaw,
            pitch: pitch,
            roll: roll,
            translation: SIMD3<Float>(centerX, centerY, depthEstimate),
            confidence: observation.confidence
        )
    }
}
