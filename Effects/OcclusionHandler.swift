import Foundation
import CoreGraphics

/// Safe occlusion state estimation.
/// When true depth/hand segmentation is unavailable, applies conservative alpha attenuation
/// instead of hallucinating synthetic foreground cutouts.
public struct OcclusionEstimate: Sendable {
    public let hasDepthData: Bool
    public let confidence: Float
    public let recommendedMaskOpacityMultiplier: Float
    public let suspectedPartialOcclusion: Bool
}

public struct OcclusionHandler: Sendable {
    public init() {}

    public func evaluate(for face: TrackedFace, hasDepthBuffer: Bool) -> OcclusionEstimate {
        // Low landmark or face confidence often indicates hand, hair, or glasses occlusion
        let suspected = face.confidence < 0.65 || face.expressions.confidence < 0.35
        if hasDepthBuffer {
            return OcclusionEstimate(
                hasDepthData: true,
                confidence: face.confidence,
                recommendedMaskOpacityMultiplier: suspected ? 0.85 : 1.0,
                suspectedPartialOcclusion: suspected
            )
        } else {
            // Safe fallback: gently soften mask opacity if occlusion is suspected; never draw fake edges
            return OcclusionEstimate(
                hasDepthData: false,
                confidence: face.confidence,
                recommendedMaskOpacityMultiplier: suspected ? 0.72 : 1.0,
                suspectedPartialOcclusion: suspected
            )
        }
    }
}
