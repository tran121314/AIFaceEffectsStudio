import Foundation
import ARKit
import simd

/// Computes normalized facial expression weights [0...1] from either ARKit 52 BlendShapes
/// or geometric ratios of Vision 2D facial landmarks.
public struct ExpressionAnalyzer: Sendable {
    public init() {}

    /// Maps ARKit TrueDepth blendShape coefficients directly to FacialExpressionState.
    public func analyze(blendShapes: [ARFaceAnchor.BlendShapeLocation: NSNumber], roll: Float) -> FacialExpressionState {
        func val(_ key: ARFaceAnchor.BlendShapeLocation) -> Float {
            min(max(blendShapes[key]?.floatValue ?? 0, 0), 1)
        }

        return FacialExpressionState(
            leftEyeBlink: val(.eyeBlinkLeft),
            rightEyeBlink: val(.eyeBlinkRight),
            jawOpen: val(.jawOpen),
            smileLeft: val(.mouthSmileLeft),
            smileRight: val(.mouthSmileRight),
            browInnerUp: val(.browInnerUp),
            browOuterUpLeft: val(.browOuterUpLeft),
            browOuterUpRight: val(.browOuterUpRight),
            headTilt: max(-1, min(1, roll / (.pi * 0.25))),
            confidence: 0.95
        )
    }

    /// Fallback expression estimation using Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR),
    /// mouth-width smile ratio, and brow-to-eye vertical elevation from Vision landmarks.
    public func analyze(landmarks: NormalizedLandmarkSet, headPose: HeadPose) -> FacialExpressionState {
        let leftBlink = eyeBlinkScore(eyePoints: landmarks.leftEye)
        let rightBlink = eyeBlinkScore(eyePoints: landmarks.rightEye)
        let jawOpen = mouthOpenScore(outerLips: landmarks.outerLips, innerLips: landmarks.innerLips)
        let smile = smileScore(outerLips: landmarks.outerLips, faceContour: landmarks.faceContour)
        let browUp = browElevationScore(
            leftEye: landmarks.leftEye,
            rightEye: landmarks.rightEye,
            leftBrow: landmarks.leftEyebrow,
            rightBrow: landmarks.rightEyebrow
        )

        let hasCorePoints = !landmarks.leftEye.isEmpty && !landmarks.rightEye.isEmpty && !landmarks.outerLips.isEmpty
        let confidence: Float = hasCorePoints ? min(0.80, max(0.35, headPose.confidence * 0.8)) : 0.0

        return FacialExpressionState(
            leftEyeBlink: leftBlink,
            rightEyeBlink: rightBlink,
            jawOpen: jawOpen,
            smileLeft: smile,
            smileRight: smile,
            browInnerUp: browUp,
            browOuterUpLeft: browUp,
            browOuterUpRight: browUp,
            headTilt: max(-1, min(1, headPose.roll / (.pi * 0.25))),
            confidence: confidence
        )
    }

    private func eyeBlinkScore(eyePoints: [SIMD2<Float>]) -> Float {
        guard eyePoints.count >= 4 else { return 0 }
        let xs = eyePoints.map(\.x)
        let ys = eyePoints.map(\.y)
        guard let minX = xs.min(), let maxX = xs.max(), let minY = ys.min(), let maxY = ys.max() else {
            return 0
        }
        let width = max(maxX - minX, 1e-4)
        let height = max(maxY - minY, 0)
        let ear = height / width
        // Typical open eye EAR ~ 0.28..0.38; closed eye EAR ~ 0.08..0.14
        let normalized = (0.28 - ear) / 0.18
        return min(max(normalized, 0), 1)
    }

    private func mouthOpenScore(outerLips: [SIMD2<Float>], innerLips: [SIMD2<Float>]) -> Float {
        let pts = innerLips.count >= 4 ? innerLips : outerLips
        guard pts.count >= 4 else { return 0 }
        let xs = pts.map(\.x)
        let ys = pts.map(\.y)
        guard let minX = xs.min(), let maxX = xs.max(), let minY = ys.min(), let maxY = ys.max() else {
            return 0
        }
        let width = max(maxX - minX, 1e-4)
        let height = max(maxY - minY, 0)
        let mar = height / width
        let normalized = (mar - 0.12) / 0.45
        return min(max(normalized, 0), 1)
    }

    private func smileScore(outerLips: [SIMD2<Float>], faceContour: [SIMD2<Float>]) -> Float {
        guard outerLips.count >= 4, faceContour.count >= 4 else { return 0 }
        guard let lipMinX = outerLips.map(\.x).min(),
              let lipMaxX = outerLips.map(\.x).max(),
              let faceMinX = faceContour.map(\.x).min(),
              let faceMaxX = faceContour.map(\.x).max() else {
            return 0
        }
        let lipWidth = lipMaxX - lipMinX
        let faceWidth = max(faceMaxX - faceMinX, 1e-4)
        let ratio = lipWidth / faceWidth
        let normalized = (ratio - 0.34) / 0.16
        return min(max(normalized, 0), 1)
    }

    private func browElevationScore(
        leftEye: [SIMD2<Float>],
        rightEye: [SIMD2<Float>],
        leftBrow: [SIMD2<Float>],
        rightBrow: [SIMD2<Float>]
    ) -> Float {
        guard !leftEye.isEmpty, !rightEye.isEmpty, !leftBrow.isEmpty, !rightBrow.isEmpty else { return 0 }
        let leftEyeY = leftEye.map(\.y).reduce(0, +) / Float(leftEye.count)
        let rightEyeY = rightEye.map(\.y).reduce(0, +) / Float(rightEye.count)
        let leftBrowY = leftBrow.map(\.y).reduce(0, +) / Float(leftBrow.count)
        let rightBrowY = rightBrow.map(\.y).reduce(0, +) / Float(rightBrow.count)

        let leftEyeX = leftEye.map(\.x).reduce(0, +) / Float(leftEye.count)
        let rightEyeX = rightEye.map(\.x).reduce(0, +) / Float(rightEye.count)
        let interOcular = max(abs(rightEyeX - leftEyeX), 1e-4)

        // In Top-Left coordinates, higher brow means smaller Y value
        let dist = ((leftEyeY - leftBrowY) + (rightEyeY - rightBrowY)) * 0.5
        let ratio = dist / interOcular
        let normalized = (ratio - 0.24) / 0.14
        return min(max(normalized, 0), 1)
    }
}
