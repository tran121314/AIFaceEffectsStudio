import Foundation
import simd

/// 40-byte (5 x SIMD2<Float>, 8-byte aligned) GPU vertex layout shared identically with Metal.
public struct AvatarVertex {
    public var positionNDC: SIMD2<Float>
    public var uv: SIMD2<Float>
    public var cameraUV: SIMD2<Float>
    public var depthAndAlpha: SIMD2<Float>      // x = depth, y = maskAlpha
    public var featureAndMouth: SIMD2<Float>    // x = featureKeepChroma, y = mouthCavity

    public var depth: Float {
        get { depthAndAlpha.x }
        set { depthAndAlpha.x = newValue }
    }

    public var maskAlpha: Float {
        get { depthAndAlpha.y }
        set { depthAndAlpha.y = newValue }
    }

    public init(
        positionNDC: SIMD2<Float>,
        uv: SIMD2<Float>,
        cameraUV: SIMD2<Float> = SIMD2<Float>(0.5, 0.5),
        depth: Float,
        maskAlpha: Float,
        featureKeepChroma: Float = 0.0,
        mouthCavity: Float = 0.0
    ) {
        self.positionNDC = positionNDC
        self.uv = uv
        self.cameraUV = cameraUV
        self.depthAndAlpha = SIMD2<Float>(depth, maskAlpha)
        self.featureAndMouth = SIMD2<Float>(featureKeepChroma, mouthCavity)
    }
}

/// Builds a smooth, expression-driven 2D/3D projected face mesh in Metal NDC coordinates
/// for procedural 3D/AR masks and non-human sticker graphics.
public struct FaceMeshBuilder: Sendable {
    public init() {}

    public func buildMesh(
        for face: TrackedFace,
        scale: Float = 1.12,
        verticalOffset: Float = 0.0,
        enableExpressionWarp: Bool = true,
        aspectScale: SIMD2<Float> = SIMD2<Float>(1.0, 1.0)
    ) -> (vertices: [AvatarVertex], indices: [UInt16]) {
        let cols = 12
        let rows = 12

        let box = face.boundingBox
        let cx = Float(box.midX)
        let cy = Float(box.midY) + verticalOffset * Float(box.height)
        let halfW = Float(box.width) * 0.5 * scale
        let halfH = Float(box.height) * 0.5 * scale

        let roll = face.headPose.roll
        let cosR = cos(roll)
        let sinR = sin(roll)
        let yawSkew = sin(face.headPose.yaw) * 0.22
        let pitchSkew = sin(face.headPose.pitch) * 0.18

        let exprWeight: Float = (enableExpressionWarp && face.expressions.confidence >= 0.30) ? 1.0 : 0.0
        let jawOpen = face.expressions.jawOpen * exprWeight
        let smile = face.expressions.averageSmile * exprWeight
        let leftBlink = face.expressions.leftEyeBlink * exprWeight
        let rightBlink = face.expressions.rightEyeBlink * exprWeight
        let browUp = face.expressions.browInnerUp * exprWeight

        var vertices: [AvatarVertex] = []
        vertices.reserveCapacity(cols * rows)

        for r in 0..<rows {
            let v = Float(r) / Float(rows - 1)
            for c in 0..<cols {
                let u = Float(c) / Float(cols - 1)
                var lx = (u - 0.5) * 2.0
                var ly = (v - 0.5) * 2.0

                let zDome = max(0, 1.0 - (lx * lx + ly * ly) * 0.55)
                lx += yawSkew * zDome
                ly += pitchSkew * zDome

                if v > 0.62 {
                    let t = (v - 0.62) / 0.38
                    ly += jawOpen * 0.32 * t
                    lx *= (1.0 + smile * 0.12 * t)
                }
                if v < 0.34 {
                    let t = (0.34 - v) / 0.34
                    ly -= browUp * 0.14 * t
                }
                let distLE = hypot(u - 0.33, v - 0.38)
                if distLE < 0.14 {
                    let pull = (1.0 - distLE / 0.14) * leftBlink * 0.08
                    ly += (v < 0.38 ? pull : -pull)
                }
                let distRE = hypot(u - 0.67, v - 0.38)
                if distRE < 0.14 {
                    let pull = (1.0 - distRE / 0.14) * rightBlink * 0.08
                    ly += (v < 0.38 ? pull : -pull)
                }

                let rx = lx * halfW * cosR - ly * halfH * sinR
                let ry = lx * halfW * sinR + ly * halfH * cosR

                let camU = cx + rx
                let camV = cy + ry
                let ndc = SIMD2<Float>(
                    (camU * 2.0 - 1.0) * aspectScale.x,
                    (1.0 - camV * 2.0) * aspectScale.y
                )

                let radial = hypot((u - 0.5) * 2.0, (v - 0.5) * 2.0)
                let alpha = max(0.0, min(1.0, (1.05 - radial) / 0.25))

                vertices.append(AvatarVertex(
                    positionNDC: ndc,
                    uv: SIMD2<Float>(u, v),
                    cameraUV: SIMD2<Float>(min(max(camU, 0), 1), min(max(camV, 0), 1)),
                    depth: zDome,
                    maskAlpha: alpha
                ))
            }
        }

        var indices: [UInt16] = []
        indices.reserveCapacity((rows - 1) * (cols - 1) * 6)
        for r in 0..<(rows - 1) {
            for c in 0..<(cols - 1) {
                let tl = UInt16(r * cols + c)
                let tr = tl + 1
                let bl = UInt16((r + 1) * cols + c)
                let br = bl + 1
                indices.append(contentsOf: [tl, bl, tr, tr, bl, br])
            }
        }

        return (vertices, indices)
    }
}
