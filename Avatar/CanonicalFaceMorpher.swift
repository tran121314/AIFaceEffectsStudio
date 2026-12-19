import Foundation
import UIKit
import CoreGraphics
import simd

extension UIImage {
    /// Normalizes EXIF imageOrientation (.right, .left, .down, mirrored, etc.) into an upright (.up) UIImage
    /// so CGImage pixel rows match visual portrait/landscape orientation without 90-degree rotation bugs.
    public func normalizedUpImage(maxDimension: CGFloat = 1600) -> UIImage {
        let srcW = max(size.width, 1)
        let srcH = max(size.height, 1)
        let scaleFactor = min(1.0, maxDimension / max(srcW, srcH))
        let targetSize = CGSize(
            width: max(1, round(srcW * scaleFactor)),
            height: max(1, round(srcH * scaleFactor))
        )

        if imageOrientation == .up && scaleFactor >= 0.999, cgImage != nil {
            return self
        }

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = false
        return UIGraphicsImageRenderer(size: targetSize, format: format).image { _ in
            self.draw(in: CGRect(origin: .zero, size: targetSize))
        }
    }
}

/// 90-Vertex / 154-Triangle Canonical Delaunay Facial Morphing Engine.
/// Maps exact anatomical facial landmarks (jawline, forehead dome, inner feather ring,
/// eyebrows, eyelids, pupils, nose bridge, nostrils, outer & inner lips) between a source
/// character/face texture and the live tracked user face in real time.
public struct CanonicalFaceMorpher: Sendable {
    public static let vertexCount = 90

    /// Mathematically verified 154-triangle Delaunay triangulation of the 90 canonical face vertices.
    /// Outer boundary is the 24-vertex face hull (0..<24); interior has zero holes or overlaps.
    public static let triangleIndices: [UInt16] = [
        1, 0, 24, 2, 1, 25, 1, 24, 25, 2, 25, 26, 3, 2, 27, 2, 26, 27,
        4, 3, 28, 3, 27, 28, 5, 4, 29, 4, 28, 29, 6, 5, 30, 5, 29, 30,
        7, 6, 31, 6, 30, 31, 8, 7, 32, 7, 31, 32, 9, 8, 32, 10, 9, 33,
        9, 32, 33, 11, 10, 34, 10, 33, 34, 12, 11, 35, 11, 34, 35, 13, 12, 36,
        12, 35, 36, 14, 13, 37, 13, 36, 37, 14, 37, 38, 15, 14, 39, 14, 38, 39,
        16, 15, 40, 15, 39, 40, 17, 16, 41, 16, 40, 41, 18, 17, 42, 17, 41, 42,
        19, 18, 42, 20, 19, 43, 19, 42, 43, 20, 43, 44, 21, 20, 45, 20, 44, 45,
        23, 22, 46, 22, 21, 46, 21, 45, 46, 0, 23, 47, 24, 0, 47, 23, 46, 47,
        24, 47, 48, 47, 46, 48, 48, 46, 49, 46, 45, 50, 49, 46, 50, 50, 45, 51,
        45, 44, 52, 51, 45, 52, 44, 43, 53, 52, 44, 53, 53, 43, 54, 43, 42, 55,
        54, 43, 55, 55, 42, 56, 41, 40, 57, 42, 41, 57, 56, 42, 57, 25, 24, 58,
        24, 48, 58, 48, 49, 59, 58, 48, 59, 49, 50, 59, 50, 51, 60, 59, 50, 60,
        51, 52, 60, 60, 52, 61, 60, 61, 62, 26, 25, 63, 25, 58, 63, 58, 59, 63,
        59, 60, 64, 60, 62, 64, 62, 63, 64, 63, 59, 64, 53, 54, 66, 65, 53, 66,
        54, 55, 66, 55, 56, 67, 66, 55, 67, 56, 57, 67, 40, 39, 68, 57, 40, 68,
        67, 57, 68, 39, 38, 69, 68, 39, 69, 67, 68, 69, 65, 66, 70, 66, 67, 71,
        67, 69, 71, 69, 70, 71, 70, 66, 71, 52, 53, 72, 61, 52, 72, 53, 65, 72,
        62, 61, 73, 61, 72, 73, 65, 70, 73, 72, 65, 73, 27, 26, 75, 26, 63, 75,
        63, 62, 75, 62, 73, 75, 73, 74, 75, 75, 74, 76, 38, 37, 77, 69, 38, 77,
        70, 69, 77, 73, 70, 77, 74, 73, 77, 76, 74, 77, 29, 28, 78, 28, 27, 78,
        27, 75, 79, 78, 27, 79, 76, 77, 80, 75, 76, 80, 79, 75, 80, 77, 37, 81,
        80, 77, 81, 37, 36, 82, 81, 37, 82, 36, 35, 82, 35, 34, 83, 82, 35, 83,
        34, 33, 83, 32, 31, 84, 33, 32, 84, 83, 33, 84, 30, 29, 85, 29, 78, 85,
        31, 30, 85, 84, 31, 85, 78, 79, 86, 85, 78, 86, 80, 81, 87, 79, 80, 87,
        86, 79, 87, 81, 82, 88, 82, 83, 88, 87, 81, 88, 84, 85, 89, 85, 86, 89,
        86, 87, 89, 83, 84, 89, 88, 83, 89, 87, 88, 89
    ]

    public init() {}

    /// Extracts 90 canonical, rotation-consistent normalized [0...1] Top-Left landmarks from a TrackedFace.
    /// Returns nil if the face lacks sufficient Vision landmarks.
    public func extractCanonical90Points(from face: TrackedFace, featherInset: Float = 0.16) -> [SIMD2<Float>]? {
        let lm = face.landmarks
        guard lm.hasFullLandmarks else { return nil }

        // 1. Establish local right & down basis vectors from the two eye centroids
        let cA = centroid(lm.leftEye)
        let cB = centroid(lm.rightEye)
        let rollAxis = SIMD2<Float>(cos(face.headPose.roll), sin(face.headPose.roll))
        let aIsScreenLeft = simd_dot(cA, rollAxis) <= simd_dot(cB, rollAxis)

        let screenLeftEyeRaw = aIsScreenLeft ? lm.leftEye : lm.rightEye
        let screenRightEyeRaw = aIsScreenLeft ? lm.rightEye : lm.leftEye
        let screenLeftPupil = aIsScreenLeft ? lm.leftPupil : lm.rightPupil
        let screenRightPupil = aIsScreenLeft ? lm.rightPupil : lm.leftPupil

        let eyeL = centroid(screenLeftEyeRaw)
        let eyeR = centroid(screenRightEyeRaw)
        let eyeMid = (eyeL + eyeR) * 0.5
        let eyeDelta = eyeR - eyeL
        let interOcular = max(simd_length(eyeDelta), 0.03)
        let rightVec = eyeDelta / interOcular
        let downVec = SIMD2<Float>(-rightVec.y, rightVec.x)

        var points: [SIMD2<Float>] = []
        points.reserveCapacity(Self.vertexCount)

        // 2. [0..<17] Jawline Contour (Screen-Left Temple -> Chin -> Screen-Right Temple)
        let contour17: [SIMD2<Float>]
        if lm.faceContour.count >= 5 {
            var rawContour = lm.faceContour
            if simd_dot(rawContour.first! - eyeMid, rightVec) > simd_dot(rawContour.last! - eyeMid, rightVec) {
                rawContour.reverse()
            }
            contour17 = resamplePolyline(rawContour, count: 17)
        } else {
            contour17 = fallbackJawline(eyeMid: eyeMid, rightVec: rightVec, downVec: downVec, interOcular: interOcular)
        }
        points.append(contentsOf: contour17)

        // 3. [17..<24] Forehead Dome Arc (7 points from Screen-Right Temple over brows to Screen-Left Temple)
        let browA = lm.leftEyebrow.isEmpty ? [eyeL - downVec * (interOcular * 0.28)] : lm.leftEyebrow
        let browB = lm.rightEyebrow.isEmpty ? [eyeR - downVec * (interOcular * 0.28)] : lm.rightEyebrow
        let browPoints = browA + browB
        let templeLeft = contour17[0]
        let templeRight = contour17[16]
        let templeMid = (templeLeft + templeRight) * 0.5

        let maxBrowLift = browPoints.map { simd_dot(templeMid - $0, downVec) }.max() ?? (interOcular * 0.30)
        let foreheadApexLift = max(interOcular * 0.80, maxBrowLift * 1.55)

        for k in 1...7 {
            let t = Float(k) / 8.0
            let angle = Float.pi * t // 0 (right temple) -> pi (left temple)
            let horiz = cos(angle)
            let vert = sin(angle)
            let pt = templeMid + (templeRight - templeMid) * horiz - downVec * (foreheadApexLift * vert)
            points.append(clamp01(pt))
        }

        // 4. [24..<48] Inner Feather Ring (24 points inset toward face center)
        let hullCenter = centroid(Array(points[0..<24]))
        let clampedInset = min(max(featherInset, 0.06), 0.30)
        for i in 0..<24 {
            let outer = points[i]
            points.append(outer + (hullCenter - outer) * clampedInset)
        }

        // 5. [48..<53] Screen-Left Eyebrow (5 pts) & [53..<58] Screen-Right Eyebrow (5 pts)
        let browACenter = centroid(browA)
        let browBCenter = centroid(browB)
        let browAIsLeft = simd_dot(browACenter - eyeMid, rightVec) <= simd_dot(browBCenter - eyeMid, rightVec)
        let leftBrowRaw = orientLeftToRight(browAIsLeft ? browA : browB, rightVec: rightVec)
        let rightBrowRaw = orientLeftToRight(browAIsLeft ? browB : browA, rightVec: rightVec)
        points.append(contentsOf: resamplePolyline(leftBrowRaw, count: 5))
        points.append(contentsOf: resamplePolyline(rightBrowRaw, count: 5))

        // 6. [58..<65] Screen-Left Eye (6 loop + 1 center) & [65..<72] Screen-Right Eye (6 loop + 1 center)
        let leftEyeLoop = resampleLoopByAngle(screenLeftEyeRaw, rightVec: rightVec, downVec: downVec, count: 6)
        points.append(contentsOf: leftEyeLoop.points)
        points.append(screenLeftPupil ?? leftEyeLoop.center)

        let rightEyeLoop = resampleLoopByAngle(screenRightEyeRaw, rightVec: rightVec, downVec: downVec, count: 6)
        points.append(contentsOf: rightEyeLoop.points)
        points.append(screenRightPupil ?? rightEyeLoop.center)

        // 7. [72..<75] Nose Bridge / Crest (3 pts top-to-bottom)
        let rawCrest = lm.noseCrest.isEmpty ? [eyeMid, eyeMid + downVec * (interOcular * 0.45)] : lm.noseCrest
        let sortedCrest = orientTopToBottom(rawCrest, downVec: downVec)
        points.append(contentsOf: resamplePolyline(sortedCrest, count: 3))

        // 8. [75..<78] Nose Base / Nostrils (left nostril, tip, right nostril)
        let sortedNoseLR = orientLeftToRight(lm.nose, rightVec: rightVec)
        if sortedNoseLR.count >= 3 {
            let leftNostril = sortedNoseLR.first!
            let rightNostril = sortedNoseLR.last!
            let noseTip = lm.nose.max(by: { simd_dot($0 - eyeMid, downVec) < simd_dot($1 - eyeMid, downVec) }) ?? centroid(lm.nose)
            points.append(contentsOf: [leftNostril, noseTip, rightNostril])
        } else {
            let tip = sortedCrest.last ?? (eyeMid + downVec * (interOcular * 0.50))
            points.append(contentsOf: [
                tip - rightVec * (interOcular * 0.16),
                tip,
                tip + rightVec * (interOcular * 0.16)
            ])
        }

        // 9. [78..<86] Outer Lips (8 angular loop points)
        let outerMouthLoop = resampleLoopByAngle(lm.outerLips, rightVec: rightVec, downVec: downVec, count: 8)
        points.append(contentsOf: outerMouthLoop.points)

        // 10. [86..<90] Inner Lips (4 angular loop points: left, top, right, bottom)
        let innerSource = lm.innerLips.count >= 3 ? lm.innerLips : lm.outerLips
        let innerMouthLoop = resampleLoopByAngle(innerSource, rightVec: rightVec, downVec: downVec, count: 4)
        points.append(contentsOf: innerMouthLoop.points)

        guard points.count == Self.vertexCount else { return nil }
        return points
    }

    /// Builds the 90 deformed GPU vertices mapping `sourceCanonicalUVs` onto the live `face` landmarks.
    public func buildMorphedMesh(
        liveFace: TrackedFace,
        mask: CustomCharacterMask,
        aspectScale: SIMD2<Float>
    ) -> (vertices: [AvatarVertex], indices: [UInt16])? {
        guard mask.hasCanonicalLandmarks,
              mask.sourceCanonicalUVs.count == Self.vertexCount,
              let livePoints = extractCanonical90Points(from: liveFace, featherInset: mask.featherRadius) else {
            return nil
        }

        let hullCenter = centroid(Array(livePoints[0..<24]))
        let userScale = mask.scale
        let vOffset = mask.verticalOffset * Float(liveFace.boundingBox.height)

        let extraJawOpen = max(0.0, liveFace.expressions.jawOpen - mask.sourceMouthOpenRatio - 0.12)
        let mouthCavityAlpha = min(1.0, extraJawOpen * 1.8)

        var vertices: [AvatarVertex] = []
        vertices.reserveCapacity(Self.vertexCount)

        for i in 0..<Self.vertexCount {
            let rawLive = livePoints[i]
            var adjusted = hullCenter + (rawLive - hullCenter) * userScale
            adjusted.y += vOffset

            let ndc = SIMD2<Float>(
                (adjusted.x * 2.0 - 1.0) * aspectScale.x,
                (1.0 - adjusted.y * 2.0) * aspectScale.y
            )

            // Outer contour ring [0..<24] fades strictly to 0.0; inner vertices [24..<90] are 1.0
            let maskAlpha: Float = (i < 24) ? 0.0 : 1.0

            // Protect eye iris/sclera chroma on vertices [58..<72]; partial protection on lips [78..<90]
            let keepChroma: Float
            if i >= 58 && i <= 71 {
                keepChroma = (i == 64 || i == 71) ? 0.92 : 0.72
            } else if i >= 78 && i <= 89 {
                keepChroma = 0.30
            } else {
                keepChroma = 0.0
            }

            // Inner mouth cavity blending on inner-lip vertices [86..<90] when opening mouth wider than source photo
            let cavity: Float = (i >= 86 && i <= 89) ? mouthCavityAlpha : 0.0

            // Subtle pseudo-depth (higher around nose bridge/tip, lower at contour)
            let depth: Float = (i >= 72 && i <= 77) ? 0.85 : ((i < 24) ? 0.10 : 0.55)

            vertices.append(AvatarVertex(
                positionNDC: ndc,
                uv: mask.sourceCanonicalUVs[i],
                cameraUV: clamp01(adjusted),
                depth: depth,
                maskAlpha: maskAlpha,
                featureKeepChroma: keepChroma,
                mouthCavity: cavity
            ))
        }

        return (vertices, Self.triangleIndices)
    }

    // MARK: - Geometric Resampling Helpers

    private func centroid(_ pts: [SIMD2<Float>]) -> SIMD2<Float> {
        guard !pts.isEmpty else { return SIMD2<Float>(0.5, 0.5) }
        var sum = SIMD2<Float>.zero
        for p in pts { sum += p }
        return sum / Float(pts.count)
    }

    private func clamp01(_ p: SIMD2<Float>) -> SIMD2<Float> {
        SIMD2<Float>(min(max(p.x, 0.0), 1.0), min(max(p.y, 0.0), 1.0))
    }

    private func orientLeftToRight(_ pts: [SIMD2<Float>], rightVec: SIMD2<Float>) -> [SIMD2<Float>] {
        guard pts.count >= 2 else { return pts }
        if simd_dot(pts.first!, rightVec) > simd_dot(pts.last!, rightVec) {
            return Array(pts.reversed())
        }
        return pts
    }

    private func orientTopToBottom(_ pts: [SIMD2<Float>], downVec: SIMD2<Float>) -> [SIMD2<Float>] {
        guard pts.count >= 2 else { return pts }
        if simd_dot(pts.first!, downVec) > simd_dot(pts.last!, downVec) {
            return Array(pts.reversed())
        }
        return pts
    }

    private func resamplePolyline(_ pts: [SIMD2<Float>], count: Int) -> [SIMD2<Float>] {
        guard count > 0 else { return [] }
        guard !pts.isEmpty else { return Array(repeating: SIMD2<Float>(0.5, 0.5), count: count) }
        guard pts.count > 1, count > 1 else { return Array(repeating: pts[0], count: count) }

        var cumDist: [Float] = [0.0]
        cumDist.reserveCapacity(pts.count)
        for i in 1..<pts.count {
            cumDist.append(cumDist[i - 1] + simd_distance(pts[i], pts[i - 1]))
        }
        let total = cumDist.last ?? 0
        guard total > 1e-6 else { return Array(repeating: pts[0], count: count) }

        var result: [SIMD2<Float>] = []
        result.reserveCapacity(count)
        var segIdx = 0
        for k in 0..<count {
            let target = total * (Float(k) / Float(count - 1))
            while segIdx < cumDist.count - 2 && cumDist[segIdx + 1] < target {
                segIdx += 1
            }
            let segLen = max(cumDist[segIdx + 1] - cumDist[segIdx], 1e-6)
            let t = min(max((target - cumDist[segIdx]) / segLen, 0.0), 1.0)
            result.append(pts[segIdx] + (pts[segIdx + 1] - pts[segIdx]) * t)
        }
        return result
    }

    private func resampleLoopByAngle(
        _ pts: [SIMD2<Float>],
        rightVec: SIMD2<Float>,
        downVec: SIMD2<Float>,
        count: Int
    ) -> (points: [SIMD2<Float>], center: SIMD2<Float>) {
        let c = centroid(pts)
        guard pts.count >= 3 else {
            return (Array(repeating: c, count: count), c)
        }

        var angularPairs: [(angle: Float, point: SIMD2<Float>)] = pts.map { p in
            let d = p - c
            let lx = simd_dot(d, rightVec)
            let ly = simd_dot(d, downVec)
            return (atan2(ly, lx), p)
        }
        angularPairs.sort { $0.angle < $1.angle }

        let twoPi = 2.0 * Float.pi
        var wrapped: [(angle: Float, point: SIMD2<Float>)] = []
        wrapped.reserveCapacity(angularPairs.count + 2)
        wrapped.append((angularPairs.last!.angle - twoPi, angularPairs.last!.point))
        wrapped.append(contentsOf: angularPairs)
        wrapped.append((angularPairs.first!.angle + twoPi, angularPairs.first!.point))

        var sampled: [SIMD2<Float>] = []
        sampled.reserveCapacity(count)
        for k in 0..<count {
            let target = -Float.pi + Float(k) * (twoPi / Float(count))
            var idx = 0
            while idx < wrapped.count - 2 && wrapped[idx + 1].angle < target {
                idx += 1
            }
            let span = max(wrapped[idx + 1].angle - wrapped[idx].angle, 1e-6)
            let t = min(max((target - wrapped[idx].angle) / span, 0.0), 1.0)
            let interp = wrapped[idx].point + (wrapped[idx + 1].point - wrapped[idx].point) * t
            sampled.append(interp)
        }
        return (sampled, c)
    }

    private func fallbackJawline(
        eyeMid: SIMD2<Float>,
        rightVec: SIMD2<Float>,
        downVec: SIMD2<Float>,
        interOcular: Float
    ) -> [SIMD2<Float>] {
        var jaw: [SIMD2<Float>] = []
        jaw.reserveCapacity(17)
        for i in 0..<17 {
            let t = Float(i) / 16.0
            let ang = Float.pi * (1.0 - t)
            let lx = cos(ang) * interOcular * 1.15
            let ly = sin(ang) * interOcular * 1.45
            jaw.append(clamp01(eyeMid + rightVec * lx + downVec * ly))
        }
        return jaw
    }
}
