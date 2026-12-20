import Foundation
import Vision
import CoreVideo
import CoreGraphics
import simd

/// Vision-based face detector & 76-point landmark tracker.
/// Works on all iOS 16+ devices (including non-TrueDepth iPhones and rear camera mode).
public final class VisionFaceTracker: @unchecked Sendable {
    private let normalizer = OrientationNormalizer()
    private let headPoseEstimator = HeadPoseEstimator()
    private let expressionAnalyzer = ExpressionAnalyzer()
    private let sequenceHandler = VNSequenceRequestHandler()
    private let fastRectRequest: VNDetectFaceRectanglesRequest = {
        let req = VNDetectFaceRectanglesRequest()
        req.revision = VNDetectFaceRectanglesRequestRevision3
        return req
    }()
    private let landmarksRequest: VNDetectFaceLandmarksRequest = {
        let req = VNDetectFaceLandmarksRequest()
        req.revision = VNDetectFaceLandmarksRequestRevision3
        req.constellation = .constellation76Points
        return req
    }()

    private var cachedVisionBoxes: [CGRect] = []
    private var roiFrameCounter: Int = 0

    public init() {}

    public func resetTemporalState() {
        cachedVisionBoxes.removeAll()
        roiFrameCounter = 0
    }

    /// Runs high-speed Temporal-ROI + ANE Vision 76-point landmark regression (~2.2ms on ROI frames, ~6ms on keyframe rect scan).
    public func track(
        pixelBuffer: CVPixelBuffer,
        timestamp: TimeInterval,
        cameraPosition: CameraPosition,
        orientation: StudioOrientation,
        alreadyOrientedAndMirrored: Bool = true
    ) -> [TrackedFace] {
        let exif: CGImagePropertyOrientation = alreadyOrientedAndMirrored
            ? .up
            : normalizer.exifOrientation(for: orientation, cameraPosition: cameraPosition)

        do {
            roiFrameCounter += 1
            var usedROI = false

            if !cachedVisionBoxes.isEmpty && (roiFrameCounter % 4 != 0) {
                let seededObs = cachedVisionBoxes.map { box -> VNFaceObservation in
                    let padX = box.width * 0.14
                    let padY = box.height * 0.14
                    let expanded = CGRect(
                        x: max(0.0, box.minX - padX),
                        y: max(0.0, box.minY - padY),
                        width: min(1.0 - max(0.0, box.minX - padX), box.width + padX * 2.0),
                        height: min(1.0 - max(0.0, box.minY - padY), box.height + padY * 2.0)
                    )
                    return VNFaceObservation(boundingBox: expanded)
                }
                landmarksRequest.inputFaceObservations = seededObs
                try sequenceHandler.perform([landmarksRequest], on: pixelBuffer, orientation: exif)
                if let res = landmarksRequest.results,
                   !res.isEmpty,
                   res.allSatisfy({ obs in
                       guard obs.confidence >= 0.50, let lm = obs.landmarks else { return false }
                       return (lm.leftEye?.pointCount ?? 0) >= 3 &&
                              (lm.rightEye?.pointCount ?? 0) >= 3 &&
                              (lm.outerLips?.pointCount ?? 0) >= 4
                   }) {
                    usedROI = true
                    cachedVisionBoxes = res.map { $0.boundingBox }
                }
            }

            if !usedROI {
                try sequenceHandler.perform([fastRectRequest], on: pixelBuffer, orientation: exif)
                guard let rects = fastRectRequest.results, !rects.isEmpty else {
                    cachedVisionBoxes.removeAll()
                    return []
                }
                cachedVisionBoxes = rects.map { $0.boundingBox }
                landmarksRequest.inputFaceObservations = rects
                try sequenceHandler.perform([landmarksRequest], on: pixelBuffer, orientation: exif)
            }
        } catch {
            cachedVisionBoxes.removeAll()
            return []
        }

        guard let observations = landmarksRequest.results, !observations.isEmpty else {
            cachedVisionBoxes.removeAll()
            return []
        }

        let mirrorPoints = !alreadyOrientedAndMirrored && cameraPosition == .front
        return observations.enumerated().map { idx, obs in
            buildTrackedFace(from: obs, index: idx, mirror: mirrorPoints, timestamp: timestamp)
        }
    }

    /// Runs Vision 76-point constellation face landmark detection on a static CGImage.
    public func detect(in cgImage: CGImage, orientation: CGImagePropertyOrientation = .up) -> [TrackedFace] {
        let request = VNDetectFaceLandmarksRequest()
        request.revision = VNDetectFaceLandmarksRequestRevision3
        request.constellation = .constellation76Points
        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: orientation, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return []
        }
        guard let observations = request.results else { return [] }
        return observations.enumerated().map { idx, obs in
            buildTrackedFace(from: obs, index: idx, mirror: false, timestamp: 0)
        }
    }

    private func buildTrackedFace(
        from observation: VNFaceObservation,
        index: Int,
        mirror: Bool,
        timestamp: TimeInterval
    ) -> TrackedFace {
        let box = normalizer.normalizeVisionBoundingBox(observation.boundingBox, mirrorHorizontally: mirror)
        let landmarks = extractLandmarks(from: observation, mirror: mirror)
        let pose = headPoseEstimator.estimate(fromVisionObservation: observation, normalizedBox: box)
        let expression = expressionAnalyzer.analyze(landmarks: landmarks, headPose: pose)
        let syntheticMesh = buildSyntheticFaceMesh(boundingBox: box, landmarks: landmarks, expressions: expression)

        return TrackedFace(
            trackingID: index,
            boundingBox: box,
            landmarks: landmarks,
            headPose: pose,
            expressions: expression,
            meshVertices: syntheticMesh.vertices,
            meshUVs: syntheticMesh.uvs,
            meshIndices: syntheticMesh.indices,
            source: .visionFallback,
            confidence: observation.confidence,
            timestamp: timestamp
        )
    }

    private func extractLandmarks(from obs: VNFaceObservation, mirror: Bool) -> NormalizedLandmarkSet {
        guard let lm = obs.landmarks else { return .empty }
        let box = obs.boundingBox

        func mapRegion(_ region: VNFaceLandmarkRegion2D?) -> [SIMD2<Float>] {
            guard let region else { return [] }
            return region.normalizedPoints.map { pt in
                normalizer.normalizeVisionPoint(pt, within: box, mirrorHorizontally: mirror)
            }
        }

        let leftPupil = mapRegion(lm.leftPupil).first
        let rightPupil = mapRegion(lm.rightPupil).first

        return NormalizedLandmarkSet(
            leftEye: mapRegion(lm.leftEye),
            rightEye: mapRegion(lm.rightEye),
            leftEyebrow: mapRegion(lm.leftEyebrow),
            rightEyebrow: mapRegion(lm.rightEyebrow),
            nose: mapRegion(lm.nose),
            noseCrest: mapRegion(lm.noseCrest),
            outerLips: mapRegion(lm.outerLips),
            innerLips: mapRegion(lm.innerLips),
            faceContour: mapRegion(lm.faceContour),
            leftPupil: leftPupil,
            rightPupil: rightPupil
        )
    }

    /// Generates a lightweight 5x5 deformable face mesh aligned to the tracked bounding box
    /// and modulated by jawOpen/smile/blink expressions when ARKit 1220-vertex mesh is unavailable.
    private func buildSyntheticFaceMesh(
        boundingBox: CGRect,
        landmarks: NormalizedLandmarkSet,
        expressions: FacialExpressionState
    ) -> (vertices: [SIMD3<Float>], uvs: [SIMD2<Float>], indices: [UInt16]) {
        let cols = 6
        let rows = 6
        var vertices: [SIMD3<Float>] = []
        var uvs: [SIMD2<Float>] = []
        var indices: [UInt16] = []

        let minX = Float(boundingBox.minX)
        let minY = Float(boundingBox.minY)
        let width = Float(boundingBox.width)
        let height = Float(boundingBox.height)

        for r in 0..<rows {
            let v = Float(r) / Float(rows - 1)
            for c in 0..<cols {
                let u = Float(c) / Float(cols - 1)
                var x = minX + u * width
                var y = minY + v * height

                // Apply expression-driven mesh deformation on mouth/jaw and brow regions
                if v > 0.65 {
                    let jawInfluence = (v - 0.65) / 0.35
                    y += expressions.jawOpen * height * 0.14 * jawInfluence
                    let dxFromCenter = u - 0.5
                    x += dxFromCenter * expressions.averageSmile * width * 0.10 * jawInfluence
                }
                if v < 0.30 {
                    let browInfluence = (0.30 - v) / 0.30
                    y -= expressions.browInnerUp * height * 0.06 * browInfluence
                }

                // Approximate facial dome curvature in Z
                let dx = (u - 0.5) * 2.0
                let dy = (v - 0.5) * 2.0
                let z = max(0, 1.0 - (dx * dx + dy * dy) * 0.6) * 0.12

                vertices.append(SIMD3<Float>(x, y, z))
                uvs.append(SIMD2<Float>(u, v))
            }
        }

        for r in 0..<(rows - 1) {
            for c in 0..<(cols - 1) {
                let topLeft = UInt16(r * cols + c)
                let topRight = topLeft + 1
                let bottomLeft = UInt16((r + 1) * cols + c)
                let bottomRight = bottomLeft + 1
                indices.append(contentsOf: [topLeft, bottomLeft, topRight, topRight, bottomLeft, bottomRight])
            }
        }

        return (vertices, uvs, indices)
    }
}
