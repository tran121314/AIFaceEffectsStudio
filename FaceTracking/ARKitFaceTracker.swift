import Foundation
import ARKit
import simd

/// ARKit TrueDepth Face Tracker.
/// Only active on TrueDepth-capable iPhones when using the Front Camera.
/// Provides 52 blendShapes, 6-DoF head pose, and 1220-vertex 3D face mesh.
public final class ARKitFaceTracker: NSObject, @unchecked Sendable {
    public static var isHardwareSupported: Bool {
        ARFaceTrackingConfiguration.isSupported
    }

    private let session = ARSession()
    private let headPoseEstimator = HeadPoseEstimator()
    private let expressionAnalyzer = ExpressionAnalyzer()

    public var onFrameTracked: ((CVPixelBuffer, [TrackedFace], TimeInterval) -> Void)?
    private(set) public var isRunning: Bool = false

    public override init() {
        super.init()
        session.delegate = self
    }

    public func start() {
        guard Self.isHardwareSupported else { return }
        let config = ARFaceTrackingConfiguration()
        config.isLightEstimationEnabled = true
        if #available(iOS 13.0, *) {
            config.maximumNumberOfTrackedFaces = min(2, ARFaceTrackingConfiguration.supportedNumberOfTrackedFaces)
        }
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        isRunning = true
    }

    public func stop() {
        guard isRunning else { return }
        session.pause()
        isRunning = false
    }
}

extension ARKitFaceTracker: ARSessionDelegate {
    public func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let timestamp = frame.timestamp
        let imageSize = frame.camera.imageResolution
        let faceAnchors = frame.anchors.compactMap { $0 as? ARFaceAnchor }

        let tracked: [TrackedFace] = faceAnchors.enumerated().map { idx, anchor in
            let pose = headPoseEstimator.estimate(fromARTransform: anchor.transform)
            let expr = expressionAnalyzer.analyze(blendShapes: anchor.blendShapes, roll: pose.roll)

            let geometry = anchor.geometry
            let vertices = geometry.vertices.map { SIMD3<Float>($0.x, $0.y, $0.z) }
            let uvs = geometry.textureCoordinates.map { SIMD2<Float>($0.x, $0.y) }
            let indices = geometry.triangleIndices.map { UInt16(bitPattern: $0) }

            let projectedBox = projectBoundingBox(
                vertices: vertices,
                anchorTransform: anchor.transform,
                camera: frame.camera,
                imageSize: imageSize
            )

            return TrackedFace(
                trackingID: idx,
                boundingBox: projectedBox,
                landmarks: .empty,
                headPose: pose,
                expressions: expr,
                meshVertices: vertices,
                meshUVs: uvs,
                meshIndices: indices,
                source: .arkitTrueDepth,
                confidence: anchor.isTracked ? 0.98 : 0.25,
                timestamp: timestamp
            )
        }

        onFrameTracked?(frame.capturedImage, tracked, timestamp)
    }

    private func projectBoundingBox(
        vertices: [SIMD3<Float>],
        anchorTransform: simd_float4x4,
        camera: ARCamera,
        imageSize: CGSize
    ) -> CGRect {
        guard !vertices.isEmpty, imageSize.width > 0, imageSize.height > 0 else {
            return CGRect(x: 0.25, y: 0.25, width: 0.5, height: 0.5)
        }

        var minX: CGFloat = 1.0
        var minY: CGFloat = 1.0
        var maxX: CGFloat = 0.0
        var maxY: CGFloat = 0.0

        let step = max(1, vertices.count / 48)
        for i in stride(from: 0, to: vertices.count, by: step) {
            let v = vertices[i]
            let world = anchorTransform * SIMD4<Float>(v.x, v.y, v.z, 1.0)
            let pt = camera.projectPoint(
                SIMD3<Float>(world.x, world.y, world.z),
                orientation: .portrait,
                viewportSize: imageSize
            )
            let nx = min(max(pt.x / imageSize.width, 0), 1)
            let ny = min(max(pt.y / imageSize.height, 0), 1)
            minX = min(minX, nx)
            minY = min(minY, ny)
            maxX = max(maxX, nx)
            maxY = max(maxY, ny)
        }

        return CGRect(
            x: minX,
            y: minY,
            width: max(0.05, maxX - minX),
            height: max(0.05, maxY - minY)
        )
    }
}
