import XCTest
import simd
@testable import AIFaceEffectsStudio

final class AvatarAndPrivacyTests: XCTestCase {
    func testAllTenBuiltInAvatarPresetsPresent() {
        XCTAssertEqual(AvatarEffectCatalog.allPresets.count, 10)
        for preset in AvatarEffectCatalog.allPresets {
            XCTAssertFalse(preset.license.isEmpty)
        }
    }

    func testAvatarVertexExactGPULayoutIs40Bytes() {
        XCTAssertEqual(MemoryLayout<AvatarVertex>.stride, 40)
        XCTAssertEqual(MemoryLayout<AvatarVertex>.size, 40)
    }

    func testUmeyamaFivePointSimilarityRoundTripAndNoDistortion() {
        let aligner = UmeyamaAligner()
        let src5: [SIMD2<Float>] = [
            SIMD2<Float>(260, 480),
            SIMD2<Float>(460, 476),
            SIMD2<Float>(360, 590),
            SIMD2<Float>(285, 710),
            SIMD2<Float>(435, 708)
        ]
        let m128 = aligner.estimateSimilarity(source5: src5, targetSize: 128)
        let inv = m128.inverted
        for pt in src5 {
            let mapped = m128.apply(pt)
            let roundTrip = inv.apply(mapped)
            XCTAssertEqual(roundTrip.x, pt.x, accuracy: 1e-2)
            XCTAssertEqual(roundTrip.y, pt.y, accuracy: 1e-2)
        }
        // Proper similarity matrix must preserve orthogonal equal-norm rows (no fat non-uniform stretching!)
        let normRow0 = hypot(m128.m00, m128.m01)
        let normRow1 = hypot(m128.m10, m128.m11)
        XCTAssertEqual(normRow0, normRow1, accuracy: 1e-5)
    }

    func testCanonicalFaceMorpherExtracts90VerticesAnd154Triangles() {
        let morpher = CanonicalFaceMorpher()
        let lm = NormalizedLandmarkSet(
            leftEye: [SIMD2<Float>(0.30, 0.39), SIMD2<Float>(0.33, 0.37), SIMD2<Float>(0.37, 0.37), SIMD2<Float>(0.40, 0.39), SIMD2<Float>(0.37, 0.41), SIMD2<Float>(0.33, 0.41)],
            rightEye: [SIMD2<Float>(0.60, 0.39), SIMD2<Float>(0.63, 0.37), SIMD2<Float>(0.67, 0.37), SIMD2<Float>(0.70, 0.39), SIMD2<Float>(0.67, 0.41), SIMD2<Float>(0.63, 0.41)],
            leftEyebrow: [SIMD2<Float>(0.27, 0.32), SIMD2<Float>(0.34, 0.30), SIMD2<Float>(0.42, 0.32)],
            rightEyebrow: [SIMD2<Float>(0.58, 0.32), SIMD2<Float>(0.66, 0.30), SIMD2<Float>(0.73, 0.32)],
            nose: [SIMD2<Float>(0.45, 0.55), SIMD2<Float>(0.50, 0.57), SIMD2<Float>(0.55, 0.55)],
            noseCrest: [SIMD2<Float>(0.50, 0.39), SIMD2<Float>(0.50, 0.47), SIMD2<Float>(0.50, 0.54)],
            outerLips: [SIMD2<Float>(0.40, 0.68), SIMD2<Float>(0.45, 0.64), SIMD2<Float>(0.50, 0.64), SIMD2<Float>(0.55, 0.64), SIMD2<Float>(0.60, 0.68), SIMD2<Float>(0.55, 0.72), SIMD2<Float>(0.50, 0.73), SIMD2<Float>(0.45, 0.72)],
            innerLips: [SIMD2<Float>(0.43, 0.68), SIMD2<Float>(0.50, 0.67), SIMD2<Float>(0.57, 0.68), SIMD2<Float>(0.50, 0.70)],
            faceContour: [SIMD2<Float>(0.18, 0.38), SIMD2<Float>(0.22, 0.58), SIMD2<Float>(0.34, 0.76), SIMD2<Float>(0.50, 0.84), SIMD2<Float>(0.66, 0.76), SIMD2<Float>(0.78, 0.58), SIMD2<Float>(0.82, 0.38)],
            leftPupil: SIMD2<Float>(0.35, 0.39),
            rightPupil: SIMD2<Float>(0.65, 0.39)
        )
        let face = TrackedFace(
            boundingBox: CGRect(x: 0.18, y: 0.18, width: 0.64, height: 0.68),
            landmarks: lm,
            headPose: .neutral,
            expressions: FacialExpressionState(jawOpen: 0.25, confidence: 0.95),
            source: .visionFallback,
            confidence: 0.98,
            timestamp: 1.0
        )

        let pts = morpher.extractCanonical90Points(from: face)
        XCTAssertNotNil(pts)
        XCTAssertEqual(pts?.count, 90)
        XCTAssertEqual(CanonicalFaceMorpher.triangleIndices.count, 154 * 3)

        let mask = CustomCharacterMask(
            name: "MorphTest",
            imageFileName: "test.png",
            hasCanonicalLandmarks: true,
            sourceCanonicalUVs: pts!
        )
        let built = morpher.buildMorphedMesh(liveFace: face, mask: mask, aspectScale: SIMD2(1.0, 1.0))
        XCTAssertNotNil(built)
        XCTAssertEqual(built?.vertices.count, 90)
        // Outer contour ring [0..<24] must have alpha == 0.0 to eliminate background circle
        for i in 0..<24 {
            XCTAssertEqual(built!.vertices[i].maskAlpha, 0.0, accuracy: 1e-6)
        }
        // Inner face vertices [24..<90] must have alpha == 1.0
        for i in 24..<90 {
            XCTAssertEqual(built!.vertices[i].maskAlpha, 1.0, accuracy: 1e-6)
        }
    }

    func testFaceMeshBuilderGeneratesValidGeometryAndRespondsToExpressions() {
        let builder = FaceMeshBuilder()
        let neutralFace = TrackedFace(
            boundingBox: CGRect(x: 0.2, y: 0.2, width: 0.6, height: 0.6),
            landmarks: .empty,
            headPose: .neutral,
            expressions: FacialExpressionState(jawOpen: 0.0, confidence: 0.9),
            source: .visionFallback,
            confidence: 0.95,
            timestamp: 1.0
        )
        let openMouthFace = TrackedFace(
            boundingBox: CGRect(x: 0.2, y: 0.2, width: 0.6, height: 0.6),
            landmarks: .empty,
            headPose: .neutral,
            expressions: FacialExpressionState(jawOpen: 0.9, confidence: 0.9),
            source: .visionFallback,
            confidence: 0.95,
            timestamp: 1.033
        )

        let neutralMesh = builder.buildMesh(for: neutralFace)
        let openMesh = builder.buildMesh(for: openMouthFace)

        XCTAssertEqual(neutralMesh.vertices.count, 144)
        XCTAssertEqual(neutralMesh.indices.count, 11 * 11 * 6)
        let bottomNeutralY = neutralMesh.vertices.last!.positionNDC.y
        let bottomOpenY = openMesh.vertices.last!.positionNDC.y
        XCTAssertLessThan(bottomOpenY, bottomNeutralY)
    }

    func testOcclusionHandlerUsesSafeFallbackWithoutDepth() {
        let handler = OcclusionHandler()
        let lowConfFace = TrackedFace(
            boundingBox: CGRect(x: 0.2, y: 0.2, width: 0.5, height: 0.5),
            landmarks: .empty,
            headPose: .neutral,
            expressions: .neutral,
            source: .visionFallback,
            confidence: 0.4,
            timestamp: 1.0
        )
        let estimate = handler.evaluate(for: lowConfFace, hasDepthBuffer: false)
        XCTAssertTrue(estimate.suspectedPartialOcclusion)
        XCTAssertLessThan(estimate.recommendedMaskOpacityMultiplier, 1.0)
    }

    func testModelManagerRejectsZipAndUnapprovedLicense() {
        let manager = ModelManager()
        let unapproved = ModelManifestRecord(
            id: "bad-model",
            name: "Unknown Model",
            developer: "Unknown",
            license: "",
            licenseApproved: false,
            version: "1.0",
            inputShape: "512x512",
            outputShape: "512x512",
            inputNormalization: "0..1",
            precision: "FP16",
            supportedHardware: "arm64",
            memoryRequirementMB: 50,
            sha256: "deadbeef",
            fileName: "unknown.mlpackage",
            testSummary: "none",
            isBuiltInProcedural: false
        )
        XCTAssertThrowsError(try manager.verifyModelFile(at: URL(fileURLWithPath: "/tmp/test.mlpackage"), against: unapproved))

        let approved = ModelManifestRecord(
            id: "zip-test",
            name: "Zip Archive",
            developer: "Test",
            license: "MIT",
            licenseApproved: true,
            version: "1.0",
            inputShape: "512x512",
            outputShape: "512x512",
            inputNormalization: "0..1",
            precision: "FP16",
            supportedHardware: "arm64",
            memoryRequirementMB: 50,
            sha256: "",
            fileName: "payload.zip",
            testSummary: "none",
            isBuiltInProcedural: false
        )
        XCTAssertThrowsError(try manager.verifyModelFile(at: URL(fileURLWithPath: "/tmp/payload.zip"), against: approved))
    }

    func testPrivacyGuaranteesAndThermalDecision() {
        XCTAssertFalse(PrivacyManager.shared.allowsNetworkDuringProcessing)
        XCTAssertFalse(PrivacyManager.shared.storesIdentityEmbeddings)

        let monitor = PerformanceMonitor()
        let critical = monitor.decision(for: .critical, userPreferredQuality: .ultra)
        XCTAssertEqual(critical.recommendedQuality, .performance)
        XCTAssertLessThanOrEqual(critical.recommendedFPS, 15)
        XCTAssertTrue(critical.shouldReduceEffects)
    }
}
