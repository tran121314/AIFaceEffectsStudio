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
        // Lower chin vertex should drop in NDC Y (become more negative) when jawOpen = 0.9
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
