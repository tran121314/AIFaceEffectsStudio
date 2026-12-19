import XCTest
import simd
@testable import AIFaceEffectsStudio

final class OrientationNormalizerTests: XCTestCase {
    private let normalizer = OrientationNormalizer()

    func testAllFourOrientationsFrontAndBackEXIF() {
        XCTAssertEqual(normalizer.exifOrientation(for: .portrait, cameraPosition: .front), .leftMirrored)
        XCTAssertEqual(normalizer.exifOrientation(for: .portraitUpsideDown, cameraPosition: .front), .rightMirrored)
        XCTAssertEqual(normalizer.exifOrientation(for: .landscapeLeft, cameraPosition: .front), .downMirrored)
        XCTAssertEqual(normalizer.exifOrientation(for: .landscapeRight, cameraPosition: .front), .upMirrored)

        XCTAssertEqual(normalizer.exifOrientation(for: .portrait, cameraPosition: .back), .right)
        XCTAssertEqual(normalizer.exifOrientation(for: .portraitUpsideDown, cameraPosition: .back), .left)
        XCTAssertEqual(normalizer.exifOrientation(for: .landscapeLeft, cameraPosition: .back), .up)
        XCTAssertEqual(normalizer.exifOrientation(for: .landscapeRight, cameraPosition: .back), .down)
    }

    func testVisionBoundingBoxNormalizationMirroredAndNonMirrored() {
        let visionBox = CGRect(x: 0.2, y: 0.3, width: 0.4, height: 0.5)
        let backNormalized = normalizer.normalizeVisionBoundingBox(visionBox, mirrorHorizontally: false)
        XCTAssertEqual(backNormalized.origin.x, 0.2, accuracy: 1e-5)
        XCTAssertEqual(backNormalized.origin.y, 0.2, accuracy: 1e-5) // 1 - 0.3 - 0.5

        let frontNormalized = normalizer.normalizeVisionBoundingBox(visionBox, mirrorHorizontally: true)
        XCTAssertEqual(frontNormalized.origin.x, 0.4, accuracy: 1e-5) // 1 - 0.2 - 0.4
        XCTAssertEqual(frontNormalized.origin.y, 0.2, accuracy: 1e-5)
    }

    func testTransformPointAcrossAllFourOrientations() {
        let pt = SIMD2<Float>(0.25, 0.10)
        for orientation in StudioOrientation.allCases {
            for isFront in [true, false] {
                let transformed = normalizer.transformPoint(pt, for: orientation, isFrontCamera: isFront)
                XCTAssertGreaterThanOrEqual(transformed.x, 0.0)
                XCTAssertLessThanOrEqual(transformed.x, 1.0)
                XCTAssertGreaterThanOrEqual(transformed.y, 0.0)
                XCTAssertLessThanOrEqual(transformed.y, 1.0)
            }
        }
    }

    func testMetalNDCRoundTrip() {
        let original = SIMD2<Float>(0.35, 0.72)
        let ndc = normalizer.toMetalNDC(original)
        let back = normalizer.fromMetalNDC(ndc)
        XCTAssertEqual(back.x, original.x, accuracy: 1e-5)
        XCTAssertEqual(back.y, original.y, accuracy: 1e-5)
    }

    func testVideoFrameProcessorDropsOverloadAndInvalidTimestamps() {
        let processor = VideoFrameProcessor(maxInflightFrames: 2)
        XCTAssertFalse(processor.tryBeginFrame(timestamp: -1.0))
        XCTAssertFalse(processor.tryBeginFrame(timestamp: .nan))
        XCTAssertTrue(processor.tryBeginFrame(timestamp: 1.0))
        XCTAssertFalse(processor.tryBeginFrame(timestamp: 0.9)) // out of order
        XCTAssertTrue(processor.tryBeginFrame(timestamp: 1.033))
        XCTAssertFalse(processor.tryBeginFrame(timestamp: 1.066)) // saturated at 2
        processor.endFrame()
        XCTAssertTrue(processor.tryBeginFrame(timestamp: 1.100))
    }
}
