import XCTest
import simd
@testable import AIFaceEffectsStudio

final class AdaptiveLandmarkStabilizerTests: XCTestCase {
    private func makeFace(
        timestamp: TimeInterval,
        yaw: Float = 0,
        pitch: Float = 0,
        roll: Float = 0,
        blink: Float = 0,
        jawOpen: Float = 0,
        boxOffset: CGFloat = 0
    ) -> TrackedFace {
        TrackedFace(
            boundingBox: CGRect(x: 0.25 + boxOffset, y: 0.25, width: 0.5, height: 0.5),
            landmarks: NormalizedLandmarkSet(
                leftEye: [SIMD2<Float>(0.35, 0.40)],
                rightEye: [SIMD2<Float>(0.65, 0.40)],
                leftEyebrow: [], rightEyebrow: [], nose: [], noseCrest: [],
                outerLips: [SIMD2<Float>(0.50, 0.65)],
                innerLips: [], faceContour: [], leftPupil: nil, rightPupil: nil
            ),
            headPose: HeadPose(yaw: yaw, pitch: pitch, roll: roll, translation: .zero, confidence: 0.95),
            expressions: FacialExpressionState(
                leftEyeBlink: blink,
                rightEyeBlink: blink,
                jawOpen: jawOpen,
                confidence: 0.95
            ),
            source: .visionFallback,
            confidence: 0.95,
            timestamp: timestamp
        )
    }

    func testStationaryJitterReduction() {
        let stabilizer = AdaptiveLandmarkStabilizer(sensitivity: 0.6)
        var rawDeviations: [Float] = []
        var smoothDeviations: [Float] = []

        for i in 0..<30 {
            let jitter: Float = (i % 2 == 0) ? 0.02 : -0.02
            let input = makeFace(timestamp: Double(i) * (1.0 / 30.0), yaw: jitter)
            let output = stabilizer.stabilize(input)
            if i >= 5 {
                rawDeviations.append(abs(jitter))
                smoothDeviations.append(abs(output.headPose.yaw))
            }
        }
        let avgRaw = rawDeviations.reduce(0, +) / Float(rawDeviations.count)
        let avgSmooth = smoothDeviations.reduce(0, +) / Float(smoothDeviations.count)
        XCTAssertLessThan(avgSmooth, avgRaw)
    }

    func testHeadTurnLeftRightAndPitchUpDown() {
        let stabilizer = AdaptiveLandmarkStabilizer(sensitivity: 0.8)
        let poses: [(Float, Float)] = [(-0.6, 0.0), (0.6, 0.0), (0.0, -0.45), (0.0, 0.45)]
        var time: TimeInterval = 0
        for (targetYaw, targetPitch) in poses {
            var last = makeFace(timestamp: time)
            for _ in 0..<12 {
                time += 1.0 / 30.0
                last = stabilizer.stabilize(makeFace(timestamp: time, yaw: targetYaw, pitch: targetPitch))
            }
            XCTAssertEqual(last.headPose.yaw, targetYaw, accuracy: 0.12)
            XCTAssertEqual(last.headPose.pitch, targetPitch, accuracy: 0.12)
        }
    }

    func testBlinkAndMouthOpenResponsiveness() {
        let stabilizer = AdaptiveLandmarkStabilizer(sensitivity: 0.75)
        _ = stabilizer.stabilize(makeFace(timestamp: 0.0, blink: 0.0, jawOpen: 0.0))
        let mid = stabilizer.stabilize(makeFace(timestamp: 0.033, blink: 0.95, jawOpen: 0.85))
        let settled = stabilizer.stabilize(makeFace(timestamp: 0.066, blink: 0.95, jawOpen: 0.85))
        XCTAssertGreaterThan(mid.expressions.leftEyeBlink, 0.35)
        XCTAssertGreaterThan(settled.expressions.leftEyeBlink, 0.65)
        XCTAssertGreaterThan(settled.expressions.jawOpen, 0.55)
    }

    func testTrackingLossAndImmediateRecoveryWithoutGhosting() {
        let stabilizer = AdaptiveLandmarkStabilizer(sensitivity: 0.75)
        _ = stabilizer.stabilize(makeFace(timestamp: 1.0, yaw: -0.5, boxOffset: -0.15))
        // Simulate 1.0 second tracking loss (> 0.35s threshold), then face reappears at opposite side
        let recovered = stabilizer.stabilize(makeFace(timestamp: 2.0, yaw: 0.5, boxOffset: 0.15))
        XCTAssertEqual(recovered.headPose.yaw, 0.5, accuracy: 1e-4)
        XCTAssertEqual(recovered.boundingBox.origin.x, 0.40, accuracy: 1e-4)
    }
}
