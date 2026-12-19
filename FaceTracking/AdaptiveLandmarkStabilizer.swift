import Foundation
import CoreGraphics
import simd

/// 1D One-Euro Filter for low-latency, jitter-free temporal smoothing.
/// Eliminates stationary micro-jitter while preserving fast head and expression tracking.
public final class OneEuroFilter1D: @unchecked Sendable {
    public var minCutoff: Float
    public var beta: Float
    public var dCutoff: Float

    private var prevValue: Float?
    private var prevDerivative: Float = 0
    private var prevTimestamp: TimeInterval?

    public init(minCutoff: Float = 1.2, beta: Float = 0.04, dCutoff: Float = 1.0) {
        self.minCutoff = minCutoff
        self.beta = beta
        self.dCutoff = dCutoff
    }

    public func reset() {
        prevValue = nil
        prevDerivative = 0
        prevTimestamp = nil
    }

    public func filter(value: Float, timestamp: TimeInterval) -> Float {
        guard value.isFinite, timestamp.isFinite, timestamp >= 0 else {
            return prevValue ?? value
        }

        guard let lastTime = prevTimestamp, let lastVal = prevValue else {
            prevValue = value
            prevTimestamp = timestamp
            prevDerivative = 0
            return value
        }

        let dt = Float(timestamp - lastTime)
        if dt <= 1e-5 {
            return lastVal
        }
        // If tracking was lost for > 0.5s, snap immediately to avoid ghosting
        if dt > 0.5 {
            prevValue = value
            prevTimestamp = timestamp
            prevDerivative = 0
            return value
        }

        let freq = 1.0 / dt
        let rawDerivative = (value - lastVal) * freq
        let alphaD = smoothingFactor(freq: freq, cutoff: dCutoff)
        let smoothedDerivative = alphaD * rawDerivative + (1.0 - alphaD) * prevDerivative

        let dynamicCutoff = minCutoff + beta * abs(smoothedDerivative)
        let alpha = smoothingFactor(freq: freq, cutoff: dynamicCutoff)
        let filtered = alpha * value + (1.0 - alpha) * lastVal

        prevValue = filtered
        prevDerivative = smoothedDerivative
        prevTimestamp = timestamp
        return filtered
    }

    private func smoothingFactor(freq: Float, cutoff: Float) -> Float {
        let r = 2.0 * Float.pi * cutoff / max(freq, 1e-3)
        return r / (r + 1.0)
    }
}

/// 2D One-Euro Filter wrapper for normalized landmark coordinates.
public final class OneEuroFilter2D: @unchecked Sendable {
    private let fx: OneEuroFilter1D
    private let fy: OneEuroFilter1D

    public init(minCutoff: Float = 1.4, beta: Float = 0.05, dCutoff: Float = 1.0) {
        self.fx = OneEuroFilter1D(minCutoff: minCutoff, beta: beta, dCutoff: dCutoff)
        self.fy = OneEuroFilter1D(minCutoff: minCutoff, beta: beta, dCutoff: dCutoff)
    }

    public func filter(_ point: SIMD2<Float>, timestamp: TimeInterval) -> SIMD2<Float> {
        SIMD2<Float>(
            fx.filter(value: point.x, timestamp: timestamp),
            fy.filter(value: point.y, timestamp: timestamp)
        )
    }

    public func reset() {
        fx.reset()
        fy.reset()
    }
}

/// Stabilizes bounding boxes, facial landmarks, 6-DoF head pose, and facial expressions
/// using adaptive One-Euro Filters with automatic reset on camera switch or tracking loss.
public final class AdaptiveLandmarkStabilizer: @unchecked Sendable {
    private let lock = NSLock()

    private var minCutoff: Float
    private var beta: Float
    private var lastValidTimestamp: TimeInterval = -1
    private let maxLostDuration: TimeInterval = 0.35

    private var boxFilters: [OneEuroFilter1D] = []
    private var poseFilters: [OneEuroFilter1D] = []
    private var expressionFilters: [OneEuroFilter1D] = []
    private var landmarkFilterBank: [String: [OneEuroFilter2D]] = [:]

    public init(sensitivity: Float = 0.75) {
        let clamped = min(max(sensitivity, 0.1), 1.0)
        // Higher sensitivity = higher beta & cutoff (more responsive, slightly less damping)
        self.minCutoff = 0.8 + clamped * 1.2
        self.beta = 0.02 + clamped * 0.08
        allocateCoreFilters()
    }

    public func updateSensitivity(_ sensitivity: Float) {
        lock.lock()
        defer { lock.unlock() }
        let clamped = min(max(sensitivity, 0.1), 1.0)
        self.minCutoff = 0.8 + clamped * 1.2
        self.beta = 0.02 + clamped * 0.08
        for f in boxFilters + poseFilters {
            f.minCutoff = minCutoff
            f.beta = beta
        }
    }

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        lastValidTimestamp = -1
        boxFilters.forEach { $0.reset() }
        poseFilters.forEach { $0.reset() }
        expressionFilters.forEach { $0.reset() }
        landmarkFilterBank.removeAll()
    }

    /// Stabilizes a TrackedFace in real time using only current and past timestamps.
    public func stabilize(_ face: TrackedFace) -> TrackedFace {
        lock.lock()
        defer { lock.unlock() }

        let ts = face.timestamp
        guard ts.isFinite, ts >= 0 else {
            return face
        }

        if lastValidTimestamp >= 0 && (ts - lastValidTimestamp) > maxLostDuration {
            resetUnlocked()
        }
        if lastValidTimestamp >= 0 && ts < lastValidTimestamp {
            return face
        }
        lastValidTimestamp = ts

        var result = face
        let bx = boxFilters[0].filter(value: Float(face.boundingBox.origin.x), timestamp: ts)
        let by = boxFilters[1].filter(value: Float(face.boundingBox.origin.y), timestamp: ts)
        let bw = boxFilters[2].filter(value: Float(face.boundingBox.size.width), timestamp: ts)
        let bh = boxFilters[3].filter(value: Float(face.boundingBox.size.height), timestamp: ts)
        result.boundingBox = CGRect(x: CGFloat(bx), y: CGFloat(by), width: CGFloat(max(0.01, bw)), height: CGFloat(max(0.01, bh)))

        result.headPose = HeadPose(
            yaw: poseFilters[0].filter(value: face.headPose.yaw, timestamp: ts),
            pitch: poseFilters[1].filter(value: face.headPose.pitch, timestamp: ts),
            roll: poseFilters[2].filter(value: face.headPose.roll, timestamp: ts),
            translation: SIMD3<Float>(
                poseFilters[3].filter(value: face.headPose.translation.x, timestamp: ts),
                poseFilters[4].filter(value: face.headPose.translation.y, timestamp: ts),
                poseFilters[5].filter(value: face.headPose.translation.z, timestamp: ts)
            ),
            confidence: face.headPose.confidence
        )

        // Expressions use higher responsiveness so blinks and jaw opens never lag
        result.expressions = FacialExpressionState(
            leftEyeBlink: expressionFilters[0].filter(value: face.expressions.leftEyeBlink, timestamp: ts),
            rightEyeBlink: expressionFilters[1].filter(value: face.expressions.rightEyeBlink, timestamp: ts),
            jawOpen: expressionFilters[2].filter(value: face.expressions.jawOpen, timestamp: ts),
            smileLeft: expressionFilters[3].filter(value: face.expressions.smileLeft, timestamp: ts),
            smileRight: expressionFilters[4].filter(value: face.expressions.smileRight, timestamp: ts),
            browInnerUp: expressionFilters[5].filter(value: face.expressions.browInnerUp, timestamp: ts),
            browOuterUpLeft: expressionFilters[6].filter(value: face.expressions.browOuterUpLeft, timestamp: ts),
            browOuterUpRight: expressionFilters[7].filter(value: face.expressions.browOuterUpRight, timestamp: ts),
            headTilt: expressionFilters[8].filter(value: face.expressions.headTilt, timestamp: ts),
            confidence: face.expressions.confidence
        )

        result.landmarks = stabilizeLandmarks(face.landmarks, timestamp: ts)
        return result
    }

    /// Offline bidirectional smoothing for Video Mode only (uses neighbor frames).
    public static func smoothOfflineSequence(_ frames: [TrackedFace?], windowRadius: Int = 2) -> [TrackedFace?] {
        guard !frames.isEmpty, windowRadius > 0 else { return frames }
        var output = frames
        for i in 0..<frames.count {
            guard var current = frames[i] else { continue }
            var sumYaw: Float = 0, sumPitch: Float = 0, sumRoll: Float = 0
            var sumX: CGFloat = 0, sumY: CGFloat = 0, sumW: CGFloat = 0, sumH: CGFloat = 0
            var weightTotal: Float = 0

            let start = max(0, i - windowRadius)
            let end = min(frames.count - 1, i + windowRadius)
            for j in start...end {
                guard let neighbor = frames[j] else { continue }
                let dist = abs(j - i)
                let w = 1.0 / Float(dist + 1)
                sumYaw += neighbor.headPose.yaw * w
                sumPitch += neighbor.headPose.pitch * w
                sumRoll += neighbor.headPose.roll * w
                sumX += neighbor.boundingBox.origin.x * CGFloat(w)
                sumY += neighbor.boundingBox.origin.y * CGFloat(w)
                sumW += neighbor.boundingBox.size.width * CGFloat(w)
                sumH += neighbor.boundingBox.size.height * CGFloat(w)
                weightTotal += w
            }

            if weightTotal > 0 {
                current.headPose.yaw = sumYaw / weightTotal
                current.headPose.pitch = sumPitch / weightTotal
                current.headPose.roll = sumRoll / weightTotal
                current.boundingBox = CGRect(
                    x: sumX / CGFloat(weightTotal),
                    y: sumY / CGFloat(weightTotal),
                    width: sumW / CGFloat(weightTotal),
                    height: sumH / CGFloat(weightTotal)
                )
            }
            output[i] = current
        }
        return output
    }

    private func allocateCoreFilters() {
        boxFilters = (0..<4).map { _ in OneEuroFilter1D(minCutoff: minCutoff, beta: beta) }
        poseFilters = (0..<6).map { _ in OneEuroFilter1D(minCutoff: minCutoff, beta: beta) }
        expressionFilters = (0..<9).map { _ in OneEuroFilter1D(minCutoff: 2.6, beta: 0.15) }
    }

    private func resetUnlocked() {
        boxFilters.forEach { $0.reset() }
        poseFilters.forEach { $0.reset() }
        expressionFilters.forEach { $0.reset() }
        landmarkFilterBank.removeAll()
    }

    private func stabilizeLandmarks(_ lm: NormalizedLandmarkSet, timestamp: TimeInterval) -> NormalizedLandmarkSet {
        func filterArray(_ key: String, _ points: [SIMD2<Float>]) -> [SIMD2<Float>] {
            guard !points.isEmpty else { return [] }
            if landmarkFilterBank[key]?.count != points.count {
                landmarkFilterBank[key] = points.map { _ in OneEuroFilter2D(minCutoff: minCutoff, beta: beta) }
            }
            guard let filters = landmarkFilterBank[key] else { return points }
            return zip(points, filters).map { pt, f in f.filter(pt, timestamp: timestamp) }
        }

        return NormalizedLandmarkSet(
            leftEye: filterArray("le", lm.leftEye),
            rightEye: filterArray("re", lm.rightEye),
            leftEyebrow: filterArray("lb", lm.leftEyebrow),
            rightEyebrow: filterArray("rb", lm.rightEyebrow),
            nose: filterArray("n", lm.nose),
            noseCrest: filterArray("nc", lm.noseCrest),
            outerLips: filterArray("ol", lm.outerLips),
            innerLips: filterArray("il", lm.innerLips),
            faceContour: filterArray("fc", lm.faceContour),
            leftPupil: lm.leftPupil.map { filterArray("lp", [$0]).first ?? $0 },
            rightPupil: lm.rightPupil.map { filterArray("rp", [$0]).first ?? $0 }
        )
    }
}
