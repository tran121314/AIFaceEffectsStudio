import Foundation
import AVFoundation
import CoreVideo
import CoreMedia

public struct VideoFramePacket: @unchecked Sendable {
    public let pixelBuffer: CVPixelBuffer
    public let presentationTime: CMTime
    public let cameraPosition: CameraPosition
    public let orientation: StudioOrientation
    public let isMirrored: Bool

    public var timestampSeconds: TimeInterval {
        CMTimeGetSeconds(presentationTime)
    }

    public init(
        pixelBuffer: CVPixelBuffer,
        presentationTime: CMTime,
        cameraPosition: CameraPosition,
        orientation: StudioOrientation,
        isMirrored: Bool
    ) {
        self.pixelBuffer = pixelBuffer
        self.presentationTime = presentationTime
        self.cameraPosition = cameraPosition
        self.orientation = orientation
        self.isMirrored = isMirrored
    }
}

/// Manages frame pacing, inflight frame limiting, and dropping stale frames
/// so the camera queue never stalls or exhausts CVPixelBuffer pools.
public final class VideoFrameProcessor: @unchecked Sendable {
    private let maxInflightFrames: Int
    private let lock = NSLock()
    private var inflightCount: Int = 0
    private var droppedFrameCount: Int = 0
    private var lastProcessedTimestamp: TimeInterval = -1

    public init(maxInflightFrames: Int = 2) {
        self.maxInflightFrames = max(1, maxInflightFrames)
    }

    /// Attempts to acquire a processing slot. Returns false if the pipeline is saturated
    /// or if the incoming frame timestamp is out-of-order / invalid.
    public func tryBeginFrame(timestamp: TimeInterval) -> Bool {
        lock.lock()
        defer { lock.unlock() }

        guard timestamp.isFinite, timestamp >= 0 else {
            droppedFrameCount += 1
            return false
        }

        if lastProcessedTimestamp >= 0 && timestamp <= lastProcessedTimestamp {
            droppedFrameCount += 1
            return false
        }

        if inflightCount >= maxInflightFrames {
            droppedFrameCount += 1
            return false
        }

        inflightCount += 1
        lastProcessedTimestamp = timestamp
        return true
    }

    public func endFrame() {
        lock.lock()
        inflightCount = max(0, inflightCount - 1)
        lock.unlock()
    }

    public func reset() {
        lock.lock()
        inflightCount = 0
        lastProcessedTimestamp = -1
        lock.unlock()
    }

    public var droppedFrames: Int {
        lock.lock()
        defer { lock.unlock() }
        return droppedFrameCount
    }

    public var currentInflight: Int {
        lock.lock()
        defer { lock.unlock() }
        return inflightCount
    }
}
