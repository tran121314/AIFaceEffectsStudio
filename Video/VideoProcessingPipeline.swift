import Foundation
import AVFoundation
import CoreVideo
import CoreImage
import Metal
import UIKit

public enum VideoPipelineError: Error, LocalizedError {
    case unreadableAsset
    case noVideoTrack
    case writerInitializationFailed
    case cancelled
    case exportFailed(String)

    public var errorDescription: String? {
        switch self {
        case .unreadableAsset: return "Unable to open input video asset."
        case .noVideoTrack: return "Input file contains no video track."
        case .writerInitializationFailed: return "Failed to initialize AVAssetWriter."
        case .cancelled: return "Video export was cancelled."
        case .exportFailed(let reason): return "Video export failed: \(reason)"
        }
    }
}

public struct VideoExportProgress: Sendable {
    public let fractionCompleted: Double
    public let framesProcessed: Int
    public let statusMessage: String
}

/// Offline Video Processing Pipeline (MP4 / MOV).
/// Uses AVAssetReader -> Face Tracking -> Offline Temporal Smoothing -> Mask/Stylization + Watermark -> AVAssetWriter.
/// Preserves exact presentation timestamps, portrait/landscape preferredTransform, and original audio track.
public final class VideoProcessingPipeline: @unchecked Sendable {
    private let exportQueue = DispatchQueue(label: "com.aifaceeffects.video.export", qos: .userInitiated)
    private let photoPipeline: PhotoEffectsPipeline
    private let lock = NSLock()
    private var isCancelledFlag: Bool = false

    public init(photoPipeline: PhotoEffectsPipeline = PhotoEffectsPipeline()) {
        self.photoPipeline = photoPipeline
    }

    public func cancel() {
        lock.lock()
        isCancelledFlag = true
        lock.unlock()
    }

    private func checkCancelled() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return isCancelledFlag
    }

    private func resetCancelState() {
        lock.lock()
        isCancelledFlag = false
        lock.unlock()
    }

    public func processVideo(
        inputURL: URL,
        outputURL: URL,
        effectConfig: StudioEffectConfiguration,
        preserveAudio: Bool = true,
        progressHandler: @escaping @Sendable (VideoExportProgress) -> Void
    ) async throws -> URL {
        resetCancelState()

        let asset = AVURLAsset(url: inputURL)
        let videoTracks = try await asset.loadTracks(withMediaType: .video)
        guard let videoTrack = videoTracks.first else {
            throw VideoPipelineError.noVideoTrack
        }

        let naturalSize = try await videoTrack.load(.naturalSize)
        let preferredTransform = try await videoTrack.load(.preferredTransform)
        let duration = try await asset.load(.duration)
        let totalSeconds = max(CMTimeGetSeconds(duration), 0.001)
        let audioTracks = preserveAudio ? (try? await asset.loadTracks(withMediaType: .audio)) ?? [] : []

        // Determine upright output size & EXIF rotation matching iPhone portrait/landscape preferredTransform
        let transformedRect = CGRect(origin: .zero, size: naturalSize).applying(preferredTransform)
        let uprightWidth = max(16, Int(abs(transformedRect.width)) & ~1)
        let uprightHeight = max(16, Int(abs(transformedRect.height)) & ~1)
        let videoExifOrientation = Self.exifOrientation(from: preferredTransform)

        if FileManager.default.fileExists(atPath: outputURL.path) {
            try? FileManager.default.removeItem(at: outputURL)
        }

        let reader = try AVAssetReader(asset: asset)
        let videoReaderOutput = AVAssetReaderTrackOutput(
            track: videoTrack,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        )
        videoReaderOutput.alwaysCopiesSampleData = false
        guard reader.canAdd(videoReaderOutput) else { throw VideoPipelineError.unreadableAsset }
        reader.add(videoReaderOutput)

        var audioReaderOutput: AVAssetReaderTrackOutput?
        if let audioTrack = audioTracks.first {
            let aOut = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: nil)
            if reader.canAdd(aOut) {
                reader.add(aOut)
                audioReaderOutput = aOut
            }
        }

        let writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)
        let videoWriterInput = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: uprightWidth,
            AVVideoHeightKey: uprightHeight
        ])
        // Frames are oriented upright prior to Vision + Metal rendering, so writer transform is identity
        videoWriterInput.transform = .identity
        videoWriterInput.expectsMediaDataInRealTime = false

        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: videoWriterInput,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: uprightWidth,
                kCVPixelBufferHeightKey as String: uprightHeight
            ]
        )
        guard writer.canAdd(videoWriterInput) else { throw VideoPipelineError.writerInitializationFailed }
        writer.add(videoWriterInput)

        var audioWriterInput: AVAssetWriterInput?
        if audioReaderOutput != nil {
            let aIn = AVAssetWriterInput(mediaType: .audio, outputSettings: nil)
            aIn.expectsMediaDataInRealTime = false
            if writer.canAdd(aIn) {
                writer.add(aIn)
                audioWriterInput = aIn
            }
        }

        guard reader.startReading(), writer.startWriting() else {
            throw VideoPipelineError.writerInitializationFailed
        }
        writer.startSession(atSourceTime: .zero)

        let offlineStabilizer = AdaptiveLandmarkStabilizer(sensitivity: effectConfig.trackingSensitivity)
        let visionTracker = VisionFaceTracker()
        let ciContext = CIContext(options: [.cacheIntermediates: false])
        var processedCount = 0
        var audioEOF = (audioReaderOutput == nil || audioWriterInput == nil)

        // Process video frames sequentially with interleaved audio draining & bounded autoreleasepool
        while reader.status == .reading {
            if checkCancelled() {
                reader.cancelReading()
                writer.cancelWriting()
                try? FileManager.default.removeItem(at: outputURL)
                throw VideoPipelineError.cancelled
            }

            // Interleave audio draining to prevent AVAssetReader buffer stalls on long MP4/MOV files
            if !audioEOF, let aOut = audioReaderOutput, let aIn = audioWriterInput {
                while aIn.isReadyForMoreMediaData {
                    if let audioSample = aOut.copyNextSampleBuffer() {
                        aIn.append(audioSample)
                    } else {
                        aIn.markAsFinished()
                        audioEOF = true
                        break
                    }
                }
            }

            guard let sampleBuffer = videoReaderOutput.copyNextSampleBuffer() else { break }
            let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)

            while !videoWriterInput.isReadyForMoreMediaData {
                if checkCancelled() {
                    reader.cancelReading()
                    writer.cancelWriting()
                    try? FileManager.default.removeItem(at: outputURL)
                    throw VideoPipelineError.cancelled
                }
                try await Task.sleep(nanoseconds: 4_000_000)
            }

            var appendOK = true
            autoreleasepool {
                if let srcBuffer = CMSampleBufferGetImageBuffer(sampleBuffer),
                   let pool = adaptor.pixelBufferPool {
                    var dstBufferOut: CVPixelBuffer?
                    CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &dstBufferOut)
                    if let dstBuffer = dstBufferOut {
                        let rawCI = CIImage(cvPixelBuffer: srcBuffer)
                        let uprightCI = (videoExifOrientation == 1)
                            ? rawCI
                            : rawCI.oriented(forExifOrientation: videoExifOrientation)
                        let normalizedExtent = uprightCI.extent
                        let zeroOriginCI = uprightCI.transformed(
                            by: CGAffineTransform(translationX: -normalizedExtent.origin.x, y: -normalizedExtent.origin.y)
                        )
                        guard let uprightCG = ciContext.createCGImage(zeroOriginCI, from: zeroOriginCI.extent) else {
                            return
                        }
                        let rawFaces = visionTracker.detect(in: uprightCG, orientation: .up).map { f -> TrackedFace in
                            var copy = f
                            copy.timestamp = CMTimeGetSeconds(pts)
                            return copy
                        }
                        let smoothFaces: [TrackedFace]
                        if let primary = rawFaces.first {
                            var smoothed = offlineStabilizer.stabilize(primary)
                            // Preserve co-registered 76 landmarks to prevent out-of-phase eye/mouth skew
                            smoothed.landmarks = primary.landmarks
                            smoothFaces = [smoothed] + Array(rawFaces.dropFirst())
                        } else {
                            smoothFaces = []
                        }

                        if let renderedUI = photoPipeline.renderProcessedPhoto(
                               source: UIImage(cgImage: uprightCG, scale: 1.0, orientation: .up),
                               faces: smoothFaces,
                               effectConfig: effectConfig,
                               editParams: PhotoEditParameters(),
                               includeWatermark: true
                           ),
                           let renderedCG = renderedUI.cgImage {
                            let ciOut = CIImage(cgImage: renderedCG)
                            ciContext.render(ciOut, to: dstBuffer)
                            appendOK = adaptor.append(dstBuffer, withPresentationTime: pts)
                        } else {
                            ciContext.render(zeroOriginCI, to: dstBuffer)
                            appendOK = adaptor.append(dstBuffer, withPresentationTime: pts)
                        }
                    }
                }
            }

            if !appendOK {
                reader.cancelReading()
                writer.cancelWriting()
                try? FileManager.default.removeItem(at: outputURL)
                throw VideoPipelineError.exportFailed(writer.error?.localizedDescription ?? "Failed appending video frame.")
            }

            processedCount += 1
            let fraction = min(0.95, max(0.0, CMTimeGetSeconds(pts) / totalSeconds))
            progressHandler(VideoExportProgress(
                fractionCompleted: fraction,
                framesProcessed: processedCount,
                statusMessage: "Processing frame \(processedCount)..."
            ))
        }

        if reader.status == .failed {
            writer.cancelWriting()
            try? FileManager.default.removeItem(at: outputURL)
            throw VideoPipelineError.exportFailed(reader.error?.localizedDescription ?? "Reader failed mid-export.")
        }

        videoWriterInput.markAsFinished()

        // Drain any remaining audio samples preserving exact timestamps
        if !audioEOF, let aOut = audioReaderOutput, let aIn = audioWriterInput {
            while let audioSample = aOut.copyNextSampleBuffer() {
                if checkCancelled() {
                    reader.cancelReading()
                    writer.cancelWriting()
                    try? FileManager.default.removeItem(at: outputURL)
                    throw VideoPipelineError.cancelled
                }
                while !aIn.isReadyForMoreMediaData {
                    try await Task.sleep(nanoseconds: 2_000_000)
                }
                aIn.append(audioSample)
            }
            aIn.markAsFinished()
        }

        await writer.finishWriting()
        if writer.status != .completed {
            try? FileManager.default.removeItem(at: outputURL)
            throw VideoPipelineError.exportFailed(writer.error?.localizedDescription ?? "Unknown writer error")
        }

        progressHandler(VideoExportProgress(
            fractionCompleted: 1.0,
            framesProcessed: processedCount,
            statusMessage: "Export complete"
        ))
        return outputURL
    }

    private static func exifOrientation(from t: CGAffineTransform) -> Int32 {
        let angle = atan2(t.b, t.a)
        let deg = Int(round(angle * 180.0 / .pi))
        let norm = ((deg % 360) + 360) % 360
        switch norm {
        case 90:  return 6 // .right (iPhone portrait)
        case 180: return 3 // .down
        case 270: return 8 // .left
        default:  return 1 // .up
        }
    }
}

/// Real-time Metal-output MP4 recorder for the Live Studio Record button.
/// Encodes rendered BGRA `MTLTexture` frames directly via `AVAssetWriter` on a serial queue.
public final class LiveVideoRecorder: @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.aifaceeffects.video.liverecorder", qos: .userInitiated)
    private var writer: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var outputURL: URL?
    private var firstTimestamp: TimeInterval?
    private var lastPTSSeconds: Double = -1
    private var isActive = false
    private var width = 0
    private var height = 0

    public init() {}

    public func start(outputURL: URL) {
        queue.sync {
            self.outputURL = outputURL
            self.writer = nil
            self.videoInput = nil
            self.adaptor = nil
            self.firstTimestamp = nil
            self.lastPTSSeconds = -1
            self.isActive = true
        }
    }

    public func appendTexture(_ texture: MTLTexture, timestamp: TimeInterval) {
        queue.async { [weak self] in
            guard let self, self.isActive else { return }
            let w = max(16, texture.width & ~1)
            let h = max(16, texture.height & ~1)

            if self.writer == nil {
                guard let url = self.outputURL else { return }
                try? FileManager.default.removeItem(at: url)
                guard let wr = try? AVAssetWriter(outputURL: url, fileType: .mp4) else {
                    self.isActive = false
                    return
                }
                let vIn = AVAssetWriterInput(mediaType: .video, outputSettings: [
                    AVVideoCodecKey: AVVideoCodecType.h264,
                    AVVideoWidthKey: w,
                    AVVideoHeightKey: h
                ])
                vIn.expectsMediaDataInRealTime = true
                let ad = AVAssetWriterInputPixelBufferAdaptor(
                    assetWriterInput: vIn,
                    sourcePixelBufferAttributes: [
                        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                        kCVPixelBufferWidthKey as String: w,
                        kCVPixelBufferHeightKey as String: h
                    ]
                )
                guard wr.canAdd(vIn) else { self.isActive = false; return }
                wr.add(vIn)
                guard wr.startWriting() else { self.isActive = false; return }
                wr.startSession(atSourceTime: .zero)
                self.writer = wr
                self.videoInput = vIn
                self.adaptor = ad
                self.width = w
                self.height = h
                self.firstTimestamp = timestamp
            }

            guard let vIn = self.videoInput,
                  let ad = self.adaptor,
                  let pool = ad.pixelBufferPool,
                  vIn.isReadyForMoreMediaData else { return }

            let relSec = max(0, timestamp - (self.firstTimestamp ?? timestamp))
            guard relSec > self.lastPTSSeconds + 0.001 else { return }
            self.lastPTSSeconds = relSec

            var pbOut: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pbOut) == kCVReturnSuccess,
                  let pb = pbOut else { return }

            CVPixelBufferLockBaseAddress(pb, [])
            if let base = CVPixelBufferGetBaseAddress(pb) {
                let bpr = CVPixelBufferGetBytesPerRow(pb)
                texture.getBytes(
                    base,
                    bytesPerRow: bpr,
                    from: MTLRegionMake2D(0, 0, min(texture.width, self.width), min(texture.height, self.height)),
                    mipmapLevel: 0
                )
            }
            CVPixelBufferUnlockBaseAddress(pb, [])

            let pts = CMTime(seconds: relSec, preferredTimescale: 600)
            ad.append(pb, withPresentationTime: pts)
        }
    }

    public func stop() async -> URL? {
        await withCheckedContinuation { cont in
            queue.async { [weak self] in
                guard let self else { cont.resume(returning: nil); return }
                self.isActive = false
                guard let wr = self.writer, let vIn = self.videoInput, let url = self.outputURL else {
                    cont.resume(returning: nil)
                    return
                }
                vIn.markAsFinished()
                wr.finishWriting {
                    let ok = (wr.status == .completed)
                    self.writer = nil
                    self.videoInput = nil
                    self.adaptor = nil
                    cont.resume(returning: ok ? url : nil)
                }
            }
        }
    }
}
