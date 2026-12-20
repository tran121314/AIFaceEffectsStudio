import Foundation
import AVFoundation
import CoreVideo
import CoreImage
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
            AVVideoWidthKey: Int(abs(naturalSize.width)),
            AVVideoHeightKey: Int(abs(naturalSize.height))
        ])
        videoWriterInput.transform = preferredTransform
        videoWriterInput.expectsMediaDataInRealTime = false

        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: videoWriterInput,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: Int(abs(naturalSize.width)),
                kCVPixelBufferHeightKey as String: Int(abs(naturalSize.height))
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

        // Process video frames sequentially with bounded autoreleasepool to avoid OOM on long videos
        while reader.status == .reading {
            if checkCancelled() {
                reader.cancelReading()
                writer.cancelWriting()
                try? FileManager.default.removeItem(at: outputURL)
                throw VideoPipelineError.cancelled
            }

            guard let sampleBuffer = videoReaderOutput.copyNextSampleBuffer() else { break }
            let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)

            while !videoWriterInput.isReadyForMoreMediaData {
                if checkCancelled() {
                    reader.cancelReading()
                    writer.cancelWriting()
                    throw VideoPipelineError.cancelled
                }
                try await Task.sleep(nanoseconds: 4_000_000)
            }

            autoreleasepool {
                if let srcBuffer = CMSampleBufferGetImageBuffer(sampleBuffer),
                   let pool = adaptor.pixelBufferPool {
                    var dstBufferOut: CVPixelBuffer?
                    CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &dstBufferOut)
                    if let dstBuffer = dstBufferOut {
                        let rawFaces = visionTracker.track(
                            pixelBuffer: srcBuffer,
                            timestamp: CMTimeGetSeconds(pts),
                            cameraPosition: .back,
                            orientation: .portrait,
                            alreadyOrientedAndMirrored: true
                        )
                        let smoothFaces: [TrackedFace] = rawFaces.isEmpty ? [] : [offlineStabilizer.stabilize(rawFaces[0])] + Array(rawFaces.dropFirst())

                        let ciSrc = CIImage(cvPixelBuffer: srcBuffer)
                        if let cgSrc = ciContext.createCGImage(ciSrc, from: ciSrc.extent),
                           let renderedUI = photoPipeline.renderProcessedPhoto(
                               source: UIImage(cgImage: cgSrc),
                               faces: smoothFaces,
                               effectConfig: effectConfig,
                               editParams: PhotoEditParameters(),
                               includeWatermark: true
                           ),
                           let renderedCG = renderedUI.cgImage {
                            let ciOut = CIImage(cgImage: renderedCG)
                            ciContext.render(ciOut, to: dstBuffer)
                            adaptor.append(dstBuffer, withPresentationTime: pts)
                        } else {
                            adaptor.append(srcBuffer, withPresentationTime: pts)
                        }
                    }
                }
            }

            processedCount += 1
            let fraction = min(0.95, max(0.0, CMTimeGetSeconds(pts) / totalSeconds))
            progressHandler(VideoExportProgress(
                fractionCompleted: fraction,
                framesProcessed: processedCount,
                statusMessage: "Processing frame \(processedCount)..."
            ))
        }

        videoWriterInput.markAsFinished()

        // Passthrough original audio samples preserving exact timestamps
        if let aOut = audioReaderOutput, let aIn = audioWriterInput {
            while let audioSample = aOut.copyNextSampleBuffer() {
                if checkCancelled() {
                    reader.cancelReading()
                    writer.cancelWriting()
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
            throw VideoPipelineError.exportFailed(writer.error?.localizedDescription ?? "Unknown writer error")
        }

        progressHandler(VideoExportProgress(
            fractionCompleted: 1.0,
            framesProcessed: processedCount,
            statusMessage: "Export complete"
        ))
        return outputURL
    }
}
