import Foundation
import AVFoundation
import CoreVideo
import UIKit

public enum CameraManagerError: Error, LocalizedError, Equatable {
    case permissionDenied
    case deviceUnavailable(CameraPosition)
    case inputConfigurationFailed
    case outputConfigurationFailed
    case sessionInterrupted

    public var errorDescription: String? {
        switch self {
        case .permissionDenied:
            return "Camera access was denied. Enable camera access in iOS Settings."
        case .deviceUnavailable(let position):
            return "The \(position.rawValue) camera is unavailable on this device."
        case .inputConfigurationFailed:
            return "Failed to configure camera input."
        case .outputConfigurationFailed:
            return "Failed to configure video data output."
        case .sessionInterrupted:
            return "Camera session was interrupted by the system."
        }
    }
}

public protocol CameraManagerDelegate: AnyObject {
    func cameraManager(_ manager: CameraManager, didOutput packet: VideoFramePacket)
    func cameraManager(_ manager: CameraManager, didDropFrame count: Int)
    func cameraManager(_ manager: CameraManager, didEncounter error: CameraManagerError)
    func cameraManager(_ manager: CameraManager, didChangeInterruptionState isInterrupted: Bool)
}

/// Low-level AVFoundation camera engine running strictly off the main thread.
public final class CameraManager: NSObject, @unchecked Sendable {
    public weak var delegate: CameraManagerDelegate?

    private let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "com.aifaceeffects.camera.session", qos: .userInitiated)
    private let sampleBufferQueue = DispatchQueue(label: "com.aifaceeffects.camera.frames", qos: .userInteractive)
    private let videoOutput = AVCaptureVideoDataOutput()

    private var currentInput: AVCaptureDeviceInput?
    private(set) public var currentPosition: CameraPosition = .front
    private(set) public var currentOrientation: StudioOrientation = .portrait
    private(set) public var targetFPS: Int = 30
    private(set) public var qualityTier: RenderQualityTier = .balanced
    private(set) public var isRunning: Bool = false

    private let frameProcessor = VideoFrameProcessor(maxInflightFrames: 2)
    private var observers: [NSObjectProtocol] = []
    private var rotationCoordinatorStorage: NSObject?
    private var rotationObservation: NSKeyValueObservation?
    private var shouldRunSession: Bool = false

    public override init() {
        super.init()
        registerNotifications()
    }

    deinit {
        observers.forEach { NotificationCenter.default.removeObserver($0) }
        rotationObservation?.invalidate()
        rotationObservation = nil
        rotationCoordinatorStorage = nil
        if session.isRunning {
            session.stopRunning()
        }
    }

    public func requestPermission(completion: @escaping @Sendable (Bool) -> Void) {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            completion(true)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                completion(granted)
            }
        case .denied, .restricted:
            completion(false)
        @unknown default:
            completion(false)
        }
    }

    public func configureAndStart(
        position: CameraPosition = .front,
        quality: RenderQualityTier = .balanced,
        fps: Int = 30
    ) {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.currentPosition = position
            self.qualityTier = quality
            self.targetFPS = fps

            guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else {
                self.delegate?.cameraManager(self, didEncounter: .permissionDenied)
                return
            }

            do {
                self.shouldRunSession = true
                try self.configureSessionLocked()
                if !self.session.isRunning {
                    self.session.startRunning()
                    self.isRunning = true
                }
            } catch let err as CameraManagerError {
                self.delegate?.cameraManager(self, didEncounter: err)
            } catch {
                self.delegate?.cameraManager(self, didEncounter: .inputConfigurationFailed)
            }
        }
    }

    public func stopSession() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.shouldRunSession = false
            if self.session.isRunning {
                self.session.stopRunning()
            }
            self.isRunning = false
            self.frameProcessor.reset()
        }
    }

    public func switchCamera(completion: (@Sendable (Result<CameraPosition, CameraManagerError>) -> Void)? = nil) {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            let next: CameraPosition = self.currentPosition == .front ? .back : .front
            self.currentPosition = next
            self.frameProcessor.reset()

            do {
                try self.configureSessionLocked()
                completion?(.success(next))
            } catch let err as CameraManagerError {
                self.delegate?.cameraManager(self, didEncounter: err)
                completion?(.failure(err))
            } catch {
                completion?(.failure(.inputConfigurationFailed))
            }
        }
    }

    public func updateOrientation(_ orientation: StudioOrientation) {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.currentOrientation = orientation
            if #available(iOS 17.0, *), self.rotationCoordinatorStorage != nil {
                return
            }
            self.applyConnectionSettingsLocked()
        }
    }

    public func updateQuality(_ tier: RenderQualityTier, fps: Int) {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.qualityTier = tier
            self.targetFPS = fps
            guard self.isRunning else { return }
            try? self.configureSessionLocked()
        }
    }

    public func markFrameFinished() {
        frameProcessor.endFrame()
    }

    private func configureSessionLocked() throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        let preset: AVCaptureSession.Preset = {
            switch qualityTier {
            case .ultra: return .hd1920x1080
            case .balanced: return .hd1280x720
            case .performance: return .iFrame960x540
            }
        }()

        if session.canSetSessionPreset(preset) {
            session.sessionPreset = preset
        } else if session.canSetSessionPreset(.hd1280x720) {
            session.sessionPreset = .hd1280x720
        }

        if let existing = currentInput {
            session.removeInput(existing)
            currentInput = nil
        }

        let avPosition: AVCaptureDevice.Position = currentPosition == .front ? .front : .back
        guard let device = selectCaptureDevice(for: avPosition) else {
            throw CameraManagerError.deviceUnavailable(currentPosition)
        }

        guard let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
            throw CameraManagerError.inputConfigurationFailed
        }
        session.addInput(input)
        currentInput = input

        // Configure 60 FPS activeFormat AFTER session.addInput so AVCaptureSession preset does not reset it to 30 FPS
        try configureFrameRate(device: device, fps: targetFPS)

        if !session.outputs.contains(videoOutput) {
            // Prefer 32BGRA for direct Metal/CoreImage zero-copy CVMetalTextureCache compatibility;
            // YCbCr 420f is also supported when requested by hardware pipelines.
            videoOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]
            videoOutput.alwaysDiscardsLateVideoFrames = true
            videoOutput.setSampleBufferDelegate(self, queue: sampleBufferQueue)

            guard session.canAddOutput(videoOutput) else {
                throw CameraManagerError.outputConfigurationFailed
            }
            session.addOutput(videoOutput)
        }

        applyConnectionSettingsLocked()
    }

    private func selectCaptureDevice(for position: AVCaptureDevice.Position) -> AVCaptureDevice? {
        let deviceTypes: [AVCaptureDevice.DeviceType] = [
            .builtInTrueDepthCamera,
            .builtInWideAngleCamera
        ]
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: deviceTypes,
            mediaType: .video,
            position: position
        )
        return discovery.devices.first ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position)
    }

    private func configureFrameRate(device: AVCaptureDevice, fps: Int) throws {
        let desiredFPS = Double(max(15, min(60, fps)))
        try device.lockForConfiguration()
        defer { device.unlockForConfiguration() }

        // If 60 FPS is requested and current preset format tops out at 30 FPS, switch to a matching 60 FPS 720p/1080p format
        let currentSupports = device.activeFormat.videoSupportedFrameRateRanges.contains {
            desiredFPS >= $0.minFrameRate && desiredFPS <= $0.maxFrameRate
        }
        if !currentSupports && desiredFPS > 30 {
            let targetWidth: Int32 = (qualityTier == .ultra) ? 1920 : 1280
            if let fastFormat = device.formats.first(where: { fmt in
                let dims = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription)
                let subType = CMFormatDescriptionGetMediaSubType(fmt.formatDescription)
                let isFullOrVideoRange = (subType == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ||
                                          subType == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
                let has60 = fmt.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= desiredFPS }
                return has60 && dims.width == targetWidth && isFullOrVideoRange
            }) {
                if session.canSetSessionPreset(.inputPriority) {
                    session.sessionPreset = .inputPriority
                }
                device.activeFormat = fastFormat
            }
        }

        if let bestRange = device.activeFormat.videoSupportedFrameRateRanges.max(by: { $0.maxFrameRate < $1.maxFrameRate }) {
            let actualFPS = min(max(desiredFPS, bestRange.minFrameRate), bestRange.maxFrameRate)
            let duration = CMTime(value: 1, timescale: CMTimeScale(actualFPS))
            device.activeVideoMinFrameDuration = duration
            device.activeVideoMaxFrameDuration = duration
        }
    }

    private func applyConnectionSettingsLocked() {
        guard let connection = videoOutput.connection(with: .video) else { return }
        if #available(iOS 17.0, *), let device = currentInput?.device {
            let coordinator = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: nil)
            rotationCoordinatorStorage = coordinator
            let initialAngle = coordinator.videoRotationAngleForHorizonLevelCapture
            if connection.isVideoRotationAngleSupported(initialAngle) {
                connection.videoRotationAngle = initialAngle
            }
            rotationObservation?.invalidate()
            rotationObservation = coordinator.observe(\.videoRotationAngleForHorizonLevelCapture, options: [.new]) { [weak self] coord, _ in
                guard let self else { return }
                let angle = coord.videoRotationAngleForHorizonLevelCapture
                self.sessionQueue.async { [weak self] in
                    guard let self, let conn = self.videoOutput.connection(with: .video) else { return }
                    if conn.isVideoRotationAngleSupported(angle) {
                        conn.videoRotationAngle = angle
                    }
                }
            }
        } else {
            if connection.isVideoOrientationSupported {
                switch currentOrientation {
                case .portrait: connection.videoOrientation = .portrait
                case .portraitUpsideDown: connection.videoOrientation = .portraitUpsideDown
                case .landscapeLeft: connection.videoOrientation = .landscapeLeft
                case .landscapeRight: connection.videoOrientation = .landscapeRight
                }
            }
        }

        if connection.isVideoMirroringSupported {
            connection.isVideoMirrored = (currentPosition == .front)
        }
    }

    private func registerNotifications() {
        let nc = NotificationCenter.default
        let interrupted = nc.addObserver(
            forName: .AVCaptureSessionWasInterrupted,
            object: session,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.delegate?.cameraManager(self, didChangeInterruptionState: true)
            self.delegate?.cameraManager(self, didEncounter: .sessionInterrupted)
        }

        let ended = nc.addObserver(
            forName: .AVCaptureSessionInterruptionEnded,
            object: session,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.delegate?.cameraManager(self, didChangeInterruptionState: false)
            self.sessionQueue.async { [weak self] in
                guard let self, self.shouldRunSession, !self.session.isRunning else { return }
                self.session.startRunning()
                self.isRunning = true
            }
        }

        let runtimeError = nc.addObserver(
            forName: .AVCaptureSessionRuntimeError,
            object: session,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.sessionQueue.async { [weak self] in
                guard let self, self.shouldRunSession, !self.session.isRunning else { return }
                self.session.startRunning()
                self.isRunning = true
            }
        }

        observers = [interrupted, ended, runtimeError]
    }
}

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {
    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let seconds = CMTimeGetSeconds(pts)

        guard frameProcessor.tryBeginFrame(timestamp: seconds) else {
            delegate?.cameraManager(self, didDropFrame: frameProcessor.droppedFrames)
            return
        }

        let packet = VideoFramePacket(
            pixelBuffer: pixelBuffer,
            presentationTime: pts,
            cameraPosition: currentPosition,
            orientation: currentOrientation,
            isMirrored: currentPosition == .front
        )
        delegate?.cameraManager(self, didOutput: packet)
    }

    public func captureOutput(
        _ output: AVCaptureOutput,
        didDrop sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        delegate?.cameraManager(self, didDropFrame: frameProcessor.droppedFrames + 1)
    }
}
