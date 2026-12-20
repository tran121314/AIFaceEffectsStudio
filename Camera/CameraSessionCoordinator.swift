import Foundation
import Combine
import UIKit

private final class RealtimeFrameCallbackBox: @unchecked Sendable {
    private let lock = NSLock()
    private var handler: (@Sendable (VideoFramePacket) -> Void)?

    func set(_ newHandler: (@Sendable (VideoFramePacket) -> Void)?) {
        lock.lock()
        handler = newHandler
        lock.unlock()
    }

    func get() -> (@Sendable (VideoFramePacket) -> Void)? {
        lock.lock()
        defer { lock.unlock() }
        return handler
    }
}

/// High-level coordinator bridging CameraManager, device orientation updates,
/// and downstream tracking/rendering consumers without blocking the main thread.
@MainActor
public final class CameraSessionCoordinator: ObservableObject {
    @Published public private(set) var cameraPosition: CameraPosition = .front
    @Published public private(set) var orientation: StudioOrientation = .portrait
    @Published public private(set) var isInterrupted: Bool = false
    @Published public private(set) var isAuthorized: Bool = false
    @Published public private(set) var lastError: CameraManagerError?
    @Published public private(set) var droppedFrames: Int = 0

    public let cameraManager: CameraManager
    public var onFrameReady: ((VideoFramePacket) -> Void)?
    public var onCameraSwitched: ((CameraPosition) -> Void)?

    nonisolated private let realtimeCallbackBox = RealtimeFrameCallbackBox()
    private var orientationObserver: NSObjectProtocol?

    /// Zero-MainActor real-time frame callback invoked directly on `sampleBufferQueue` for 60 FPS lock-free pipeline handoff.
    nonisolated public func setRealtimeFrameHandler(_ handler: (@Sendable (VideoFramePacket) -> Void)?) {
        realtimeCallbackBox.set(handler)
    }

    public init(cameraManager: CameraManager = CameraManager()) {
        self.cameraManager = cameraManager
        self.cameraManager.delegate = self
        observeOrientation()
    }

    deinit {
        if let observer = orientationObserver {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    public func start(quality: RenderQualityTier = .balanced, fps: Int = 30) {
        cameraManager.requestPermission { [weak self] granted in
            Task { @MainActor in
                guard let self else { return }
                self.isAuthorized = granted
                if granted {
                    self.lastError = nil
                    self.cameraManager.configureAndStart(
                        position: self.cameraPosition,
                        quality: quality,
                        fps: fps
                    )
                } else {
                    self.lastError = .permissionDenied
                }
            }
        }
    }

    public func stop() {
        cameraManager.stopSession()
    }

    public func switchCamera() {
        cameraManager.switchCamera { [weak self] result in
            Task { @MainActor in
                guard let self else { return }
                switch result {
                case .success(let newPosition):
                    self.cameraPosition = newPosition
                    self.lastError = nil
                    self.onCameraSwitched?(newPosition)
                case .failure(let error):
                    self.lastError = error
                }
            }
        }
    }

    public func applyQuality(_ tier: RenderQualityTier, fps: Int) {
        cameraManager.updateQuality(tier, fps: fps)
    }

    public func releaseFrameSlot() {
        cameraManager.markFrameFinished()
    }

    private func observeOrientation() {
        UIDevice.current.beginGeneratingDeviceOrientationNotifications()
        orientationObserver = NotificationCenter.default.addObserver(
            forName: UIDevice.orientationDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                let mapped = Self.mapDeviceOrientation(UIDevice.current.orientation)
                if let mapped, mapped != self.orientation {
                    self.orientation = mapped
                    self.cameraManager.updateOrientation(mapped)
                }
            }
        }
    }

    private static func mapDeviceOrientation(_ deviceOrientation: UIDeviceOrientation) -> StudioOrientation? {
        switch deviceOrientation {
        case .portrait: return .portrait
        case .portraitUpsideDown: return .portraitUpsideDown
        case .landscapeLeft: return .landscapeLeft
        case .landscapeRight: return .landscapeRight
        default: return nil
        }
    }
}

extension CameraSessionCoordinator: CameraManagerDelegate {
    nonisolated public func cameraManager(_ manager: CameraManager, didOutput packet: VideoFramePacket) {
        if let directHandler = realtimeCallbackBox.get() {
            directHandler(packet)
            return
        }

        Task { @MainActor [weak self] in
            self?.onFrameReady?(packet)
        }
    }

    nonisolated public func cameraManager(_ manager: CameraManager, didDropFrame count: Int) {
        Task { @MainActor [weak self] in
            self?.droppedFrames = count
        }
    }

    nonisolated public func cameraManager(_ manager: CameraManager, didEncounter error: CameraManagerError) {
        Task { @MainActor [weak self] in
            self?.lastError = error
        }
    }

    nonisolated public func cameraManager(_ manager: CameraManager, didChangeInterruptionState isInterrupted: Bool) {
        Task { @MainActor [weak self] in
            self?.isInterrupted = isInterrupted
        }
    }
}
