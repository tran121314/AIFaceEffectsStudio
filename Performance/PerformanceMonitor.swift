import Foundation
import UIKit

public struct AdaptivePerformanceDecision: Equatable, Sendable {
    public let recommendedQuality: RenderQualityTier
    public let recommendedFPS: Int
    public let inferenceStride: Int // 1 = every frame, 2 = every 2nd frame
    public let shouldReduceEffects: Bool
}

/// Tracks live FPS, AI/render latencies, thermal throttling, and memory warnings.
public final class PerformanceMonitor: @unchecked Sendable {
    private let lock = NSLock()
    private var frameTimestamps: [CFTimeInterval] = []
    private var observers: [NSObjectProtocol] = []

    public var onThermalStateChanged: ((ProcessInfo.ThermalState, AdaptivePerformanceDecision) -> Void)?
    public var onMemoryWarning: (() -> Void)?

    public init() {
        registerSystemObservers()
    }

    deinit {
        observers.forEach { NotificationCenter.default.removeObserver($0) }
    }

    public func recordFrameRendered() -> Double {
        let now = CFAbsoluteTimeGetCurrent()
        lock.lock()
        frameTimestamps.append(now)
        let cutoff = now - 1.0
        while let first = frameTimestamps.first, first < cutoff {
            frameTimestamps.removeFirst()
        }
        let fps = Double(frameTimestamps.count)
        lock.unlock()
        return fps
    }

    public var currentThermalState: ProcessInfo.ThermalState {
        ProcessInfo.processInfo.thermalState
    }

    public func decision(for state: ProcessInfo.ThermalState, userPreferredQuality: RenderQualityTier) -> AdaptivePerformanceDecision {
        switch state {
        case .nominal:
            return AdaptivePerformanceDecision(
                recommendedQuality: userPreferredQuality,
                recommendedFPS: 30,
                inferenceStride: 1,
                shouldReduceEffects: false
            )
        case .fair:
            return AdaptivePerformanceDecision(
                recommendedQuality: userPreferredQuality == .ultra ? .balanced : userPreferredQuality,
                recommendedFPS: 30,
                inferenceStride: 1,
                shouldReduceEffects: false
            )
        case .serious:
            return AdaptivePerformanceDecision(
                recommendedQuality: .performance,
                recommendedFPS: 24,
                inferenceStride: 2,
                shouldReduceEffects: true
            )
        case .critical:
            return AdaptivePerformanceDecision(
                recommendedQuality: .performance,
                recommendedFPS: 15,
                inferenceStride: 3,
                shouldReduceEffects: true
            )
        @unknown default:
            return AdaptivePerformanceDecision(
                recommendedQuality: .balanced,
                recommendedFPS: 24,
                inferenceStride: 1,
                shouldReduceEffects: false
            )
        }
    }

    private func registerSystemObservers() {
        let nc = NotificationCenter.default
        let thermalObs = nc.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            guard let self else { return }
            let state = ProcessInfo.processInfo.thermalState
            let dec = self.decision(for: state, userPreferredQuality: .balanced)
            self.onThermalStateChanged?(state, dec)
        }

        let memObs = nc.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            self?.onMemoryWarning?()
        }

        observers = [thermalObs, memObs]
    }
}
