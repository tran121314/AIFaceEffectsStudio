import Foundation
import AVFoundation

/// Offline Studio Audio Engine using AVAudioEngine & AVAudioSession.
/// Handles UI/shutter sound effects, mute toggle, and explicit microphone permission gating.
/// Does NOT implement voice cloning or voice synthesis of real individuals.
public final class StudioAudioEngine: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private var isConfigured = false

    public var isSoundEffectsEnabled: Bool = true

    public init() {
        setupEngine()
    }

    private func setupEngine() {
        engine.attach(playerNode)
        let format = AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 1)
        engine.connect(playerNode, to: engine.mainMixerNode, format: format)
        isConfigured = true
    }

    public func requestMicrophonePermissionIfNeeded(completion: @escaping @Sendable (Bool) -> Void) {
        if #available(iOS 17.0, *) {
            switch AVAudioApplication.shared.recordPermission {
            case .granted:
                completion(true)
            case .denied:
                completion(false)
            case .undetermined:
                AVAudioApplication.requestRecordPermission { granted in
                    completion(granted)
                }
            @unknown default:
                completion(false)
            }
        } else {
            switch AVAudioSession.sharedInstance().recordPermission {
            case .granted:
                completion(true)
            case .denied:
                completion(false)
            case .undetermined:
                AVAudioSession.sharedInstance().requestRecordPermission { granted in
                    completion(granted)
                }
            @unknown default:
                completion(false)
            }
        }
    }

    /// Plays a short synthesized studio click/shutter tone locally when sound effects are enabled.
    public func playShutterClick() {
        guard isSoundEffectsEnabled, isConfigured else { return }
        guard let format = AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 2205) else { return }

        buffer.frameLength = 2205
        if let channel = buffer.floatChannelData?[0] {
            for i in 0..<Int(buffer.frameLength) {
                let t = Float(i) / 44100.0
                let env = exp(-t * 60.0)
                channel[i] = sin(2.0 * Float.pi * 1100.0 * t) * env * 0.25
            }
        }

        do {
            if !engine.isRunning {
                try AVAudioSession.sharedInstance().setCategory(.ambient, mode: .default, options: [.mixWithOthers])
                try AVAudioSession.sharedInstance().setActive(true)
                try engine.start()
            }
            playerNode.scheduleBuffer(buffer, at: nil, options: .interrupts, completionHandler: nil)
            if !playerNode.isPlaying {
                playerNode.play()
            }
        } catch {
            // Non-fatal audio playback failure
        }
    }
}
