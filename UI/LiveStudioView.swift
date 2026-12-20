import SwiftUI
import PhotosUI

public struct LiveStudioView: View {
    @ObservedObject public var appState: StudioAppState
    @State private var quickCharacterPickerItem: PhotosPickerItem?

    public init(appState: StudioAppState) {
        self.appState = appState
    }

    public var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            MetalCameraPreviewView(appState: appState)
                .ignoresSafeArea()

            if !appState.effectConfig.cleanPreview {
                VStack(spacing: 12) {
                    topTelemetryBar
                    ZStack {
                        if let banner = appState.statusBanner {
                            Text(banner)
                                .font(.caption.weight(.semibold))
                                .foregroundColor(.cyan)
                                .lineLimit(2)
                                .multilineTextAlignment(.center)
                                .padding(.horizontal, 12)
                                .padding(.vertical, 6)
                                .background(.ultraThinMaterial, in: Capsule())
                        }
                    }
                    .frame(minHeight: 30)
                    .animation(nil, value: appState.statusBanner)
                    Spacer()
                    if appState.effectConfig.showBeforeAfterSplit {
                        splitSliderControl
                    }
                    bottomControlsPanel
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
            } else {
                VStack {
                    HStack {
                        Spacer()
                        Button {
                            appState.effectConfig.cleanPreview = false
                        } label: {
                            Image(systemName: "eye.slash.fill")
                                .foregroundColor(.white)
                                .padding(10)
                                .background(.ultraThinMaterial, in: Circle())
                        }
                    }
                    Spacer()
                }
                .padding()
            }
        }
        .onAppear { appState.startLiveStudio() }
        .onDisappear { appState.stopLiveStudio() }
        .onChange(of: quickCharacterPickerItem) { newItem in
            guard let newItem else { return }
            appState.statusBanner = "Loading selected photo..."
            Task { @MainActor in
                defer { quickCharacterPickerItem = nil }
                do {
                    guard let data = try await newItem.loadTransferable(type: Data.self),
                          let uiImage = UIImage(data: data) else {
                        appState.statusBanner = "Could not decode selected image."
                        return
                    }
                    appState.importAndActivateCustomCharacter(image: uiImage, name: "Face \(appState.customCharacterMasks.count + 1)")
                } catch {
                    appState.statusBanner = "Photo picker failed: \(error.localizedDescription)"
                }
            }
        }
    }

    private var topTelemetryBar: some View {
        HStack(spacing: 8) {
            telemetryPill(
                icon: appState.telemetry.facesDetected > 0 ? "faceid" : "face.dashed",
                text: appState.telemetry.facesDetected > 0 ? "Locked (\(appState.telemetry.facesDetected))" : "Searching",
                color: appState.telemetry.facesDetected > 0 ? .green : .orange
            )
            telemetryPill(icon: "speedometer", text: String(format: "%.0f FPS", appState.telemetry.fps), color: .cyan)
            telemetryPill(icon: "cpu", text: String(format: "%.1f ms", appState.telemetry.aiProcessingMs), color: .purple)
            telemetryPill(icon: "thermometer.medium", text: thermalLabel, color: thermalColor)

            Spacer()

            Button {
                appState.effectConfig.cleanPreview.toggle()
            } label: {
                Image(systemName: "eye")
                    .foregroundColor(.white)
                    .padding(8)
                    .background(.ultraThinMaterial, in: Circle())
            }
        }
    }

    private var splitSliderControl: some View {
        HStack {
            Text("Before")
                .font(.caption2.bold())
                .foregroundColor(.white)
            Slider(value: $appState.effectConfig.splitPosition, in: 0.05...0.95)
                .tint(.cyan)
            Text("After")
                .font(.caption2.bold())
                .foregroundColor(.cyan)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }

    private var bottomControlsPanel: some View {
        VStack(spacing: 10) {
            // Avatar Presets Strip + Quick Custom Face Morph Add & Quick Switch
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 10) {
                    PhotosPicker(selection: $quickCharacterPickerItem, matching: .images) {
                        VStack(spacing: 4) {
                            Image(systemName: "plus.circle.fill")
                                .font(.title3)
                                .foregroundColor(.cyan)
                            Text("Swap Face")
                                .font(.caption2.bold())
                                .foregroundColor(.white)
                        }
                        .frame(width: 68, height: 58)
                        .background(Color.cyan.opacity(0.20), in: RoundedRectangle(cornerRadius: 12))
                        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.cyan, lineWidth: 1))
                    }

                    ForEach(appState.customCharacterMasks) { mask in
                        let isSelected = appState.effectConfig.avatarEffect == .customCharacterMask && appState.effectConfig.activeCustomMask?.id == mask.id
                        Button {
                            appState.selectCustomCharacter(mask)
                        } label: {
                            VStack(spacing: 3) {
                                if let img = appState.thumbnailImage(for: mask) {
                                    Image(uiImage: img)
                                        .resizable()
                                        .scaledToFill()
                                        .frame(width: 32, height: 32)
                                        .clipShape(Circle())
                                } else {
                                    Image(systemName: "person.crop.circle.fill")
                                        .font(.title3)
                                }
                                Text(mask.name)
                                    .font(.caption2)
                                    .lineLimit(1)
                            }
                            .foregroundColor(isSelected ? .black : .white)
                            .frame(width: 68, height: 58)
                            .background(
                                isSelected ? Color.cyan : Color.white.opacity(0.14),
                                in: RoundedRectangle(cornerRadius: 12)
                            )
                        }
                    }

                    ForEach(AvatarEffectKind.allCases.filter { $0 != .customCharacterMask }) { kind in
                        Button {
                            appState.effectConfig.avatarEffect = kind
                        } label: {
                            VStack(spacing: 4) {
                                Image(systemName: kind.systemIcon)
                                    .font(.title3)
                                Text(kind.rawValue.replacingOccurrences(of: " Mask", with: "").replacingOccurrences(of: " Face", with: ""))
                                    .font(.caption2)
                                    .lineLimit(1)
                            }
                            .foregroundColor(appState.effectConfig.avatarEffect == kind ? .black : .white)
                            .frame(width: 68, height: 58)
                            .background(
                                appState.effectConfig.avatarEffect == kind ? Color.cyan : Color.white.opacity(0.12),
                                in: RoundedRectangle(cornerRadius: 12)
                            )
                        }
                    }
                }
            }

            // Stylization Strip
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(StylizationMode.allCases) { mode in
                        Button {
                            appState.effectConfig.stylization = mode
                        } label: {
                            Text(mode.rawValue)
                                .font(.caption.weight(.semibold))
                                .foregroundColor(appState.effectConfig.stylization == mode ? .black : .white)
                                .padding(.horizontal, 12)
                                .padding(.vertical, 6)
                                .background(
                                    appState.effectConfig.stylization == mode ? Color.pink : Color.white.opacity(0.12),
                                    in: Capsule()
                                )
                        }
                    }
                }
            }

            // Capture / Switch / Before-After Bar
            HStack(spacing: 22) {
                Button {
                    appState.effectConfig.showBeforeAfterSplit.toggle()
                } label: {
                    VStack(spacing: 2) {
                        Image(systemName: "rectangle.split.2x1")
                            .font(.title3)
                        Text("Split")
                            .font(.caption2)
                    }
                    .foregroundColor(appState.effectConfig.showBeforeAfterSplit ? .cyan : .white)
                }

                Spacer()

                Button {
                    Task { await appState.captureLivePhoto() }
                } label: {
                    ZStack {
                        Circle()
                            .stroke(Color.white, lineWidth: 4)
                            .frame(width: 66, height: 66)
                        Circle()
                            .fill(Color.white)
                            .frame(width: 54, height: 54)
                    }
                }

                Button {
                    Task { await appState.toggleLiveVideoRecording() }
                } label: {
                    ZStack {
                        Circle()
                            .stroke(Color.red, lineWidth: 3)
                            .frame(width: 48, height: 48)
                        RoundedRectangle(cornerRadius: appState.isRecordingLiveVideo ? 6 : 20)
                            .fill(Color.red)
                            .frame(width: appState.isRecordingLiveVideo ? 20 : 34, height: appState.isRecordingLiveVideo ? 20 : 34)
                    }
                }

                Spacer()

                Button {
                    appState.cameraCoordinator.switchCamera()
                } label: {
                    VStack(spacing: 2) {
                        Image(systemName: "arrow.triangle.2.circlepath.camera.fill")
                            .font(.title3)
                        Text("Flip")
                            .font(.caption2)
                    }
                    .foregroundColor(.white)
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 18))
        }
    }

    private func telemetryPill(icon: String, text: String, color: Color) -> some View {
        HStack(spacing: 4) {
            Image(systemName: icon)
                .font(.caption2)
                .foregroundColor(color)
            Text(text)
                .font(.caption2.monospacedDigit().bold())
                .foregroundColor(.white)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 5)
        .background(Color.black.opacity(0.65), in: Capsule())
    }

    private var thermalLabel: String {
        switch appState.telemetry.thermalState {
        case .nominal: return "Cool"
        case .fair: return "Warm"
        case .serious: return "Hot"
        case .critical: return "Crit"
        @unknown default: return "N/A"
        }
    }

    private var thermalColor: Color {
        switch appState.telemetry.thermalState {
        case .nominal: return .green
        case .fair: return .yellow
        case .serious: return .orange
        case .critical: return .red
        @unknown default: return .gray
        }
    }
}
