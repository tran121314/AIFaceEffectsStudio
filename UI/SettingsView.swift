import SwiftUI
import UniformTypeIdentifiers

public struct SettingsView: View {
    @ObservedObject public var appState: StudioAppState
    @State private var confirmWipe = false
    @State private var showModelImporter = false
    @State private var computePref: NeuralComputePreference = .metalGPU
    @State private var compileStatus: String?

    public init(appState: StudioAppState) {
        self.appState = appState
    }

    public var body: some View {
        NavigationStack {
            Form {
                Section("Camera & Render Quality") {
                    Picker("Resolution / Quality", selection: $appState.qualityTier) {
                        ForEach(RenderQualityTier.allCases) { tier in
                            Text(tier.rawValue).tag(tier)
                        }
                    }
                    .onChange(of: appState.qualityTier) { _ in appState.applyQualitySettings() }

                    Stepper("Target Frame Rate: \(appState.targetFPS) FPS", value: $appState.targetFPS, in: 15...60, step: 5)
                        .onChange(of: appState.targetFPS) { _ in appState.applyQualitySettings() }

                    VStack(alignment: .leading) {
                        Text("Tracking Sensitivity: \(Int(appState.effectConfig.trackingSensitivity * 100))%")
                        Slider(value: $appState.effectConfig.trackingSensitivity, in: 0.1...1.0)
                            .onChange(of: appState.effectConfig.trackingSensitivity) { _ in appState.applyQualitySettings() }
                    }

                    VStack(alignment: .leading) {
                        Text("Effect Intensity: \(Int(appState.effectConfig.effectIntensity * 100))%")
                        Slider(value: $appState.effectConfig.effectIntensity, in: 0.0...1.0)
                    }

                    Toggle("Studio Sound Effects", isOn: $appState.soundEffectsEnabled)
                }

                Section("Core ML Hardware Acceleration") {
                    LabeledContent("Engine Status", value: appState.neuralEngineStatus)
                    if let gpenErr = appState.neuralSwapEngine.gpenLoadError {
                        Text("GPEN-256 note: \(gpenErr)")
                            .font(.caption2)
                            .foregroundColor(.orange)
                    }

                    Picker("Compute Backend", selection: $computePref) {
                        ForEach(NeuralComputePreference.allCases) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    .onChange(of: computePref) { newValue in
                        if appState.neuralSwapEngine.computePreference != newValue {
                            appState.neuralSwapEngine.computePreference = newValue
                            appState.neuralSwapEngine.reloadModels()
                        }
                    }

                    Toggle("Live GPEN-256 Face Enhancer", isOn: $appState.effectConfig.enhancerEnabledLive)
                    VStack(alignment: .leading) {
                        Text("GPEN-256 Restore Blend: \(Int(appState.effectConfig.enhancerBlend * 100))%")
                        Slider(value: $appState.effectConfig.enhancerBlend, in: 0.0...1.0)
                    }

                    Button {
                        showModelImporter = true
                    } label: {
                        Label("Compile Custom .mlpackage On-Device", systemImage: "cpu.fill")
                    }

                    if let compileStatus {
                        Text(compileStatus)
                            .font(.caption)
                            .foregroundColor(.cyan)
                    }
                }

                Section("Hardware Capabilities") {
                    LabeledContent("TrueDepth ARKit", value: appState.trackingCoordinator.capabilities.supportsTrueDepthARKit ? "Supported" : "Vision 76-Pt Constellation")
                    LabeledContent("Front Tracker", value: appState.trackingCoordinator.capabilities.activeSourceForFrontCamera.rawValue)
                    LabeledContent("Rear Tracker", value: appState.trackingCoordinator.capabilities.activeSourceForBackCamera.rawValue)
                }

                Section("Verified Offline Models") {
                    ForEach(appState.modelManager.allModels()) { model in
                        VStack(alignment: .leading, spacing: 4) {
                            Text(model.name).font(.subheadline.bold())
                            Text("\(model.developer) • v\(model.version) • \(model.license)")
                                .font(.caption)
                                .foregroundColor(.secondary)
                            Text("Precision: \(model.precision) • RAM: ~\(model.memoryRequirementMB) MB")
                                .font(.caption2)
                                .foregroundColor(.gray)
                        }
                    }
                }

                Section("Privacy & Local Storage") {
                    ForEach(appState.privacyManager.privacyAuditSummary, id: \.self) { item in
                        Label(item, systemImage: "checkmark.shield.fill")
                            .font(.caption)
                            .foregroundColor(.green)
                    }

                    LabeledContent("Local Storage Used", value: ByteCountFormatter.string(fromByteCount: appState.storageUsageBytes, countStyle: .file))

                    Button("Delete All Local Data & Cache", role: .destructive) {
                        confirmWipe = true
                    }
                }
            }
            .navigationTitle("Settings")
            .onAppear {
                computePref = appState.neuralSwapEngine.computePreference
            }
            .fileImporter(
                isPresented: $showModelImporter,
                allowedContentTypes: [.item]
            ) { result in
                if case .success(let url) = result {
                    compileStatus = "Compiling model on iPhone Neural Engine..."
                    Task {
                        let scoped = url.startAccessingSecurityScopedResource()
                        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                        do {
                            _ = try await appState.modelManager.compileAndPersistOnDeviceModel(
                                at: url,
                                targetName: "HyperSwap256"
                            )
                            appState.neuralSwapEngine.reloadModels()
                            compileStatus = "On-device CoreML compilation succeeded & activated!"
                        } catch {
                            compileStatus = "Compile failed: \(error.localizedDescription)"
                        }
                    }
                }
            }
            .alert("Erase All Local Data?", isPresented: $confirmWipe) {
                Button("Erase Everything", role: .destructive) {
                    appState.wipeAllLocalData()
                }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text("This permanently deletes all imported custom character masks, temporary exports, and model caches.")
            }
        }
    }
}
