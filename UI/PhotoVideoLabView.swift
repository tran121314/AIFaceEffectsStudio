import SwiftUI
import PhotosUI
import UniformTypeIdentifiers

public struct PhotoVideoLabView: View {
    @ObservedObject public var appState: StudioAppState

    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var sourceImage: UIImage?
    @State private var previewImage: UIImage?
    @State private var detectedFaces: [TrackedFace] = []
    @State private var editParams = PhotoEditParameters()

    @State private var showVideoImporter = false
    @State private var selectedVideoURL: URL?
    @State private var videoProgress: Double = 0
    @State private var videoStatus: String = "Idle"
    @State private var isExportingVideo = false
    @State private var exportedVideoURL: URL?
    @State private var isProcessingPhoto = false
    @State private var labMessage: String?

    public init(appState: StudioAppState) {
        self.appState = appState
    }

    public var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    // Import Controls
                    HStack(spacing: 12) {
                        PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                            Label("Import Photo", systemImage: "photo.badge.plus")
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 12)
                                .background(Color.cyan.opacity(0.22), in: RoundedRectangle(cornerRadius: 12))
                                .foregroundColor(.cyan)
                        }

                        Button {
                            showVideoImporter = true
                        } label: {
                            Label("Import Video", systemImage: "film.stack")
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 12)
                                .background(Color.pink.opacity(0.22), in: RoundedRectangle(cornerRadius: 12))
                                .foregroundColor(.pink)
                        }
                    }

                    // Photo Preview Canvas
                    if let display = previewImage ?? sourceImage {
                        VStack(spacing: 10) {
                            Image(uiImage: display)
                                .resizable()
                                .scaledToFit()
                                .frame(maxHeight: 320)
                                .clipShape(RoundedRectangle(cornerRadius: 14))
                                .overlay(
                                    Text("Faces detected: \(detectedFaces.count)")
                                        .font(.caption2.bold())
                                        .padding(6)
                                        .background(.ultraThinMaterial, in: Capsule())
                                        .padding(8),
                                    alignment: .topLeading
                                )

                            photoAdjustmentControls
                        }
                    } else {
                        RoundedRectangle(cornerRadius: 14)
                            .fill(Color.white.opacity(0.06))
                            .frame(height: 200)
                            .overlay(
                                VStack(spacing: 8) {
                                    Image(systemName: "wand.and.stars")
                                        .font(.largeTitle)
                                        .foregroundColor(.gray)
                                    Text("Import a Photo or MP4/MOV Video for Offline Processing")
                                        .font(.subheadline)
                                        .foregroundColor(.gray)
                                }
                            )
                    }

                    // Video Processing Card
                    if let videoURL = selectedVideoURL {
                        VStack(alignment: .leading, spacing: 10) {
                            Text("Video Lab: \(videoURL.lastPathComponent)")
                                .font(.headline)
                                .foregroundColor(.white)

                            ProgressView(value: videoProgress)
                                .tint(.pink)
                            Text(videoStatus)
                                .font(.caption)
                                .foregroundColor(.secondary)

                            HStack {
                                Button {
                                    startVideoProcessing(inputURL: videoURL)
                                } label: {
                                    Label("Process & Export MP4", systemImage: "play.fill")
                                        .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(.pink)
                                .disabled(isExportingVideo)

                                if isExportingVideo {
                                    Button("Cancel", role: .destructive) {
                                        appState.videoPipeline.cancel()
                                    }
                                    .buttonStyle(.bordered)
                                }
                            }

                            if let outURL = exportedVideoURL {
                                HStack(spacing: 12) {
                                    Button {
                                        Task {
                                            do {
                                                try await appState.saveVideoURLToPhotos(outURL)
                                                labMessage = "Saved exported MP4 to Photos."
                                            } catch {
                                                labMessage = error.localizedDescription
                                            }
                                        }
                                    } label: {
                                        Label("Save Video to Photos", systemImage: "square.and.arrow.down")
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .tint(.cyan)

                                    ShareLink(item: outURL) {
                                        Label("Share MP4", systemImage: "square.and.arrow.up")
                                    }
                                    .buttonStyle(.bordered)
                                }
                            }
                        }
                        .padding()
                        .background(Color.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 14))
                    }

                    if let msg = labMessage {
                        Text(msg)
                            .font(.footnote.bold())
                            .foregroundColor(.cyan)
                    }
                }
                .padding()
            }
            .background(Color(red: 0.05, green: 0.06, blue: 0.08).ignoresSafeArea())
            .navigationTitle("Photo & Video Lab")
            .onChange(of: selectedPhotoItem) { item in
                guard let item else { return }
                isProcessingPhoto = true
                Task {
                    if let data = try? await item.loadTransferable(type: Data.self),
                       let ui = UIImage(data: data) {
                        sourceImage = ui
                        let pipeline = appState.photoPipeline
                        let faces = await Task.detached(priority: .userInitiated) {
                            pipeline.detectFaces(in: ui)
                        }.value
                        detectedFaces = faces
                        regeneratePhotoPreview()
                    } else {
                        isProcessingPhoto = false
                    }
                }
            }
            .fileImporter(
                isPresented: $showVideoImporter,
                allowedContentTypes: [.mpeg4Movie, .quickTimeMovie, .movie]
            ) { result in
                if case .success(let url) = result {
                    selectedVideoURL = url
                    videoProgress = 0
                    videoStatus = "Ready to process offline"
                }
            }
        }
    }

    private var photoAdjustmentControls: some View {
        VStack(spacing: 10) {
            HStack {
                Picker("Avatar", selection: $appState.effectConfig.avatarEffect) {
                    ForEach(AvatarEffectKind.allCases) { kind in
                        Text(kind.rawValue).tag(kind)
                    }
                }
                .pickerStyle(.menu)
                .onChange(of: appState.effectConfig.avatarEffect) { _ in
                    regeneratePhotoPreview()
                }

                Picker("Style", selection: $appState.effectConfig.stylization) {
                    ForEach(StylizationMode.allCases) { mode in
                        Text(mode.rawValue).tag(mode)
                    }
                }
                .pickerStyle(.menu)
                .onChange(of: appState.effectConfig.stylization) { _ in
                    regeneratePhotoPreview()
                }
            }

            HStack {
                Text("Contrast").font(.caption).foregroundColor(.secondary)
                Slider(value: $editParams.contrast, in: 0.6...1.6)
                Button {
                    editParams.rotationQuarterTurns = (editParams.rotationQuarterTurns + 1) % 4
                    regeneratePhotoPreview()
                } label: {
                    Image(systemName: "rotate.right")
                }
                .buttonStyle(.bordered)
            }

            HStack(spacing: 12) {
                Button(isProcessingPhoto ? "Rendering..." : "Render Preview") {
                    regeneratePhotoPreview()
                }
                .buttonStyle(.bordered)
                .disabled(isProcessingPhoto)

                Button("Save to Photos") {
                    Task {
                        guard let finalImg = previewImage ?? sourceImage else { return }
                        do {
                            try await appState.photoPipeline.saveToPhotoLibrary(finalImg)
                            labMessage = "Saved non-destructive copy with 'AI GENERATED EFFECT' watermark."
                        } catch {
                            labMessage = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
            }
        }
        .padding()
        .background(Color.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 14))
    }

    private func regeneratePhotoPreview() {
        guard let src = sourceImage else { return }
        isProcessingPhoto = true
        let faces = detectedFaces
        let config = appState.effectConfig
        let params = editParams
        let pipeline = appState.photoPipeline
        Task.detached(priority: .userInitiated) {
            let rendered = pipeline.renderProcessedPhoto(
                source: src,
                faces: faces,
                effectConfig: config,
                editParams: params,
                includeWatermark: true
            )
            await MainActor.run {
                self.previewImage = rendered
                self.isProcessingPhoto = false
            }
        }
    }

    private func startVideoProcessing(inputURL: URL) {
        isExportingVideo = true
        let outURL = appState.storageManager.makeTemporaryExportURL(extension: "mp4")
        Task {
            let scoped = inputURL.startAccessingSecurityScopedResource()
            defer {
                if scoped { inputURL.stopAccessingSecurityScopedResource() }
                isExportingVideo = false
            }
            do {
                let resultURL = try await appState.videoPipeline.processVideo(
                    inputURL: inputURL,
                    outputURL: outURL,
                    effectConfig: appState.effectConfig,
                    preserveAudio: true
                ) { progress in
                    Task { @MainActor in
                        self.videoProgress = progress.fractionCompleted
                        self.videoStatus = progress.statusMessage
                    }
                }
                exportedVideoURL = resultURL
                labMessage = "Exported offline MP4 to \(resultURL.lastPathComponent)"
            } catch {
                labMessage = error.localizedDescription
                videoStatus = "Failed / Cancelled"
            }
        }
    }
}
