import SwiftUI
import PhotosUI

public struct AvatarStudioView: View {
    @ObservedObject public var appState: StudioAppState
    @State private var selectedCharacterItem: PhotosPickerItem?
    @State private var customCharacterName: String = ""

    private let columns = [GridItem(.adaptive(minimum: 150), spacing: 12)]

    public init(appState: StudioAppState) {
        self.appState = appState
    }

    public var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    // Custom Fictional Character Auto-Face-Mapper Card
                    customCharacterImporterCard

                    if !appState.customCharacterMasks.isEmpty {
                        Text("Your Custom Character Masks")
                            .font(.headline)
                            .foregroundColor(.white)

                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 12) {
                                ForEach(appState.customCharacterMasks) { mask in
                                    Button {
                                        appState.selectCustomCharacter(mask)
                                    } label: {
                                        VStack(spacing: 6) {
                                            if let img = appState.storageManager.loadCustomMaskImage(fileName: mask.imageFileName) {
                                                Image(uiImage: img)
                                                    .resizable()
                                                    .scaledToFill()
                                                    .frame(width: 82, height: 82)
                                                    .clipShape(Circle())
                                            }
                                            Text(mask.name)
                                                .font(.caption.bold())
                                                .foregroundColor(.white)
                                                .lineLimit(1)
                                        }
                                        .padding(10)
                                        .background(
                                            appState.effectConfig.activeCustomMask?.id == mask.id
                                            ? Color.cyan.opacity(0.28)
                                            : Color.white.opacity(0.08),
                                            in: RoundedRectangle(cornerRadius: 14)
                                        )
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 14)
                                                .stroke(appState.effectConfig.activeCustomMask?.id == mask.id ? Color.cyan : Color.clear, lineWidth: 2)
                                        )
                                    }
                                }
                            }
                        }

                        if appState.effectConfig.activeCustomMask != nil {
                            customMaskTuningControls
                        }
                    }

                    Text("Built-In 3D & Fictional Avatar Presets (10)")
                        .font(.headline)
                        .foregroundColor(.white)

                    LazyVGrid(columns: columns, spacing: 12) {
                        ForEach(AvatarEffectCatalog.allPresets) { preset in
                            Button {
                                appState.effectConfig.avatarEffect = preset.kind
                            } label: {
                                VStack(alignment: .leading, spacing: 8) {
                                    HStack {
                                        Image(systemName: preset.kind.systemIcon)
                                            .font(.title2)
                                            .foregroundColor(Color(
                                                red: Double(preset.primaryColor.x),
                                                green: Double(preset.primaryColor.y),
                                                blue: Double(preset.primaryColor.z)
                                            ))
                                        Spacer()
                                        Text(preset.category)
                                            .font(.caption2.bold())
                                            .foregroundColor(.secondary)
                                    }
                                    Text(preset.title)
                                        .font(.subheadline.bold())
                                        .foregroundColor(.white)
                                    Text(preset.license)
                                        .font(.caption2)
                                        .foregroundColor(.gray)
                                        .lineLimit(1)
                                }
                                .padding(12)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(
                                    appState.effectConfig.avatarEffect == preset.kind
                                    ? Color.cyan.opacity(0.22)
                                    : Color.white.opacity(0.07),
                                    in: RoundedRectangle(cornerRadius: 14)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 14)
                                        .stroke(appState.effectConfig.avatarEffect == preset.kind ? Color.cyan : Color.white.opacity(0.08), lineWidth: 1.5)
                                )
                            }
                        }
                    }
                }
                .padding()
            }
            .background(Color(red: 0.05, green: 0.06, blue: 0.08).ignoresSafeArea())
            .navigationTitle("Avatar Studio")
            .onChange(of: selectedCharacterItem) { item in
                guard let item else { return }
                Task {
                    if let data = try? await item.loadTransferable(type: Data.self),
                       let uiImage = UIImage(data: data) {
                        let title = customCharacterName.isEmpty ? "Character \(appState.customCharacterMasks.count + 1)" : customCharacterName
                        appState.importAndActivateCustomCharacter(image: uiImage, name: title)
                        customCharacterName = ""
                    }
                }
            }
        }
    }

    private var customCharacterImporterCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Auto-Map Fictional Character Image", systemImage: "person.crop.artframe")
                .font(.headline)
                .foregroundColor(.cyan)
            Text("Import any cartoon, anime, or fictional character graphic. Vision automatically aligns, feathers, and warps it onto your face in real time.")
                .font(.caption)
                .foregroundColor(.secondary)

            HStack {
                TextField("Character name (optional)", text: $customCharacterName)
                    .textFieldStyle(.roundedBorder)

                PhotosPicker(selection: $selectedCharacterItem, matching: .images) {
                    Label("Import", systemImage: "plus.circle.fill")
                        .font(.subheadline.bold())
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(Color.cyan, in: RoundedRectangle(cornerRadius: 10))
                        .foregroundColor(.black)
                }
            }
        }
        .padding()
        .background(Color.cyan.opacity(0.10), in: RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(Color.cyan.opacity(0.45), lineWidth: 1))
    }

    private var customMaskTuningControls: some View {
        VStack(spacing: 8) {
            HStack {
                Text("Mask Scale").font(.caption)
                Slider(
                    value: Binding(
                        get: { appState.effectConfig.activeCustomMask?.scale ?? 1.18 },
                        set: { appState.effectConfig.activeCustomMask?.scale = $0 }
                    ),
                    in: 0.8...1.6
                )
            }
            HStack {
                Text("Vertical Offset").font(.caption)
                Slider(
                    value: Binding(
                        get: { appState.effectConfig.activeCustomMask?.verticalOffset ?? 0.0 },
                        set: { appState.effectConfig.activeCustomMask?.verticalOffset = $0 }
                    ),
                    in: -0.25...0.25
                )
            }
            Toggle(
                "Expression Mesh Warping (Jaw/Smile/Blink)",
                isOn: Binding(
                    get: { appState.effectConfig.activeCustomMask?.enableExpressionWarp ?? true },
                    set: { appState.effectConfig.activeCustomMask?.enableExpressionWarp = $0 }
                )
            )
            .font(.caption)
        }
        .padding()
        .background(Color.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 14))
    }
}
