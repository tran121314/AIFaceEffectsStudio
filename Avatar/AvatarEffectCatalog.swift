import Foundation
import simd

public struct AvatarEffectDescriptor: Identifiable, Sendable {
    public let id: String
    public let kind: AvatarEffectKind
    public let title: String
    public let category: String
    public let primaryColor: SIMD4<Float>
    public let accentColor: SIMD4<Float>
    public let glowStrength: Float
    public let wireframeOverlay: Bool
    public let supportsExpressionDeformation: Bool
    public let license: String

    public init(
        kind: AvatarEffectKind,
        title: String,
        category: String,
        primaryColor: SIMD4<Float>,
        accentColor: SIMD4<Float>,
        glowStrength: Float,
        wireframeOverlay: Bool,
        supportsExpressionDeformation: Bool = true,
        license: String = "Original Procedural Asset (MIT / Studio Built-in)"
    ) {
        self.id = kind.rawValue
        self.kind = kind
        self.title = title
        self.category = category
        self.primaryColor = primaryColor
        self.accentColor = accentColor
        self.glowStrength = glowStrength
        self.wireframeOverlay = wireframeOverlay
        self.supportsExpressionDeformation = supportsExpressionDeformation
        self.license = license
    }
}

public enum AvatarEffectCatalog {
    public static let allPresets: [AvatarEffectDescriptor] = [
        AvatarEffectDescriptor(
            kind: .cyberpunkMask,
            title: "Cyberpunk Mask",
            category: "Sci-Fi",
            primaryColor: SIMD4<Float>(0.05, 0.92, 0.98, 0.92),
            accentColor: SIMD4<Float>(0.98, 0.12, 0.62, 1.0),
            glowStrength: 0.85,
            wireframeOverlay: true
        ),
        AvatarEffectDescriptor(
            kind: .roboticFacePlate,
            title: "Robotic Face Plate",
            category: "Sci-Fi",
            primaryColor: SIMD4<Float>(0.72, 0.78, 0.86, 0.94),
            accentColor: SIMD4<Float>(0.15, 0.68, 1.0, 1.0),
            glowStrength: 0.45,
            wireframeOverlay: true
        ),
        AvatarEffectDescriptor(
            kind: .cartoonFace,
            title: "Cartoon Face",
            category: "Cartoon",
            primaryColor: SIMD4<Float>(1.0, 0.82, 0.25, 0.92),
            accentColor: SIMD4<Float>(0.12, 0.12, 0.16, 1.0),
            glowStrength: 0.15,
            wireframeOverlay: false
        ),
        AvatarEffectDescriptor(
            kind: .animeAvatar,
            title: "Anime Avatar",
            category: "Anime",
            primaryColor: SIMD4<Float>(0.98, 0.56, 0.84, 0.90),
            accentColor: SIMD4<Float>(0.42, 0.78, 1.0, 1.0),
            glowStrength: 0.35,
            wireframeOverlay: false
        ),
        AvatarEffectDescriptor(
            kind: .fantasyHelmet,
            title: "Fantasy Helmet",
            category: "Fantasy",
            primaryColor: SIMD4<Float>(0.86, 0.68, 0.22, 0.94),
            accentColor: SIMD4<Float>(0.55, 0.14, 0.88, 1.0),
            glowStrength: 0.50,
            wireframeOverlay: false
        ),
        AvatarEffectDescriptor(
            kind: .animalARMask,
            title: "Animal AR Mask",
            category: "AR Mask",
            primaryColor: SIMD4<Float>(0.96, 0.52, 0.16, 0.92),
            accentColor: SIMD4<Float>(0.98, 0.95, 0.88, 1.0),
            glowStrength: 0.20,
            wireframeOverlay: false
        ),
        AvatarEffectDescriptor(
            kind: .spaceHelmet,
            title: "Space Helmet",
            category: "Sci-Fi",
            primaryColor: SIMD4<Float>(0.92, 0.95, 1.0, 0.85),
            accentColor: SIMD4<Float>(1.0, 0.48, 0.08, 1.0),
            glowStrength: 0.40,
            wireframeOverlay: false
        ),
        AvatarEffectDescriptor(
            kind: .digitalFaceGrid,
            title: "Digital Face Grid",
            category: "Hologram",
            primaryColor: SIMD4<Float>(0.08, 1.0, 0.58, 0.88),
            accentColor: SIMD4<Float>(0.04, 0.45, 0.32, 1.0),
            glowStrength: 0.80,
            wireframeOverlay: true
        ),
        AvatarEffectDescriptor(
            kind: .neonFace,
            title: "Neon Face",
            category: "Neon",
            primaryColor: SIMD4<Float>(1.0, 0.10, 0.85, 0.92),
            accentColor: SIMD4<Float>(0.08, 0.95, 1.0, 1.0),
            glowStrength: 1.0,
            wireframeOverlay: true
        ),
        AvatarEffectDescriptor(
            kind: .pixelArtFace,
            title: "Pixel Art Face",
            category: "Retro",
            primaryColor: SIMD4<Float>(0.24, 0.88, 0.42, 0.94),
            accentColor: SIMD4<Float>(0.98, 0.84, 0.18, 1.0),
            glowStrength: 0.25,
            wireframeOverlay: false
        )
    ]

    public static func descriptor(for kind: AvatarEffectKind) -> AvatarEffectDescriptor? {
        allPresets.first { $0.kind == kind }
    }
}
