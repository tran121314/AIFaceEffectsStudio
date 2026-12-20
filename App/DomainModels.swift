import Foundation
import CoreGraphics
import CoreMedia
import simd

public enum CameraPosition: String, Codable, CaseIterable, Sendable {
    case front
    case back
}

public enum StudioOrientation: Int, Codable, CaseIterable, Sendable {
    case portrait = 0
    case portraitUpsideDown = 1
    case landscapeLeft = 2
    case landscapeRight = 3

    public var isLandscape: Bool {
        self == .landscapeLeft || self == .landscapeRight
    }
}

public enum FaceTrackingSource: String, Codable, Sendable {
    case arkitTrueDepth = "ARKit TrueDepth"
    case visionFallback = "Vision Framework"
    case unavailable = "Unavailable"
}

public struct HeadPose: Equatable, Sendable {
    public var yaw: Float
    public var pitch: Float
    public var roll: Float
    public var translation: SIMD3<Float>
    public var confidence: Float

    public static let neutral = HeadPose(
        yaw: 0,
        pitch: 0,
        roll: 0,
        translation: SIMD3<Float>(0, 0, -0.5),
        confidence: 0
    )

    public init(yaw: Float, pitch: Float, roll: Float, translation: SIMD3<Float>, confidence: Float) {
        self.yaw = yaw
        self.pitch = pitch
        self.roll = roll
        self.translation = translation
        self.confidence = confidence
    }

    public var rotationMatrix: simd_float4x4 {
        let cy = cos(yaw), sy = sin(yaw)
        let cp = cos(pitch), sp = sin(pitch)
        let cr = cos(roll), sr = sin(roll)

        let rotY = simd_float4x4(
            SIMD4<Float>(cy, 0, sy, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(-sy, 0, cy, 0),
            SIMD4<Float>(0, 0, 0, 1)
        )
        let rotX = simd_float4x4(
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, cp, -sp, 0),
            SIMD4<Float>(0, sp, cp, 0),
            SIMD4<Float>(0, 0, 0, 1)
        )
        let rotZ = simd_float4x4(
            SIMD4<Float>(cr, -sr, 0, 0),
            SIMD4<Float>(sr, cr, 0, 0),
            SIMD4<Float>(0, 0, 1, 0),
            SIMD4<Float>(0, 0, 0, 1)
        )
        return rotY * rotX * rotZ
    }
}

public struct FacialExpressionState: Equatable, Sendable {
    public var leftEyeBlink: Float
    public var rightEyeBlink: Float
    public var jawOpen: Float
    public var smileLeft: Float
    public var smileRight: Float
    public var browInnerUp: Float
    public var browOuterUpLeft: Float
    public var browOuterUpRight: Float
    public var headTilt: Float
    public var confidence: Float

    public var averageSmile: Float {
        (smileLeft + smileRight) * 0.5
    }

    public static let neutral = FacialExpressionState(
        leftEyeBlink: 0,
        rightEyeBlink: 0,
        jawOpen: 0,
        smileLeft: 0,
        smileRight: 0,
        browInnerUp: 0,
        browOuterUpLeft: 0,
        browOuterUpRight: 0,
        headTilt: 0,
        confidence: 0
    )

    public init(
        leftEyeBlink: Float = 0,
        rightEyeBlink: Float = 0,
        jawOpen: Float = 0,
        smileLeft: Float = 0,
        smileRight: Float = 0,
        browInnerUp: Float = 0,
        browOuterUpLeft: Float = 0,
        browOuterUpRight: Float = 0,
        headTilt: Float = 0,
        confidence: Float = 0
    ) {
        self.leftEyeBlink = leftEyeBlink
        self.rightEyeBlink = rightEyeBlink
        self.jawOpen = jawOpen
        self.smileLeft = smileLeft
        self.smileRight = smileRight
        self.browInnerUp = browInnerUp
        self.browOuterUpLeft = browOuterUpLeft
        self.browOuterUpRight = browOuterUpRight
        self.headTilt = headTilt
        self.confidence = confidence
    }
}

public struct NormalizedLandmarkSet: Equatable, Sendable {
    public var leftEye: [SIMD2<Float>]
    public var rightEye: [SIMD2<Float>]
    public var leftEyebrow: [SIMD2<Float>]
    public var rightEyebrow: [SIMD2<Float>]
    public var nose: [SIMD2<Float>]
    public var noseCrest: [SIMD2<Float>]
    public var outerLips: [SIMD2<Float>]
    public var innerLips: [SIMD2<Float>]
    public var faceContour: [SIMD2<Float>]
    public var leftPupil: SIMD2<Float>?
    public var rightPupil: SIMD2<Float>?

    public static let empty = NormalizedLandmarkSet(
        leftEye: [], rightEye: [], leftEyebrow: [], rightEyebrow: [],
        nose: [], noseCrest: [], outerLips: [], innerLips: [], faceContour: [],
        leftPupil: nil, rightPupil: nil
    )

    public init(
        leftEye: [SIMD2<Float>],
        rightEye: [SIMD2<Float>],
        leftEyebrow: [SIMD2<Float>],
        rightEyebrow: [SIMD2<Float>],
        nose: [SIMD2<Float>],
        noseCrest: [SIMD2<Float>],
        outerLips: [SIMD2<Float>],
        innerLips: [SIMD2<Float>],
        faceContour: [SIMD2<Float>],
        leftPupil: SIMD2<Float>?,
        rightPupil: SIMD2<Float>?
    ) {
        self.leftEye = leftEye
        self.rightEye = rightEye
        self.leftEyebrow = leftEyebrow
        self.rightEyebrow = rightEyebrow
        self.nose = nose
        self.noseCrest = noseCrest
        self.outerLips = outerLips
        self.innerLips = innerLips
        self.faceContour = faceContour
        self.leftPupil = leftPupil
        self.rightPupil = rightPupil
    }

    public var hasFullLandmarks: Bool {
        leftEye.count >= 4 && rightEye.count >= 4 && outerLips.count >= 4 && nose.count >= 2
    }

    public var allPoints: [SIMD2<Float>] {
        var points: [SIMD2<Float>] = []
        points.reserveCapacity(80)
        points.append(contentsOf: faceContour)
        points.append(contentsOf: leftEyebrow)
        points.append(contentsOf: rightEyebrow)
        points.append(contentsOf: leftEye)
        points.append(contentsOf: rightEye)
        points.append(contentsOf: nose)
        points.append(contentsOf: noseCrest)
        points.append(contentsOf: outerLips)
        points.append(contentsOf: innerLips)
        return points
    }
}

public struct TrackedFace: Equatable, Sendable, Identifiable {
    public let id: UUID
    public var trackingID: Int
    public var boundingBox: CGRect // Normalized Top-Left [0...1]
    public var landmarks: NormalizedLandmarkSet
    public var headPose: HeadPose
    public var expressions: FacialExpressionState
    public var meshVertices: [SIMD3<Float>]
    public var meshUVs: [SIMD2<Float>]
    public var meshIndices: [UInt16]
    public var source: FaceTrackingSource
    public var confidence: Float
    public var timestamp: TimeInterval

    public init(
        id: UUID = UUID(),
        trackingID: Int = 0,
        boundingBox: CGRect,
        landmarks: NormalizedLandmarkSet,
        headPose: HeadPose,
        expressions: FacialExpressionState,
        meshVertices: [SIMD3<Float>] = [],
        meshUVs: [SIMD2<Float>] = [],
        meshIndices: [UInt16] = [],
        source: FaceTrackingSource,
        confidence: Float,
        timestamp: TimeInterval
    ) {
        self.id = id
        self.trackingID = trackingID
        self.boundingBox = boundingBox
        self.landmarks = landmarks
        self.headPose = headPose
        self.expressions = expressions
        self.meshVertices = meshVertices
        self.meshUVs = meshUVs
        self.meshIndices = meshIndices
        self.source = source
        self.confidence = confidence
        self.timestamp = timestamp
    }
}

public enum AvatarEffectKind: String, Codable, CaseIterable, Identifiable, Sendable {
    case none = "None"
    case cyberpunkMask = "Cyberpunk Mask"
    case roboticFacePlate = "Robotic Face Plate"
    case cartoonFace = "Cartoon Face"
    case animeAvatar = "Anime Avatar"
    case fantasyHelmet = "Fantasy Helmet"
    case animalARMask = "Animal AR Mask"
    case spaceHelmet = "Space Helmet"
    case digitalFaceGrid = "Digital Face Grid"
    case neonFace = "Neon Face"
    case pixelArtFace = "Pixel Art Face"
    case customCharacterMask = "Custom Face Morph"

    public var id: String { rawValue }

    public var systemIcon: String {
        switch self {
        case .none: return "nosign"
        case .cyberpunkMask: return "cpu.fill"
        case .roboticFacePlate: return "gearshape.2.fill"
        case .cartoonFace: return "face.smiling.inverse"
        case .animeAvatar: return "sparkles"
        case .fantasyHelmet: return "shield.lefthalf.filled"
        case .animalARMask: return "pawprint.fill"
        case .spaceHelmet: return "globe.americas.fill"
        case .digitalFaceGrid: return "grid"
        case .neonFace: return "bolt.fill"
        case .pixelArtFace: return "square.grid.3x3.fill"
        case .customCharacterMask: return "person.crop.artframe"
        }
    }
}

public enum StylizationMode: String, Codable, CaseIterable, Identifiable, Sendable {
    case none = "Original"
    case cartoon = "Cartoon"
    case illustration = "Illustration"
    case animeNPR = "Anime NPR"
    case neonOutline = "Neon Outline"
    case pixelArt = "Pixel Art"
    case cyberColorGrade = "Cyber Grade"
    case backgroundBlur = "BG Blur"

    public var id: String { rawValue }
}

public enum RenderQualityTier: String, Codable, CaseIterable, Identifiable, Sendable {
    case ultra = "Ultra (1080p)"
    case balanced = "Balanced (720p)"
    case performance = "Performance (540p)"

    public var id: String { rawValue }

    public var targetShortEdge: Int {
        switch self {
        case .ultra: return 1080
        case .balanced: return 720
        case .performance: return 540
        }
    }
}

public struct CustomCharacterMask: Identifiable, Codable, Equatable, Sendable {
    public static let currentLatentVersion: Int = 2

    public let id: UUID
    public var name: String
    public var imageFileName: String
    public var anchorCenter: SIMD2<Float>
    public var scale: Float
    public var verticalOffset: Float
    public var opacity: Float
    public var featherRadius: Float
    public var colorMatchStrength: Float
    public var enableExpressionWarp: Bool
    public var hasCanonicalLandmarks: Bool
    public var sourceCanonicalUVs: [SIMD2<Float>]
    public var sourceMouthOpenRatio: Float
    public var sourceLatent512: [Float]
    public var latentVersion: Int
    public var sourceAngleCount: Int
    public var createdAt: Date

    public var hasNeuralEmbedding: Bool {
        sourceLatent512.count == 512 && latentVersion == Self.currentLatentVersion
    }

    public init(
        id: UUID = UUID(),
        name: String,
        imageFileName: String,
        anchorCenter: SIMD2<Float> = SIMD2<Float>(0.5, 0.5),
        scale: Float = 1.0,
        verticalOffset: Float = 0.0,
        opacity: Float = 1.0,
        featherRadius: Float = 0.16,
        colorMatchStrength: Float = 0.55,
        enableExpressionWarp: Bool = true,
        hasCanonicalLandmarks: Bool = false,
        sourceCanonicalUVs: [SIMD2<Float>] = [],
        sourceMouthOpenRatio: Float = 0.0,
        sourceLatent512: [Float] = [],
        latentVersion: Int = CustomCharacterMask.currentLatentVersion,
        sourceAngleCount: Int = 1,
        createdAt: Date = Date()
    ) {
        self.id = id
        self.name = name
        self.imageFileName = imageFileName
        self.anchorCenter = anchorCenter
        self.scale = scale
        self.verticalOffset = verticalOffset
        self.opacity = opacity
        self.featherRadius = featherRadius
        self.colorMatchStrength = colorMatchStrength
        self.enableExpressionWarp = enableExpressionWarp
        self.hasCanonicalLandmarks = hasCanonicalLandmarks
        self.sourceCanonicalUVs = sourceCanonicalUVs
        self.sourceMouthOpenRatio = sourceMouthOpenRatio
        self.sourceLatent512 = sourceLatent512
        self.latentVersion = latentVersion
        self.sourceAngleCount = max(1, sourceAngleCount)
        self.createdAt = createdAt
    }

    enum CodingKeys: String, CodingKey {
        case id, name, imageFileName, anchorCenter, scale, verticalOffset
        case opacity, featherRadius, colorMatchStrength, enableExpressionWarp
        case hasCanonicalLandmarks, sourceCanonicalUVs, sourceMouthOpenRatio
        case sourceLatent512, latentVersion, sourceAngleCount, createdAt
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        name = try c.decode(String.self, forKey: .name)
        imageFileName = try c.decode(String.self, forKey: .imageFileName)
        anchorCenter = (try? c.decode(SIMD2<Float>.self, forKey: .anchorCenter)) ?? SIMD2<Float>(0.5, 0.5)
        scale = (try? c.decode(Float.self, forKey: .scale)) ?? 1.0
        verticalOffset = (try? c.decode(Float.self, forKey: .verticalOffset)) ?? 0.0
        opacity = (try? c.decode(Float.self, forKey: .opacity)) ?? 1.0
        featherRadius = (try? c.decode(Float.self, forKey: .featherRadius)) ?? 0.16
        colorMatchStrength = (try? c.decode(Float.self, forKey: .colorMatchStrength)) ?? 0.55
        enableExpressionWarp = (try? c.decode(Bool.self, forKey: .enableExpressionWarp)) ?? true
        hasCanonicalLandmarks = (try? c.decode(Bool.self, forKey: .hasCanonicalLandmarks)) ?? false
        sourceCanonicalUVs = (try? c.decode([SIMD2<Float>].self, forKey: .sourceCanonicalUVs)) ?? []
        sourceMouthOpenRatio = (try? c.decode(Float.self, forKey: .sourceMouthOpenRatio)) ?? 0.0
        sourceLatent512 = (try? c.decode([Float].self, forKey: .sourceLatent512)) ?? []
        latentVersion = (try? c.decode(Int.self, forKey: .latentVersion)) ?? 1
        sourceAngleCount = max(1, (try? c.decode(Int.self, forKey: .sourceAngleCount)) ?? 1)
        createdAt = (try? c.decode(Date.self, forKey: .createdAt)) ?? Date()
    }
}

public struct StudioEffectConfiguration: Equatable, Sendable {
    public var avatarEffect: AvatarEffectKind
    public var stylization: StylizationMode
    public var effectIntensity: Float
    public var glowIntensity: Float
    public var outlineStrength: Float
    public var backgroundBlurRadius: Float
    public var showBeforeAfterSplit: Bool
    public var splitPosition: Float
    public var cleanPreview: Bool
    public var trackingSensitivity: Float
    public var activeCustomMask: CustomCharacterMask?
    public var enhancerEnabledLive: Bool
    public var enhancerBlend: Float

    public static let `default` = StudioEffectConfiguration(
        avatarEffect: .cyberpunkMask,
        stylization: .none,
        effectIntensity: 0.85,
        glowIntensity: 0.55,
        outlineStrength: 0.4,
        backgroundBlurRadius: 0.0,
        showBeforeAfterSplit: false,
        splitPosition: 0.5,
        cleanPreview: false,
        trackingSensitivity: 0.75,
        activeCustomMask: nil,
        enhancerEnabledLive: true,
        enhancerBlend: 0.72
    )
}

public struct PerformanceTelemetry: Equatable, Sendable {
    public var fps: Double
    public var aiProcessingMs: Double
    public var renderTimeMs: Double
    public var thermalState: ProcessInfo.ThermalState
    public var droppedFrames: Int
    public var activeResolution: CGSize
    public var trackingSource: FaceTrackingSource
    public var facesDetected: Int

    public static let initial = PerformanceTelemetry(
        fps: 0,
        aiProcessingMs: 0,
        renderTimeMs: 0,
        thermalState: .nominal,
        droppedFrames: 0,
        activeResolution: CGSize(width: 720, height: 1280),
        trackingSource: .visionFallback,
        facesDetected: 0
    )
}
