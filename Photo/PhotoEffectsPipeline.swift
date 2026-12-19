import Foundation
import UIKit
import CoreImage
import CoreGraphics
import Photos

public struct PhotoEditParameters: Equatable, Sendable {
    public var brightness: Float = 0.0
    public var contrast: Float = 1.0
    public var saturation: Float = 1.0
    public var rotationQuarterTurns: Int = 0
    public var cropNormalizedRect: CGRect = CGRect(x: 0, y: 0, width: 1, height: 1)
    public var selectedFaceIndex: Int? = nil

    public init() {}
}

/// Offline Photo Mode processor: Normalizes EXIF orientation, runs Vision face detection,
/// renders 90-vertex Metal Delaunay Face Morph + Quotient-Image Relighting (with CoreImage fallback),
/// applies color adjustments, crop/rotate, and mandatory "AI GENERATED EFFECT" watermark.
public final class PhotoEffectsPipeline: @unchecked Sendable {
    private let visionTracker = VisionFaceTracker()
    private let stylizationEngine: AIStylizationEngine
    private let maskGenerator = ProceduralMaskTextureGenerator()
    private let customMaskImporter: CustomCharacterMaskImporter
    private let metalEngine: MetalRenderingEngine?
    private let neuralEngine: NeuralFaceSwapEngine?

    public static let mandatoryWatermarkText = "AI GENERATED EFFECT"

    public init(
        stylizationEngine: AIStylizationEngine = AIStylizationEngine(),
        customMaskImporter: CustomCharacterMaskImporter = CustomCharacterMaskImporter(),
        metalEngine: MetalRenderingEngine? = MetalRenderingEngine(),
        neuralEngine: NeuralFaceSwapEngine? = nil
    ) {
        self.stylizationEngine = stylizationEngine
        self.customMaskImporter = customMaskImporter
        self.metalEngine = metalEngine
        self.neuralEngine = neuralEngine ?? customMaskImporter.neuralEngine
    }

    public func detectFaces(in image: UIImage) -> [TrackedFace] {
        let upright = image.normalizedUpImage(maxDimension: 1920)
        guard let cg = upright.cgImage else { return [] }
        return visionTracker.detect(in: cg, orientation: .up)
    }

    public func renderProcessedPhoto(
        source: UIImage,
        faces: [TrackedFace],
        effectConfig: StudioEffectConfiguration,
        editParams: PhotoEditParameters,
        includeWatermark: Bool = true
    ) -> UIImage? {
        let uprightSource = source.normalizedUpImage(maxDimension: 1920)
        guard let baseCG = uprightSource.cgImage else { return nil }

        let targetFaces: [TrackedFace]
        if let idx = editParams.selectedFaceIndex, faces.indices.contains(idx) {
            targetFaces = [faces[idx]]
        } else {
            targetFaces = faces
        }

        // 1. Pre-adjust brightness/contrast/saturation via CoreImage
        var ciImage = CIImage(cgImage: baseCG)
        if editParams.brightness != 0.0 || editParams.contrast != 1.0 || editParams.saturation != 1.0 {
            ciImage = ciImage.applyingFilter("CIColorControls", parameters: [
                "inputBrightness": editParams.brightness,
                "inputContrast": editParams.contrast,
                "inputSaturation": editParams.saturation
            ])
        }

        guard let adjustedCG = stylizationEngine.renderToCGImage(ciImage) else {
            return nil
        }
        let adjustedUI = UIImage(cgImage: adjustedCG, scale: 1.0, orientation: .up)

        // 2. Primary Path: Render via Metal 90-Vertex Delaunay Face Morph + Relighting + Stylization
        let customCG: CGImage?
        if effectConfig.avatarEffect == .customCharacterMask, let custom = effectConfig.activeCustomMask {
            customCG = customMaskImporter.loadMaskCGImage(for: custom)
        } else {
            customCG = nil
        }

        var composited: UIImage?
        if let metalEngine {
            composited = metalEngine.renderOffscreen(
                sourceImage: adjustedUI,
                faces: targetFaces,
                configuration: effectConfig,
                customMaskCGImage: customCG,
                neuralEngine: neuralEngine
            )
        }

        // 3. Fallback Path (if running in headless CI without Metal device)
        if composited == nil {
            let stylizedCI = stylizationEngine.stylize(
                image: CIImage(cgImage: adjustedCG),
                mode: effectConfig.stylization,
                intensity: effectConfig.effectIntensity,
                faceBoundingBox: targetFaces.first?.boundingBox
            )
            if let fallbackCG = stylizationEngine.renderToCGImage(stylizedCI) {
                composited = UIImage(cgImage: fallbackCG, scale: 1.0, orientation: .up)
            }
        }

        guard let baseOutput = composited else { return nil }

        // 4. Crop & Rotate
        var finalImage = applyCropAndRotation(baseOutput, params: editParams)

        // 5. Mandatory Export Watermark ("AI GENERATED EFFECT")
        if includeWatermark {
            finalImage = drawWatermark(on: finalImage, text: Self.mandatoryWatermarkText)
        }
        return finalImage
    }

    public func saveToPhotoLibrary(_ image: UIImage) async throws {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            throw NSError(domain: "PhotoEffectsPipeline", code: 403, userInfo: [
                NSLocalizedDescriptionKey: "Photo Library write permission denied."
            ])
        }
        try await PHPhotoLibrary.shared().performChanges {
            PHAssetChangeRequest.creationRequestForAsset(from: image)
        }
    }

    private func applyCropAndRotation(_ image: UIImage, params: PhotoEditParameters) -> UIImage {
        guard let cg = image.cgImage else { return image }
        let w = CGFloat(cg.width)
        let h = CGFloat(cg.height)
        let cropRect = CGRect(
            x: params.cropNormalizedRect.origin.x * w,
            y: params.cropNormalizedRect.origin.y * h,
            width: max(16, params.cropNormalizedRect.size.width * w),
            height: max(16, params.cropNormalizedRect.size.height * h)
        )
        let croppedCG = cg.cropping(to: cropRect) ?? cg
        let turns = ((params.rotationQuarterTurns % 4) + 4) % 4
        if turns == 0 {
            return UIImage(cgImage: croppedCG, scale: 1.0, orientation: .up)
        }

        let srcSize = CGSize(width: croppedCG.width, height: croppedCG.height)
        let dstSize = (turns % 2 == 1) ? CGSize(width: srcSize.height, height: srcSize.width) : srcSize
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        return UIGraphicsImageRenderer(size: dstSize, format: format).image { ctx in
            let cgCtx = ctx.cgContext
            cgCtx.translateBy(x: dstSize.width * 0.5, y: dstSize.height * 0.5)
            cgCtx.rotate(by: CGFloat(turns) * (.pi * 0.5))
            UIImage(cgImage: croppedCG, scale: 1.0, orientation: .up)
                .draw(in: CGRect(x: -srcSize.width * 0.5, y: -srcSize.height * 0.5, width: srcSize.width, height: srcSize.height))
        }
    }

    private func drawWatermark(on image: UIImage, text: String) -> UIImage {
        let size = image.size
        let format = UIGraphicsImageRendererFormat()
        format.scale = image.scale
        return UIGraphicsImageRenderer(size: size, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
            let fontSize = max(16.0, min(size.width, size.height) * 0.028)
            let attrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: fontSize, weight: .bold),
                .foregroundColor: UIColor.white.withAlphaComponent(0.88)
            ]
            let attrStr = NSAttributedString(string: text, attributes: attrs)
            let textSize = attrStr.size()
            let padX: CGFloat = 14
            let padY: CGFloat = 8
            let badgeRect = CGRect(
                x: size.width - textSize.width - padX * 2 - 16,
                y: size.height - textSize.height - padY * 2 - 16,
                width: textSize.width + padX * 2,
                height: textSize.height + padY * 2
            )
            UIColor.black.withAlphaComponent(0.55).setFill()
            UIBezierPath(roundedRect: badgeRect, cornerRadius: 8).fill()
            attrStr.draw(at: CGPoint(x: badgeRect.minX + padX, y: badgeRect.minY + padY))
        }
    }
}
