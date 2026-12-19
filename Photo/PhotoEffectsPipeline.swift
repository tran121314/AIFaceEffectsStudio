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

/// Offline Photo Mode processor: Face detection, mask/custom character overlay,
/// stylization, color adjustments, crop/rotate, and mandatory "AI GENERATED EFFECT" watermark.
/// Never overwrites the original user photo.
public final class PhotoEffectsPipeline: @unchecked Sendable {
    private let visionTracker = VisionFaceTracker()
    private let stylizationEngine: AIStylizationEngine
    private let maskGenerator = ProceduralMaskTextureGenerator()
    private let customMaskImporter: CustomCharacterMaskImporter

    public static let mandatoryWatermarkText = "AI GENERATED EFFECT"

    public init(
        stylizationEngine: AIStylizationEngine = AIStylizationEngine(),
        customMaskImporter: CustomCharacterMaskImporter = CustomCharacterMaskImporter()
    ) {
        self.stylizationEngine = stylizationEngine
        self.customMaskImporter = customMaskImporter
    }

    public func detectFaces(in image: UIImage) -> [TrackedFace] {
        guard let cg = image.cgImage else { return [] }
        return visionTracker.detect(in: cg, orientation: .up)
    }

    public func renderProcessedPhoto(
        source: UIImage,
        faces: [TrackedFace],
        effectConfig: StudioEffectConfiguration,
        editParams: PhotoEditParameters,
        includeWatermark: Bool = true
    ) -> UIImage? {
        guard let baseCG = source.cgImage else { return nil }
        var ciImage = CIImage(cgImage: baseCG)

        // 1. Color adjustments
        ciImage = ciImage.applyingFilter("CIColorControls", parameters: [
            "inputBrightness": editParams.brightness,
            "inputContrast": editParams.contrast,
            "inputSaturation": editParams.saturation
        ])

        // 2. Stylization
        let primaryBox = faces.first?.boundingBox
        ciImage = stylizationEngine.stylize(
            image: ciImage,
            mode: effectConfig.stylization,
            intensity: effectConfig.effectIntensity,
            faceBoundingBox: primaryBox
        )

        guard let stylizedCG = stylizationEngine.renderToCGImage(ciImage) else {
            return nil
        }

        // 3. Composite Avatar / Custom Character Mask onto selected (or all) detected faces
        let size = CGSize(width: stylizedCG.width, height: stylizedCG.height)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        let composited = UIGraphicsImageRenderer(size: size, format: format).image { ctx in
            let cg = ctx.cgContext
            UIImage(cgImage: stylizedCG).draw(in: CGRect(origin: .zero, size: size))

            let maskCG: CGImage?
            if effectConfig.avatarEffect == .customCharacterMask, let custom = effectConfig.activeCustomMask {
                maskCG = customMaskImporter.loadMaskCGImage(for: custom)
            } else {
                maskCG = maskGenerator.textureImage(for: effectConfig.avatarEffect)
            }

            if let maskCG {
                let targetFaces: [TrackedFace]
                if let idx = editParams.selectedFaceIndex, faces.indices.contains(idx) {
                    targetFaces = [faces[idx]]
                } else {
                    targetFaces = faces
                }

                let maskUI = UIImage(cgImage: maskCG)
                let scaleFactor = effectConfig.avatarEffect == .customCharacterMask
                    ? CGFloat(effectConfig.activeCustomMask?.scale ?? 1.18)
                    : 1.12
                let opacity = effectConfig.avatarEffect == .customCharacterMask
                    ? CGFloat(effectConfig.activeCustomMask?.opacity ?? 0.96)
                    : CGFloat(effectConfig.effectIntensity)

                for face in targetFaces {
                    let box = face.boundingBox
                    let faceRect = CGRect(
                        x: box.origin.x * size.width,
                        y: box.origin.y * size.height,
                        width: box.size.width * size.width,
                        height: box.size.height * size.height
                    )
                    let scaledW = faceRect.width * scaleFactor
                    let scaledH = faceRect.height * scaleFactor
                    let drawRect = CGRect(
                        x: faceRect.midX - scaledW * 0.5,
                        y: faceRect.midY - scaledH * 0.5,
                        width: scaledW,
                        height: scaledH
                    )

                    cg.saveGState()
                    cg.translateBy(x: drawRect.midX, y: drawRect.midY)
                    cg.rotate(by: CGFloat(face.headPose.roll))
                    let centered = CGRect(x: -scaledW * 0.5, y: -scaledH * 0.5, width: scaledW, height: scaledH)
                    maskUI.draw(in: centered, blendMode: .normal, alpha: opacity)
                    cg.restoreGState()
                }
            }
        }

        // 4. Crop & Rotate
        var finalImage = applyCropAndRotation(composited, params: editParams)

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
            return UIImage(cgImage: croppedCG)
        }

        let srcSize = CGSize(width: croppedCG.width, height: croppedCG.height)
        let dstSize = (turns % 2 == 1) ? CGSize(width: srcSize.height, height: srcSize.width) : srcSize
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        return UIGraphicsImageRenderer(size: dstSize, format: format).image { ctx in
            let cgCtx = ctx.cgContext
            cgCtx.translateBy(x: dstSize.width * 0.5, y: dstSize.height * 0.5)
            cgCtx.rotate(by: CGFloat(turns) * (.pi * 0.5))
            UIImage(cgImage: croppedCG).draw(in: CGRect(x: -srcSize.width * 0.5, y: -srcSize.height * 0.5, width: srcSize.width, height: srcSize.height))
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
