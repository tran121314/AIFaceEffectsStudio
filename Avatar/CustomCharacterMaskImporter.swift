import Foundation
import UIKit
import CoreGraphics
import simd

/// Imports user-selected character/face images, normalizes EXIF orientation upright,
/// extracts the 512-D ArcFace + `emap` neural identity latent vector via `NeuralFaceSwapEngine`
/// (with 90-point geometric fallback for non-neural environments), and saves a clean 1024x1024 crop.
public final class CustomCharacterMaskImporter: @unchecked Sendable {
    private let visionTracker = VisionFaceTracker()
    private let morpher = CanonicalFaceMorpher()
    private let storage: LocalStorageManager
    public let neuralEngine: NeuralFaceSwapEngine

    public init(
        storage: LocalStorageManager = .shared,
        neuralEngine: NeuralFaceSwapEngine = NeuralFaceSwapEngine()
    ) {
        self.storage = storage
        self.neuralEngine = neuralEngine
    }

    /// Fast phase 1 (<40ms): Crops upright face & saves PNG immediately so thumbnail appears in UI at once.
    public func prepareFaceThumbnailOnly(
        from image: UIImage,
        name: String
    ) throws -> (mask: CustomCharacterMask, previewImage: UIImage, detectedFace: TrackedFace?) {
        let uprightImage = image.normalizedUpImage(maxDimension: 1800)
        guard let uprightCG = uprightImage.cgImage else {
            throw NSError(domain: "CustomCharacterMaskImporter", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "Invalid image data."
            ])
        }

        let initialFaces = visionTracker.detect(in: uprightCG, orientation: .up)
        let primaryFace = initialFaces.max { a, b in
            (a.boundingBox.width * a.boundingBox.height) < (b.boundingBox.width * b.boundingBox.height)
        }

        let cropNormalized: CGRect
        if let face = primaryFace {
            let padX = face.boundingBox.width * 0.42
            let padTop = face.boundingBox.height * 0.52
            let padBottom = face.boundingBox.height * 0.35
            let rawRect = CGRect(
                x: face.boundingBox.minX - padX,
                y: face.boundingBox.minY - padTop,
                width: face.boundingBox.width + padX * 2.0,
                height: face.boundingBox.height + padTop + padBottom
            )
            cropNormalized = rawRect.intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        } else {
            cropNormalized = CGRect(x: 0.05, y: 0.05, width: 0.90, height: 0.90)
        }

        let preparedImage = renderUprightFaceCrop(
            cgImage: uprightCG,
            normalizedCrop: cropNormalized,
            outputSize: 1024,
            keepAlphaForSticker: primaryFace == nil
        )

        var canonicalUVs: [SIMD2<Float>] = []
        var hasLandmarks = false
        var mouthOpenRatio: Float = 0.0
        var bestCropFace: TrackedFace?

        if let croppedCG = preparedImage.cgImage {
            let cropFaces = visionTracker.detect(in: croppedCG, orientation: .up)
            bestCropFace = cropFaces.max { a, b in
                (a.boundingBox.width * a.boundingBox.height) < (b.boundingBox.width * b.boundingBox.height)
            }
            if let bestCropFace,
               let extracted90 = morpher.extractCanonical90Points(from: bestCropFace, featherInset: 0.16) {
                canonicalUVs = extracted90
                hasLandmarks = true
                mouthOpenRatio = bestCropFace.expressions.jawOpen
            }
        }

        let fileName = "custom_mask_\(UUID().uuidString).png"
        try storage.saveCustomMaskImage(preparedImage, fileName: fileName)

        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let mask = CustomCharacterMask(
            name: cleanName.isEmpty ? "AI Face" : cleanName,
            imageFileName: fileName,
            anchorCenter: SIMD2<Float>(0.5, 0.5),
            scale: 1.0,
            verticalOffset: 0.0,
            opacity: 1.0,
            featherRadius: 0.16,
            colorMatchStrength: 0.55,
            enableExpressionWarp: true,
            hasCanonicalLandmarks: hasLandmarks,
            sourceCanonicalUVs: canonicalUVs,
            sourceMouthOpenRatio: mouthOpenRatio,
            sourceLatent512: [],
            latentVersion: CustomCharacterMask.currentLatentVersion
        )
        return (mask, preparedImage, bestCropFace)
    }

    public func importCharacterGraphic(
        from image: UIImage,
        name: String
    ) throws -> (mask: CustomCharacterMask, previewImage: UIImage) {
        let prepared = try prepareFaceThumbnailOnly(from: image, name: name)
        var mask = prepared.mask
        if let croppedCG = prepared.previewImage.cgImage,
           let face = prepared.detectedFace,
           let extractedLatent = neuralEngine.extractSourceLatent(cgImage: croppedCG, face: face) {
            mask.sourceLatent512 = extractedLatent
            mask.latentVersion = CustomCharacterMask.currentLatentVersion
            neuralEngine.prewarmConditioner(for: mask)
        }
        return (mask, prepared.previewImage)
    }

    /// Backfills or upgrades the 512-D ArcFace v2 neural embedding for previously imported masks if missing or v1.
    public func upgradeMaskWithNeuralLatentIfNeeded(_ mask: CustomCharacterMask) -> CustomCharacterMask {
        guard !mask.hasNeuralEmbedding,
              let cg = loadMaskCGImage(for: mask) else {
            return mask
        }
        let faces = visionTracker.detect(in: cg, orientation: .up)
        guard let best = faces.max(by: { ($0.boundingBox.width * $0.boundingBox.height) < ($1.boundingBox.width * $1.boundingBox.height) }),
              let latent = neuralEngine.extractSourceLatent(cgImage: cg, face: best) else {
            return mask
        }
        var updated = mask
        updated.sourceLatent512 = latent
        updated.latentVersion = CustomCharacterMask.currentLatentVersion
        neuralEngine.prewarmConditioner(for: updated)
        return updated
    }

    public func loadMaskCGImage(for mask: CustomCharacterMask) -> CGImage? {
        storage.loadCustomMaskImage(fileName: mask.imageFileName)?.normalizedUpImage(maxDimension: 1024).cgImage
    }

    private func renderUprightFaceCrop(
        cgImage: CGImage,
        normalizedCrop: CGRect,
        outputSize: Int,
        keepAlphaForSticker: Bool
    ) -> UIImage {
        let pxW = CGFloat(cgImage.width)
        let pxH = CGFloat(cgImage.height)
        let cropRect = CGRect(
            x: round(normalizedCrop.origin.x * pxW),
            y: round(normalizedCrop.origin.y * pxH),
            width: max(32, round(normalizedCrop.size.width * pxW)),
            height: max(32, round(normalizedCrop.size.height * pxH))
        )
        let cropped = cgImage.cropping(to: cropRect) ?? cgImage

        let size = CGSize(width: outputSize, height: outputSize)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = !keepAlphaForSticker
        return UIGraphicsImageRenderer(size: size, format: format).image { ctx in
            let rect = CGRect(origin: .zero, size: size)
            if keepAlphaForSticker {
                ctx.cgContext.clear(rect)
            }
            UIImage(cgImage: cropped, scale: 1.0, orientation: .up).draw(in: rect)
        }
    }
}
