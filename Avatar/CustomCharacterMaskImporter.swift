import Foundation
import UIKit
import CoreGraphics
import simd

/// Imports user-selected character/face images, normalizes EXIF orientation upright,
/// detects exact 90 canonical facial landmarks for true Delaunay mesh face morphing,
/// and crops a clean high-resolution 1024x1024 texture with zero background border artifacts.
public final class CustomCharacterMaskImporter: @unchecked Sendable {
    private let visionTracker = VisionFaceTracker()
    private let morpher = CanonicalFaceMorpher()
    private let storage: LocalStorageManager

    public init(storage: LocalStorageManager = .shared) {
        self.storage = storage
    }

    public func importCharacterGraphic(
        from image: UIImage,
        name: String
    ) throws -> (mask: CustomCharacterMask, previewImage: UIImage) {
        // 1. Always normalize iOS EXIF orientation (.right/.left/.down) to upright (.up) first!
        let uprightImage = image.normalizedUpImage(maxDimension: 1800)
        guard let uprightCG = uprightImage.cgImage else {
            throw NSError(domain: "CustomCharacterMaskImporter", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "Invalid image data."
            ])
        }

        // 2. Detect faces on the upright image and pick the largest face if multiple exist
        let initialFaces = visionTracker.detect(in: uprightCG, orientation: .up)
        let primaryFace = initialFaces.max { a, b in
            (a.boundingBox.width * a.boundingBox.height) < (b.boundingBox.width * b.boundingBox.height)
        }

        let cropNormalized: CGRect
        if let face = primaryFace {
            // Generous padding around face so forehead dome & chin contour fit inside [0...1] with room for blur sampling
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

        // 3. Render clean upright 1024x1024 texture WITHOUT cutting a black oval into the texture
        // (Delaunay contour alpha [0..<24] cuts out 100% of background cleanly without dark edge fringes!)
        let preparedImage = renderUprightFaceCrop(
            cgImage: uprightCG,
            normalizedCrop: cropNormalized,
            outputSize: 1024,
            keepAlphaForSticker: primaryFace == nil
        )

        // 4. Extract high-precision 90 canonical UV landmarks directly on the 1024x1024 cropped image
        var canonicalUVs: [SIMD2<Float>] = []
        var hasLandmarks = false
        var mouthOpenRatio: Float = 0.0

        if let croppedCG = preparedImage.cgImage {
            let cropFaces = visionTracker.detect(in: croppedCG, orientation: .up)
            let bestCropFace = cropFaces.max { a, b in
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
            name: cleanName.isEmpty ? "Face Morph" : cleanName,
            imageFileName: fileName,
            anchorCenter: SIMD2<Float>(0.5, 0.5),
            scale: 1.0,
            verticalOffset: 0.0,
            opacity: 1.0,
            featherRadius: 0.16,
            colorMatchStrength: hasLandmarks ? 0.82 : 0.0,
            enableExpressionWarp: true,
            hasCanonicalLandmarks: hasLandmarks,
            sourceCanonicalUVs: canonicalUVs,
            sourceMouthOpenRatio: mouthOpenRatio
        )
        return (mask, preparedImage)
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
