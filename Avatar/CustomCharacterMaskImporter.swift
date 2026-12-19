import Foundation
import UIKit
import CoreGraphics
import simd

/// Imports user-supplied fictional/cartoon/anime character images and automatically detects
/// the character face region (via Vision) to crop, feather, and map it as a live AR face mask.
/// Strictly for fictional/licensed character graphics; never computes or stores identity embeddings.
public final class CustomCharacterMaskImporter: @unchecked Sendable {
    private let visionTracker = VisionFaceTracker()
    private let storage: LocalStorageManager

    public init(storage: LocalStorageManager = .shared) {
        self.storage = storage
    }

    public func importCharacterGraphic(
        from image: UIImage,
        name: String
    ) throws -> (mask: CustomCharacterMask, previewImage: UIImage) {
        guard let cgImage = image.cgImage else {
            throw NSError(domain: "CustomCharacterMaskImporter", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "Invalid image data."
            ])
        }

        // Auto-detect character face bounding box if present; otherwise center-crop safely
        let detectedFaces = visionTracker.detect(in: cgImage, orientation: .up)
        let cropRectNormalized: CGRect
        if let firstFace = detectedFaces.first {
            // Expand bounding box slightly to include character forehead, ears/hair, and chin
            let expanded = firstFace.boundingBox.insetBy(
                dx: -firstFace.boundingBox.width * 0.22,
                dy: -firstFace.boundingBox.height * 0.22
            )
            cropRectNormalized = expanded.intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        } else {
            // Non-human / highly stylized anime or cartoon character: use centered square region
            cropRectNormalized = CGRect(x: 0.1, y: 0.08, width: 0.8, height: 0.84)
        }

        let preparedImage = renderFeatheredMaskImage(cgImage: cgImage, normalizedCrop: cropRectNormalized, outputSize: 512)
        let fileName = "custom_mask_\(UUID().uuidString).png"
        try storage.saveCustomMaskImage(preparedImage, fileName: fileName)

        let mask = CustomCharacterMask(
            name: name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "Custom Character" : name,
            imageFileName: fileName,
            anchorCenter: SIMD2<Float>(0.5, 0.5),
            scale: 1.18,
            verticalOffset: 0.0,
            opacity: 0.96,
            featherRadius: 0.14,
            enableExpressionWarp: true
        )
        return (mask, preparedImage)
    }

    public func loadMaskCGImage(for mask: CustomCharacterMask) -> CGImage? {
        storage.loadCustomMaskImage(fileName: mask.imageFileName)?.cgImage
    }

    private func renderFeatheredMaskImage(
        cgImage: CGImage,
        normalizedCrop: CGRect,
        outputSize: Int
    ) -> UIImage {
        let pxW = CGFloat(cgImage.width)
        let pxH = CGFloat(cgImage.height)
        let cropRect = CGRect(
            x: normalizedCrop.origin.x * pxW,
            y: normalizedCrop.origin.y * pxH,
            width: max(32, normalizedCrop.size.width * pxW),
            height: max(32, normalizedCrop.size.height * pxH)
        )
        let cropped = cgImage.cropping(to: cropRect) ?? cgImage

        let size = CGSize(width: outputSize, height: outputSize)
        let renderer = UIGraphicsImageRenderer(size: size)
        return renderer.image { ctx in
            let cg = ctx.cgContext
            let rect = CGRect(origin: .zero, size: size)
            cg.clear(rect)

            // Soft elliptical clip for clean face blending
            let oval = rect.insetBy(dx: size.width * 0.06, dy: size.height * 0.04)
            cg.addEllipse(in: oval)
            cg.clip()
            UIImage(cgImage: cropped).draw(in: rect)
        }
    }
}
