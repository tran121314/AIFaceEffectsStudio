import Foundation
import CoreGraphics
import ImageIO
import simd

/// Normalizes coordinates across AVFoundation camera frames, Vision (bottom-left),
/// ARKit 2D projections, and Metal (top-left) into a single canonical Top-Left [0...1] space.
public struct OrientationNormalizer: Sendable {
    public init() {}

    /// Returns the CGImagePropertyOrientation to pass to Vision requests for a raw camera buffer.
    public func exifOrientation(
        for deviceOrientation: StudioOrientation,
        cameraPosition: CameraPosition
    ) -> CGImagePropertyOrientation {
        switch (cameraPosition, deviceOrientation) {
        case (.front, .portrait):
            return .leftMirrored
        case (.front, .portraitUpsideDown):
            return .rightMirrored
        case (.front, .landscapeLeft):
            return .downMirrored
        case (.front, .landscapeRight):
            return .upMirrored
        case (.back, .portrait):
            return .right
        case (.back, .portraitUpsideDown):
            return .left
        case (.back, .landscapeLeft):
            return .up
        case (.back, .landscapeRight):
            return .down
        }
    }

    /// Converts a Vision normalized point (bottom-left origin [0...1]) into canonical Top-Left [0...1] space.
    public func normalizeVisionPoint(
        _ point: CGPoint,
        within boundingBox: CGRect,
        mirrorHorizontally: Bool
    ) -> SIMD2<Float> {
        let globalX = boundingBox.origin.x + point.x * boundingBox.size.width
        let globalY = boundingBox.origin.y + point.y * boundingBox.size.height
        let topLeftY = 1.0 - globalY
        let finalX = mirrorHorizontally ? (1.0 - globalX) : globalX
        return SIMD2<Float>(
            Float(min(max(finalX, 0.0), 1.0)),
            Float(min(max(topLeftY, 0.0), 1.0))
        )
    }

    /// Converts a Vision bounding box (bottom-left origin [0...1]) to canonical Top-Left [0...1] space.
    public func normalizeVisionBoundingBox(
        _ box: CGRect,
        mirrorHorizontally: Bool
    ) -> CGRect {
        let topLeftY = 1.0 - box.origin.y - box.size.height
        let finalX = mirrorHorizontally ? (1.0 - box.origin.x - box.size.width) : box.origin.x
        return CGRect(
            x: min(max(finalX, 0.0), 1.0),
            y: min(max(topLeftY, 0.0), 1.0),
            width: min(max(box.size.width, 0.0), 1.0),
            height: min(max(box.size.height, 0.0), 1.0)
        )
    }

    /// Rotates a normalized Top-Left point according to display orientation change.
    public func transformPoint(
        _ point: SIMD2<Float>,
        for orientation: StudioOrientation,
        isFrontCamera: Bool
    ) -> SIMD2<Float> {
        var x = point.x
        var y = point.y
        switch orientation {
        case .portrait:
            break
        case .portraitUpsideDown:
            x = 1.0 - x
            y = 1.0 - y
        case .landscapeLeft:
            let nx = y
            let ny = 1.0 - x
            x = nx
            y = ny
        case .landscapeRight:
            let nx = 1.0 - y
            let ny = x
            x = nx
            y = ny
        }
        if isFrontCamera {
            x = 1.0 - x
        }
        return SIMD2<Float>(min(max(x, 0), 1), min(max(y, 0), 1))
    }

    /// Converts canonical Top-Left [0...1] to Metal Normalized Device Coordinates [-1...1].
    public func toMetalNDC(_ point: SIMD2<Float>) -> SIMD2<Float> {
        SIMD2<Float>(point.x * 2.0 - 1.0, 1.0 - point.y * 2.0)
    }

    /// Converts Metal NDC [-1...1] back to canonical Top-Left [0...1].
    public func fromMetalNDC(_ ndc: SIMD2<Float>) -> SIMD2<Float> {
        SIMD2<Float>((ndc.x + 1.0) * 0.5, (1.0 - ndc.y) * 0.5)
    }
}
