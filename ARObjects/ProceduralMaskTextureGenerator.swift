import Foundation
import UIKit
import CoreGraphics

/// Generates original, self-contained procedural fictional mask textures (512x512 RGBA)
/// for all 10 built-in AvatarEffectKind presets so the app works 100% offline out of the box.
public final class ProceduralMaskTextureGenerator: @unchecked Sendable {
    private var cache: [AvatarEffectKind: CGImage] = [:]
    private let lock = NSLock()

    public init() {}

    public func textureImage(for kind: AvatarEffectKind, size: Int = 512) -> CGImage? {
        guard kind != .none && kind != .customCharacterMask else { return nil }

        lock.lock()
        if let cached = cache[kind] {
            lock.unlock()
            return cached
        }
        lock.unlock()

        let descriptor = AvatarEffectCatalog.descriptor(for: kind)
        let primary = descriptor?.primaryColor ?? SIMD4<Float>(0, 1, 1, 1)
        let accent = descriptor?.accentColor ?? SIMD4<Float>(1, 0, 1, 1)

        let renderer = UIGraphicsImageRenderer(size: CGSize(width: size, height: size))
        let uiImage = renderer.image { ctx in
            let cg = ctx.cgContext
            let rect = CGRect(x: 0, y: 0, width: size, height: size)
            cg.clear(rect)

            let w = CGFloat(size)
            let h = CGFloat(size)
            let primaryColor = UIColor(
                red: CGFloat(primary.x),
                green: CGFloat(primary.y),
                blue: CGFloat(primary.z),
                alpha: CGFloat(primary.w)
            )
            let accentColor = UIColor(
                red: CGFloat(accent.x),
                green: CGFloat(accent.y),
                blue: CGFloat(accent.z),
                alpha: CGFloat(accent.w)
            )

            // Base elliptical face plate
            let faceOval = CGRect(x: w * 0.12, y: h * 0.08, width: w * 0.76, height: h * 0.84)
            cg.saveGState()
            cg.addEllipse(in: faceOval)
            cg.clip()

            switch kind {
            case .cyberpunkMask, .roboticFacePlate:
                primaryColor.withAlphaComponent(0.32).setFill()
                cg.fill(faceOval)
                // Visor band across eyes
                let visor = CGRect(x: w * 0.16, y: h * 0.30, width: w * 0.68, height: h * 0.16)
                accentColor.withAlphaComponent(0.82).setFill()
                UIBezierPath(roundedRect: visor, cornerRadius: 18).fill()
                // Circuit lines
                primaryColor.setStroke()
                cg.setLineWidth(4)
                for i in 1...4 {
                    let y = h * (0.54 + CGFloat(i) * 0.08)
                    cg.move(to: CGPoint(x: w * 0.22, y: y))
                    cg.addLine(to: CGPoint(x: w * 0.78, y: y))
                }
                cg.strokePath()

            case .cartoonFace, .animeAvatar:
                primaryColor.withAlphaComponent(0.55).setFill()
                cg.fill(faceOval)
                // Stylized expressive eyes
                UIColor.white.setFill()
                cg.fillEllipse(in: CGRect(x: w * 0.24, y: h * 0.30, width: w * 0.18, height: h * 0.14))
                cg.fillEllipse(in: CGRect(x: w * 0.58, y: h * 0.30, width: w * 0.18, height: h * 0.14))
                accentColor.setFill()
                cg.fillEllipse(in: CGRect(x: w * 0.30, y: h * 0.33, width: w * 0.08, height: h * 0.09))
                cg.fillEllipse(in: CGRect(x: w * 0.64, y: h * 0.33, width: w * 0.08, height: h * 0.09))
                // Cheek blush
                UIColor.systemPink.withAlphaComponent(0.45).setFill()
                cg.fillEllipse(in: CGRect(x: w * 0.18, y: h * 0.50, width: w * 0.16, height: h * 0.09))
                cg.fillEllipse(in: CGRect(x: w * 0.66, y: h * 0.50, width: w * 0.16, height: h * 0.09))
                // Stylized smile arc
                accentColor.setStroke()
                cg.setLineWidth(8)
                cg.addArc(center: CGPoint(x: w * 0.5, y: h * 0.62), radius: w * 0.14, startAngle: 0.15 * .pi, endAngle: 0.85 * .pi, clockwise: false)
                cg.strokePath()

            case .fantasyHelmet, .spaceHelmet:
                primaryColor.withAlphaComponent(0.60).setFill()
                cg.fill(faceOval)
                // Helmet brow crest
                accentColor.withAlphaComponent(0.85).setFill()
                cg.fill(CGRect(x: w * 0.12, y: h * 0.08, width: w * 0.76, height: h * 0.20))
                // Clear visor cutout
                cg.setBlendMode(.clear)
                UIBezierPath(roundedRect: CGRect(x: w * 0.22, y: h * 0.30, width: w * 0.56, height: h * 0.24), cornerRadius: 28).fill()
                cg.setBlendMode(.normal)
                accentColor.setStroke()
                cg.setLineWidth(8)
                UIBezierPath(roundedRect: CGRect(x: w * 0.22, y: h * 0.30, width: w * 0.56, height: h * 0.24), cornerRadius: 28).stroke()

            case .animalARMask:
                primaryColor.withAlphaComponent(0.65).setFill()
                cg.fill(faceOval)
                // Nose & whiskers
                accentColor.setFill()
                cg.fillEllipse(in: CGRect(x: w * 0.38, y: h * 0.48, width: w * 0.24, height: h * 0.18))
                UIColor.black.setFill()
                cg.fillEllipse(in: CGRect(x: w * 0.44, y: h * 0.50, width: w * 0.12, height: h * 0.08))
                UIColor.white.setStroke()
                cg.setLineWidth(5)
                for dy in [-18.0, 0.0, 18.0] {
                    cg.move(to: CGPoint(x: w * 0.16, y: h * 0.56 + dy))
                    cg.addLine(to: CGPoint(x: w * 0.35, y: h * 0.56 + dy * 0.5))
                    cg.move(to: CGPoint(x: w * 0.84, y: h * 0.56 + dy))
                    cg.addLine(to: CGPoint(x: w * 0.65, y: h * 0.56 + dy * 0.5))
                }
                cg.strokePath()

            case .digitalFaceGrid, .neonFace:
                primaryColor.setStroke()
                cg.setLineWidth(4)
                let step = w / 10.0
                for x in stride(from: 0, through: w, by: step) {
                    cg.move(to: CGPoint(x: x, y: 0))
                    cg.addLine(to: CGPoint(x: x, y: h))
                }
                for y in stride(from: 0, through: h, by: step) {
                    cg.move(to: CGPoint(x: 0, y: y))
                    cg.addLine(to: CGPoint(x: w, y: y))
                }
                cg.strokePath()
                accentColor.setStroke()
                cg.setLineWidth(8)
                cg.strokeEllipse(in: faceOval.insetBy(dx: 8, dy: 8))

            case .pixelArtFace:
                let block = 32
                for y in stride(from: 0, to: size, by: block) {
                    for x in stride(from: 0, to: size, by: block) {
                        let checker = ((x / block) + (y / block)) % 2 == 0
                        (checker ? primaryColor : accentColor).withAlphaComponent(0.65).setFill()
                        cg.fill(CGRect(x: x, y: y, width: block - 2, height: block - 2))
                    }
                }

            case .none, .customCharacterMask:
                break
            }
            cg.restoreGState()
        }

        if let cgImage = uiImage.cgImage {
            lock.lock()
            cache[kind] = cgImage
            lock.unlock()
            return cgImage
        }
        return nil
    }

    public func clearCache() {
        lock.lock()
        cache.removeAll()
        lock.unlock()
    }
}
