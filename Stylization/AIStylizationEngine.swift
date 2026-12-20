import Foundation
import CoreML
import CoreImage
import CoreVideo
import Metal

/// Offline Non-Photorealistic (NPR) AI Stylization Engine.
/// Supports verified Core ML .mlpackage/.mlmodelc stylization models via ModelManager
/// and provides zero-dependency GPU-accelerated CoreImage/Metal NPR fallbacks (Cartoon,
/// Illustration, Anime NPR, Cyber Color Grade, Background Blur).
/// Strictly prohibits any real-person identity embedding or identity swapping models.
public final class AIStylizationEngine: @unchecked Sendable {
    private let aiQueue = DispatchQueue(label: "com.aifaceeffects.ai.stylization", qos: .userInitiated)
    private let ciContext: CIContext
    private let computeConfigurator = CoreMLComputeConfigurator()
    private var loadedCoreMLModel: MLModel?
    private var loadedModelID: String?
    private let lock = NSLock()

    public init(metalDevice: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        if let device = metalDevice {
            self.ciContext = CIContext(mtlDevice: device, options: [.cacheIntermediates: false])
        } else {
            self.ciContext = CIContext(options: [.useSoftwareRenderer: false])
        }
    }

    public func loadVerifiedCoreMLModel(from manifest: ModelManifestRecord, compiledURL: URL, thermalState: ProcessInfo.ThermalState) throws {
        guard manifest.licenseApproved else {
            throw ModelManagerError.unapprovedLicense(manifest.name)
        }
        let config = computeConfigurator.makeConfiguration(thermalState: thermalState)
        let model = try MLModel(contentsOf: compiledURL, configuration: config)
        lock.lock()
        self.loadedCoreMLModel = model
        self.loadedModelID = manifest.id
        lock.unlock()
    }

    public func unloadModel() {
        lock.lock()
        loadedCoreMLModel = nil
        loadedModelID = nil
        lock.unlock()
    }

    /// Applies non-photorealistic stylization to a CIImage (used in Photo Mode, Video Mode, and optional live CoreML pass).
    public func stylize(
        image: CIImage,
        mode: StylizationMode,
        intensity: Float,
        faceBoundingBox: CGRect? = nil
    ) -> CIImage {
        let strength = Double(min(max(intensity, 0), 1))
        guard mode != .none, strength > 0.01 else { return image }

        switch mode {
        case .none:
            return image

        case .cartoon:
            let posterized = image
                .applyingFilter("CIColorPosterize", parameters: ["inputLevels": 7.0 - strength * 2.5])
                .applyingFilter("CIColorControls", parameters: ["inputSaturation": 1.0 + strength * 0.45, "inputContrast": 1.0 + strength * 0.18])
            let edges = image
                .applyingFilter("CIEdges", parameters: ["inputIntensity": 2.5 * strength])
                .applyingFilter("CIColorInvert")
            return posterized.applyingFilter("CIMultiplyCompositing", parameters: ["inputBackgroundImage": edges])

        case .illustration:
            return image
                .applyingFilter("CIComicEffect")
                .applyingFilter("CIColorControls", parameters: ["inputSaturation": 1.0 + strength * 0.25])

        case .animeNPR:
            let smooth = image
                .applyingFilter("CIMedianFilter")
                .applyingFilter("CIColorPosterize", parameters: ["inputLevels": 9.0 - strength * 3.0])
                .applyingFilter("CIVibrance", parameters: ["inputAmount": strength * 0.85])
            return smooth

        case .neonOutline:
            let edges = image
                .applyingFilter("CIEdges", parameters: ["inputIntensity": 4.0 * strength])
                .applyingFilter("CIBloom", parameters: ["inputRadius": 8.0, "inputIntensity": 0.9])
                .applyingFilter("CIHueAdjust", parameters: ["inputAngle": 1.8])
            let darkened = image.applyingFilter("CIExposureAdjust", parameters: ["inputEV": -1.4 * strength])
            return edges.applyingFilter("CIAdditionCompositing", parameters: ["inputBackgroundImage": darkened])

        case .pixelArt:
            let scale = max(4.0, 18.0 * strength)
            return image.applyingFilter("CIPixellate", parameters: ["inputScale": scale])

        case .cyberColorGrade:
            return image
                .applyingFilter("CIColorControls", parameters: [
                    "inputSaturation": 1.0 + strength * 0.55,
                    "inputContrast": 1.0 + strength * 0.25
                ])
                .applyingFilter("CITemperatureAndTint", parameters: [
                    "inputNeutral": CIVector(x: 6500, y: 0),
                    "inputTargetNeutral": CIVector(x: 4200, y: 45 * strength)
                ])

        case .backgroundBlur:
            let blurred = image
                .clampedToExtent()
                .applyingFilter("CIGaussianBlur", parameters: ["inputRadius": 14.0 * strength])
                .cropped(to: image.extent)
            guard let faceBox = faceBoundingBox else { return blurred }
            let extent = image.extent
            let centerX = extent.minX + faceBox.midX * extent.width
            // CoreImage uses bottom-left origin
            let centerY = extent.minY + (1.0 - faceBox.midY) * extent.height
            let radius0 = max(faceBox.width * extent.width, faceBox.height * extent.height) * 0.55
            let radius1 = radius0 * 1.45
            let radialMask = CIFilter(name: "CIRadialGradient", parameters: [
                "inputCenter": CIVector(x: centerX, y: centerY),
                "inputRadius0": radius0,
                "inputRadius1": radius1,
                "inputColor0": CIColor.white,
                "inputColor1": CIColor.clear
            ])?.outputImage?.cropped(to: extent)
            guard let mask = radialMask else { return blurred }
            return image.applyingFilter("CIBlendWithMask", parameters: [
                "inputBackgroundImage": blurred,
                "inputMaskImage": mask
            ])
        }
    }

    public func renderToCGImage(_ ciImage: CIImage) -> CGImage? {
        ciContext.createCGImage(ciImage, from: ciImage.extent)
    }

    public func render(_ ciImage: CIImage, to pixelBuffer: CVPixelBuffer) {
        ciContext.render(ciImage, to: pixelBuffer)
    }
}
