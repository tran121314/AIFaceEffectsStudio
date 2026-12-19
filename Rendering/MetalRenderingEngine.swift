import Foundation
import Metal
import MetalKit
import CoreVideo
import CoreGraphics
import UIKit
import simd

private struct PostFXUniformsGPU {
    var stylizationMode: Int32
    var effectIntensity: Float
    var glowIntensity: Float
    var outlineStrength: Float
    var splitPosition: Float
    var enableSplit: Int32
    var faceCenter: SIMD2<Float>
    var faceHalfSize: SIMD2<Float>
    var timeSeconds: Float
    var padding: Float = 0
}

// Exact 64-byte layout matching Metal AvatarMaskUniforms
private struct AvatarMaskUniformsGPU {
    var opacity: Float
    var glowStrength: Float
    var featherRadius: Float
    var timeSeconds: Float
    var primaryColor: SIMD4<Float>
    var accentColor: SIMD4<Float>
    var isWireframeStyle: Int32
    var isCustomImage: Int32
    var isLandmarkMorph: Int32
    var colorMatchStrength: Float
}

/// Core Metal Rendering Engine using CVMetalTextureCache (zero-copy camera texture binding),
/// deterministic RGBA8 texture upload (zero R/B channel-swap bugs), 90-vertex Delaunay Face Morphing
/// with live Quotient-Image skin/lighting fusion, and offscreen rendering for Photo/Video export.
public final class MetalRenderingEngine: @unchecked Sendable {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue

    private var textureCache: CVMetalTextureCache?
    private let texturePool: MetalTexturePool
    private var postFXPipeline: MTLRenderPipelineState?
    private var avatarMaskPipeline: MTLRenderPipelineState?

    private let meshBuilder = FaceMeshBuilder()
    private let faceMorpher = CanonicalFaceMorpher()
    private let maskGenerator = ProceduralMaskTextureGenerator()
    private let occlusionHandler = OcclusionHandler()

    private var maskTextureCache: [String: MTLTexture] = [:]
    private let cacheLock = NSLock()
    private let startTime = CFAbsoluteTimeGetCurrent()

    public init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            return nil
        }
        self.device = device
        self.commandQueue = queue
        self.texturePool = MetalTexturePool(device: device)

        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &textureCache)
        buildPipelines()
    }

    public func handleMemoryWarning() {
        texturePool.purgeAll()
        maskGenerator.clearCache()
        cacheLock.lock()
        maskTextureCache.removeAll()
        cacheLock.unlock()
        if let cache = textureCache {
            CVMetalTextureCacheFlush(cache, 0)
        }
    }

    public func registerCustomMaskTexture(id: String, cgImage: CGImage) {
        guard let texture = makeExactRGBA8Texture(from: cgImage) else { return }
        cacheLock.lock()
        maskTextureCache["custom_\(id)"] = texture
        cacheLock.unlock()
    }

    /// Computes Aspect-Fill NDC scaling so camera feed & face mesh align 1:1 without horizontal squishing.
    public static func computeAspectFillScale(cameraWidth: Int, cameraHeight: Int, viewportSize: CGSize) -> SIMD2<Float> {
        let camAspect = Float(max(cameraWidth, 1)) / Float(max(cameraHeight, 1))
        let viewAspect = Float(max(viewportSize.width, 1)) / Float(max(viewportSize.height, 1))
        if camAspect > viewAspect {
            return SIMD2<Float>(camAspect / viewAspect, 1.0)
        } else {
            return SIMD2<Float>(1.0, viewAspect / max(camAspect, 1e-4))
        }
    }

    /// Renders a live camera CVPixelBuffer + tracked faces + stylization into an MTKView drawable.
    public func render(
        pixelBuffer: CVPixelBuffer,
        faces: [TrackedFace],
        configuration: StudioEffectConfiguration,
        customMaskCGImage: CGImage? = nil,
        viewportSize: CGSize,
        to drawable: CAMetalDrawable,
        renderPassDescriptor: MTLRenderPassDescriptor,
        completion: (@Sendable (Double, Bool) -> Void)? = nil
    ) {
        let begin = CFAbsoluteTimeGetCurrent()
        guard let sourceTexture = makeZeroCopyTexture(from: pixelBuffer),
              let commandBuffer = commandQueue.makeCommandBuffer() else {
            completion?(0, false)
            return
        }

        let aspectScale = Self.computeAspectFillScale(
            cameraWidth: sourceTexture.width,
            cameraHeight: sourceTexture.height,
            viewportSize: viewportSize
        )

        guard encodeRenderPasses(
            commandBuffer: commandBuffer,
            renderPassDescriptor: renderPassDescriptor,
            sourceTexture: sourceTexture,
            faces: faces,
            configuration: configuration,
            customMaskCGImage: customMaskCGImage,
            aspectScale: aspectScale
        ) else {
            completion?(0, false)
            return
        }

        commandBuffer.present(drawable)
        commandBuffer.addCompletedHandler { cb in
            let ms = (CFAbsoluteTimeGetCurrent() - begin) * 1000.0
            completion?(ms, cb.status == .completed)
        }
        commandBuffer.commit()
    }

    /// Renders a static UIImage or video frame offscreen using the exact same Metal 90-vertex Delaunay Face Morph + Relighting shaders.
    public func renderOffscreen(
        sourceImage: UIImage,
        faces: [TrackedFace],
        configuration: StudioEffectConfiguration,
        customMaskCGImage: CGImage? = nil
    ) -> UIImage? {
        let upright = sourceImage.normalizedUpImage(maxDimension: 1920)
        guard let srcCG = upright.cgImage,
              let sourceTexture = makeExactRGBA8Texture(from: srcCG) else {
            return nil
        }

        let width = sourceTexture.width
        let height = sourceTexture.height
        let targetDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        targetDesc.usage = [.renderTarget, .shaderRead]
        targetDesc.storageMode = .shared

        guard let outTexture = device.makeTexture(descriptor: targetDesc),
              let commandBuffer = commandQueue.makeCommandBuffer() else {
            return nil
        }

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = outTexture
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)

        guard encodeRenderPasses(
            commandBuffer: commandBuffer,
            renderPassDescriptor: rpd,
            sourceTexture: sourceTexture,
            faces: faces,
            configuration: configuration,
            customMaskCGImage: customMaskCGImage,
            aspectScale: SIMD2<Float>(1.0, 1.0)
        ) else {
            return nil
        }

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        guard commandBuffer.status == .completed else { return nil }

        return makeUIImageFromBGRA8Texture(outTexture)
    }

    private func encodeRenderPasses(
        commandBuffer: MTLCommandBuffer,
        renderPassDescriptor: MTLRenderPassDescriptor,
        sourceTexture: MTLTexture,
        faces: [TrackedFace],
        configuration: StudioEffectConfiguration,
        customMaskCGImage: CGImage?,
        aspectScale: SIMD2<Float>
    ) -> Bool {
        guard let postFXPipeline,
              let avatarMaskPipeline,
              let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else {
            return false
        }

        let elapsed = Float(CFAbsoluteTimeGetCurrent() - startTime)
        let primaryFace = faces.first
        let faceCenter = primaryFace.map { SIMD2<Float>(Float($0.boundingBox.midX), Float($0.boundingBox.midY)) } ?? SIMD2<Float>(0.5, 0.5)
        let faceHalf = primaryFace.map { SIMD2<Float>(Float($0.boundingBox.width) * 0.5, Float($0.boundingBox.height) * 0.5) } ?? SIMD2<Float>(0.2, 0.25)

        var quadScale = aspectScale
        var postUniforms = PostFXUniformsGPU(
            stylizationMode: mapStylizationIndex(configuration.stylization),
            effectIntensity: configuration.effectIntensity,
            glowIntensity: configuration.glowIntensity,
            outlineStrength: configuration.outlineStrength,
            splitPosition: configuration.splitPosition,
            enableSplit: configuration.showBeforeAfterSplit ? 1 : 0,
            faceCenter: faceCenter,
            faceHalfSize: faceHalf,
            timeSeconds: elapsed
        )

        // Pass 1: Aspect-Fill Camera Feed + Metal Stylization
        encoder.setRenderPipelineState(postFXPipeline)
        encoder.setVertexBytes(&quadScale, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
        encoder.setFragmentTexture(sourceTexture, index: 0)
        encoder.setFragmentBytes(&postUniforms, length: MemoryLayout<PostFXUniformsGPU>.stride, index: 0)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)

        // Pass 2: 90-Vertex Delaunay Face Morph OR 3D Procedural Avatar Mask
        if configuration.avatarEffect != .none,
           let maskTex = resolveMaskTexture(configuration: configuration, customCGImage: customMaskCGImage) {
            encoder.setRenderPipelineState(avatarMaskPipeline)
            encoder.setFragmentTexture(maskTex, index: 0)
            encoder.setFragmentTexture(sourceTexture, index: 1)

            let descriptor = AvatarEffectCatalog.descriptor(for: configuration.avatarEffect)
            let isCustom = configuration.avatarEffect == .customCharacterMask

            for face in faces {
                let occlusion = occlusionHandler.evaluate(for: face, hasDepthBuffer: false)

                let mesh: (vertices: [AvatarVertex], indices: [UInt16])
                let usedLandmarkMorph: Bool

                if isCustom,
                   let customMask = configuration.activeCustomMask,
                   let morphed = faceMorpher.buildMorphedMesh(liveFace: face, mask: customMask, aspectScale: aspectScale) {
                    mesh = morphed
                    usedLandmarkMorph = true
                } else {
                    let scale = isCustom ? (configuration.activeCustomMask?.scale ?? 1.12) : 1.12
                    let vOffset = isCustom ? (configuration.activeCustomMask?.verticalOffset ?? 0.0) : 0.0
                    let warp = isCustom ? (configuration.activeCustomMask?.enableExpressionWarp ?? true) : true
                    mesh = meshBuilder.buildMesh(
                        for: face,
                        scale: scale,
                        verticalOffset: vOffset,
                        enableExpressionWarp: warp,
                        aspectScale: aspectScale
                    )
                    usedLandmarkMorph = false
                }

                guard !mesh.vertices.isEmpty, !mesh.indices.isEmpty else { continue }

                let baseOpacity = isCustom ? (configuration.activeCustomMask?.opacity ?? 1.0) : configuration.effectIntensity
                let effectiveOpacity = usedLandmarkMorph ? baseOpacity : (baseOpacity * occlusion.recommendedMaskOpacityMultiplier)

                var maskUniforms = AvatarMaskUniformsGPU(
                    opacity: effectiveOpacity,
                    glowStrength: configuration.glowIntensity,
                    featherRadius: isCustom ? (configuration.activeCustomMask?.featherRadius ?? 0.16) : 0.16,
                    timeSeconds: elapsed,
                    primaryColor: descriptor?.primaryColor ?? SIMD4<Float>(1, 1, 1, 1),
                    accentColor: descriptor?.accentColor ?? SIMD4<Float>(0, 1, 1, 1),
                    isWireframeStyle: (descriptor?.wireframeOverlay ?? false) ? 1 : 0,
                    isCustomImage: isCustom ? 1 : 0,
                    isLandmarkMorph: usedLandmarkMorph ? 1 : 0,
                    colorMatchStrength: isCustom ? (configuration.activeCustomMask?.colorMatchStrength ?? 0.82) : 0.0
                )

                encoder.setVertexBytes(mesh.vertices, length: MemoryLayout<AvatarVertex>.stride * mesh.vertices.count, index: 0)
                encoder.setFragmentBytes(&maskUniforms, length: MemoryLayout<AvatarMaskUniformsGPU>.stride, index: 0)

                if let indexBuffer = device.makeBuffer(
                    bytes: mesh.indices,
                    length: MemoryLayout<UInt16>.stride * mesh.indices.count,
                    options: .storageModeShared
                ) {
                    encoder.drawIndexedPrimitives(
                        type: .triangle,
                        indexCount: mesh.indices.count,
                        indexType: .uint16,
                        indexBuffer: indexBuffer,
                        indexBufferOffset: 0
                    )
                }
            }
        }

        encoder.endEncoding()
        return true
    }

    /// Deterministic RGBA8888 texture upload bypassing MTKTextureLoader so R and B channels NEVER swap on iOS.
    private func makeExactRGBA8Texture(from cgImage: CGImage) -> MTLTexture? {
        let width = cgImage.width
        let height = cgImage.height
        guard width > 0, height > 0 else { return nil }

        let bytesPerRow = width * 4
        var rawBytes = [UInt8](repeating: 0, count: bytesPerRow * height)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue

        let drew = rawBytes.withUnsafeMutableBytes { ptr -> Bool in
            guard let baseAddress = ptr.baseAddress,
                  let ctx = CGContext(
                    data: baseAddress,
                    width: width,
                    height: height,
                    bitsPerComponent: 8,
                    bytesPerRow: bytesPerRow,
                    space: colorSpace,
                    bitmapInfo: bitmapInfo
                  ) else {
                return false
            }
            ctx.clear(CGRect(x: 0, y: 0, width: width, height: height))
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drew else { return nil }

        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        guard let texture = device.makeTexture(descriptor: desc) else { return nil }

        rawBytes.withUnsafeBytes { ptr in
            if let base = ptr.baseAddress {
                texture.replace(
                    region: MTLRegionMake2D(0, 0, width, height),
                    mipmapLevel: 0,
                    withBytes: base,
                    bytesPerRow: bytesPerRow
                )
            }
        }
        return texture
    }

    private func makeUIImageFromBGRA8Texture(_ texture: MTLTexture) -> UIImage? {
        let width = texture.width
        let height = texture.height
        let bytesPerRow = width * 4
        var bgraBytes = [UInt8](repeating: 0, count: bytesPerRow * height)
        bgraBytes.withUnsafeMutableBytes { ptr in
            if let base = ptr.baseAddress {
                texture.getBytes(
                    base,
                    bytesPerRow: bytesPerRow,
                    from: MTLRegionMake2D(0, 0, width, height),
                    mipmapLevel: 0
                )
            }
        }

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        // Metal .bgra8Unorm in memory [B, G, R, A] == premultipliedFirst | byteOrder32Little
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        guard let provider = CGDataProvider(data: Data(bgraBytes) as CFData),
              let cgImg = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: bytesPerRow,
                space: colorSpace,
                bitmapInfo: bitmapInfo,
                provider: provider,
                decode: nil,
                shouldInterpolate: true,
                intent: .defaultIntent
              ) else {
            return nil
        }
        return UIImage(cgImage: cgImg, scale: 1.0, orientation: .up)
    }

    private func makeZeroCopyTexture(from pixelBuffer: CVPixelBuffer) -> MTLTexture? {
        guard let cache = textureCache else { return nil }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        var cvTexture: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            cache,
            pixelBuffer,
            nil,
            .bgra8Unorm,
            width,
            height,
            0,
            &cvTexture
        )
        guard status == kCVReturnSuccess, let cvTexture else { return nil }
        return CVMetalTextureGetTexture(cvTexture)
    }

    private func resolveMaskTexture(configuration: StudioEffectConfiguration, customCGImage: CGImage?) -> MTLTexture? {
        if configuration.avatarEffect == .customCharacterMask {
            guard let custom = configuration.activeCustomMask else { return nil }
            let key = "custom_\(custom.id.uuidString)"
            cacheLock.lock()
            if let existing = maskTextureCache[key] {
                cacheLock.unlock()
                return existing
            }
            cacheLock.unlock()

            if let cgImage = customCGImage {
                registerCustomMaskTexture(id: custom.id.uuidString, cgImage: cgImage)
                cacheLock.lock()
                let loaded = maskTextureCache[key]
                cacheLock.unlock()
                return loaded
            }
            return nil
        }

        let key = configuration.avatarEffect.rawValue
        cacheLock.lock()
        if let existing = maskTextureCache[key] {
            cacheLock.unlock()
            return existing
        }
        cacheLock.unlock()

        guard let cgImage = maskGenerator.textureImage(for: configuration.avatarEffect),
              let texture = makeExactRGBA8Texture(from: cgImage) else {
            return nil
        }

        cacheLock.lock()
        maskTextureCache[key] = texture
        cacheLock.unlock()
        return texture
    }

    private func buildPipelines() {
        guard let library = device.makeDefaultLibrary() else { return }

        if let vFunc = library.makeFunction(name: "fullscreen_quad_vertex"),
           let fFunc = library.makeFunction(name: "postfx_stylize_fragment") {
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vFunc
            desc.fragmentFunction = fFunc
            desc.colorAttachments[0].pixelFormat = .bgra8Unorm
            postFXPipeline = try? device.makeRenderPipelineState(descriptor: desc)
        }

        if let vFunc = library.makeFunction(name: "avatar_mask_vertex"),
           let fFunc = library.makeFunction(name: "avatar_mask_fragment") {
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vFunc
            desc.fragmentFunction = fFunc
            let attachment = desc.colorAttachments[0]
            attachment?.pixelFormat = .bgra8Unorm
            attachment?.isBlendingEnabled = true
            attachment?.rgbBlendOperation = .add
            attachment?.alphaBlendOperation = .add
            attachment?.sourceRGBBlendFactor = .sourceAlpha
            attachment?.destinationRGBBlendFactor = .oneMinusSourceAlpha
            attachment?.sourceAlphaBlendFactor = .one
            attachment?.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            avatarMaskPipeline = try? device.makeRenderPipelineState(descriptor: desc)
        }
    }

    private func mapStylizationIndex(_ mode: StylizationMode) -> Int32 {
        switch mode {
        case .none: return 0
        case .cartoon: return 1
        case .illustration: return 2
        case .animeNPR: return 3
        case .neonOutline: return 4
        case .pixelArt: return 5
        case .cyberColorGrade: return 6
        case .backgroundBlur: return 7
        }
    }
}
