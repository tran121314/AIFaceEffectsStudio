import Foundation
import Metal
import MetalKit
import CoreVideo
import CoreGraphics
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

private struct AvatarMaskUniformsGPU {
    var opacity: Float
    var glowStrength: Float
    var featherRadius: Float
    var timeSeconds: Float
    var primaryColor: SIMD4<Float>
    var accentColor: SIMD4<Float>
    var isWireframeStyle: Int32
    var isCustomImage: Int32
    var padding: SIMD2<Float> = .zero
}

/// Core Metal Rendering Engine using CVMetalTextureCache (zero-copy camera texture binding),
/// MetalTexturePool, and resilient command buffer error handling.
public final class MetalRenderingEngine: @unchecked Sendable {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue

    private var textureCache: CVMetalTextureCache?
    private let texturePool: MetalTexturePool
    private var postFXPipeline: MTLRenderPipelineState?
    private var avatarMaskPipeline: MTLRenderPipelineState?

    private let meshBuilder = FaceMeshBuilder()
    private let maskGenerator = ProceduralMaskTextureGenerator()
    private let occlusionHandler = OcclusionHandler()
    private let textureLoader: MTKTextureLoader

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
        self.textureLoader = MTKTextureLoader(device: device)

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
        guard let texture = try? textureLoader.newTexture(cgImage: cgImage, options: [
            .SRGB: false,
            .textureUsage: NSNumber(value: MTLTextureUsage.shaderRead.rawValue)
        ]) else { return }
        cacheLock.lock()
        maskTextureCache["custom_\(id)"] = texture
        cacheLock.unlock()
    }

    /// Renders a live camera CVPixelBuffer + tracked faces + stylization into an MTKView drawable.
    public func render(
        pixelBuffer: CVPixelBuffer,
        faces: [TrackedFace],
        configuration: StudioEffectConfiguration,
        customMaskCGImage: CGImage? = nil,
        to drawable: CAMetalDrawable,
        renderPassDescriptor: MTLRenderPassDescriptor,
        completion: (@Sendable (Double, Bool) -> Void)? = nil
    ) {
        let begin = CFAbsoluteTimeGetCurrent()
        guard let sourceTexture = makeZeroCopyTexture(from: pixelBuffer),
              let commandBuffer = commandQueue.makeCommandBuffer(),
              let postFXPipeline,
              let avatarMaskPipeline else {
            completion?(0, false)
            return
        }

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else {
            completion?(0, false)
            return
        }

        let elapsed = Float(CFAbsoluteTimeGetCurrent() - startTime)
        let primaryFace = faces.first
        let faceCenter = primaryFace.map { SIMD2<Float>(Float($0.boundingBox.midX), Float($0.boundingBox.midY)) } ?? SIMD2<Float>(0.5, 0.5)
        let faceHalf = primaryFace.map { SIMD2<Float>(Float($0.boundingBox.width) * 0.5, Float($0.boundingBox.height) * 0.5) } ?? SIMD2<Float>(0.2, 0.25)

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

        // Pass 1: Fullscreen camera feed + Metal post-processing / stylization
        encoder.setRenderPipelineState(postFXPipeline)
        encoder.setFragmentTexture(sourceTexture, index: 0)
        encoder.setFragmentBytes(&postUniforms, length: MemoryLayout<PostFXUniformsGPU>.stride, index: 0)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)

        // Pass 2: 3D Avatar / Fictional Mask / Custom Character Mask Overlay for each tracked face
        if configuration.avatarEffect != .none,
           let maskTex = resolveMaskTexture(configuration: configuration, customCGImage: customMaskCGImage) {
            encoder.setRenderPipelineState(avatarMaskPipeline)
            encoder.setFragmentTexture(maskTex, index: 0)

            let descriptor = AvatarEffectCatalog.descriptor(for: configuration.avatarEffect)
            let isCustom = configuration.avatarEffect == .customCharacterMask
            let scale = isCustom ? (configuration.activeCustomMask?.scale ?? 1.18) : 1.12
            let vOffset = isCustom ? (configuration.activeCustomMask?.verticalOffset ?? 0.0) : 0.0
            let warp = isCustom ? (configuration.activeCustomMask?.enableExpressionWarp ?? true) : true

            for face in faces {
                let occlusion = occlusionHandler.evaluate(for: face, hasDepthBuffer: false)
                let mesh = meshBuilder.buildMesh(
                    for: face,
                    scale: scale,
                    verticalOffset: vOffset,
                    enableExpressionWarp: warp
                )
                guard !mesh.vertices.isEmpty, !mesh.indices.isEmpty else { continue }

                var maskUniforms = AvatarMaskUniformsGPU(
                    opacity: (isCustom ? (configuration.activeCustomMask?.opacity ?? 0.96) : configuration.effectIntensity) * occlusion.recommendedMaskOpacityMultiplier,
                    glowStrength: configuration.glowIntensity,
                    featherRadius: isCustom ? (configuration.activeCustomMask?.featherRadius ?? 0.14) : 0.16,
                    timeSeconds: elapsed,
                    primaryColor: descriptor?.primaryColor ?? SIMD4<Float>(1, 1, 1, 1),
                    accentColor: descriptor?.accentColor ?? SIMD4<Float>(0, 1, 1, 1),
                    isWireframeStyle: (descriptor?.wireframeOverlay ?? false) ? 1 : 0,
                    isCustomImage: isCustom ? 1 : 0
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
        commandBuffer.present(drawable)

        commandBuffer.addCompletedHandler { cb in
            let ms = (CFAbsoluteTimeGetCurrent() - begin) * 1000.0
            let success = (cb.status == .completed)
            completion?(ms, success)
        }
        commandBuffer.commit()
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
              let texture = try? textureLoader.newTexture(cgImage: cgImage, options: [
                .SRGB: false,
                .textureUsage: NSNumber(value: MTLTextureUsage.shaderRead.rawValue)
              ]) else {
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
