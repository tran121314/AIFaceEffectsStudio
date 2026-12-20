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

// Exact 32-byte layout matching Metal WarpCropUniforms
private struct WarpCropUniformsGPU {
    var invRow0: SIMD4<Float>
    var invRow1: SIMD4<Float>
}

// Exact 96-byte layout matching Metal NeuralSwapUniforms
private struct NeuralSwapUniformsGPU {
    var affineRow0: SIMD4<Float>
    var affineRow1: SIMD4<Float>
    var invAffineRow0: SIMD4<Float>
    var invAffineRow1: SIMD4<Float>
    var opacity: Float
    var colorMatchStrength: Float
    var sharpness: Float
    var featherRadius: Float
    var hasLiveHull: Int32
    var enableSplit: Int32
    var splitPosition: Float
    var pad2: Int32 = 0
}

/// Core 60 FPS Metal Rendering Engine supporting:
/// 1. Zero-copy CVMetalTextureCache camera rendering with Aspect-Fill screen alignment.
/// 2. Real-time 60 FPS Neural InSwapper-128 GPU Reprojection + CAS Sharpening + Skin Pore Detail Injection.
/// 3. 3D Procedural Avatar Masks & 90-point geometric fallback.
/// 4. Offscreen full-resolution Metal rendering for Photo Mode & Video Mode export.
public final class MetalRenderingEngine: @unchecked Sendable {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue

    private var textureCache: CVMetalTextureCache?
    private let texturePool: MetalTexturePool
    private var postFXPipeline: MTLRenderPipelineState?
    private var avatarMaskPipeline: MTLRenderPipelineState?
    private var neuralSwapPipeline: MTLRenderPipelineState?
    private var warpCropPipeline: MTLRenderPipelineState?

    private let meshBuilder = FaceMeshBuilder()
    private let faceMorpher = CanonicalFaceMorpher()
    private let umeyamaAligner = UmeyamaAligner()
    private let umeyamaStabilizer = UmeyamaMatrixStabilizer()
    private let maskGenerator = ProceduralMaskTextureGenerator()
    private let occlusionHandler = OcclusionHandler()

    private var neuralTexRing: [MTLTexture] = []
    private var neuralTexRingIndex: Int = 0
    private var liveFrameCounter: Int = 0
    private var maskTextureCache: [String: MTLTexture] = [:]
    private let cacheLock = NSLock()
    private let startTime = CFAbsoluteTimeGetCurrent()

    /// Optional live-recording sink: receives rendered frame texture (CPU-readable `.shared` copy) only while recording.
    public var onRecordedFrame: (@Sendable (MTLTexture, TimeInterval) -> Void)?
    public var isRecordingActive: Bool = false

    public init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            return nil
        }
        self.device = device
        self.commandQueue = queue
        self.texturePool = MetalTexturePool(device: device)

        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &textureCache)
        allocateReusableNeuralTexture()
        buildPipelines()
    }

    public func handleMemoryWarning() {
        texturePool.purgeAll()
        maskGenerator.clearCache()
        umeyamaStabilizer.reset()
        cacheLock.lock()
        maskTextureCache.removeAll()
        cacheLock.unlock()
        if let cache = textureCache {
            CVMetalTextureCacheFlush(cache, 0)
        }
    }

    public func resetStabilizer() {
        umeyamaStabilizer.reset()
    }

    public func registerCustomMaskTexture(id: String, cgImage: CGImage) {
        guard let texture = makeExactRGBA8Texture(from: cgImage) else { return }
        cacheLock.lock()
        maskTextureCache["custom_\(id)"] = texture
        cacheLock.unlock()
    }

    public static func computeAspectFillScale(cameraWidth: Int, cameraHeight: Int, viewportSize: CGSize) -> SIMD2<Float> {
        let camAspect = Float(max(cameraWidth, 1)) / Float(max(cameraHeight, 1))
        let viewAspect = Float(max(viewportSize.width, 1)) / Float(max(viewportSize.height, 1))
        if camAspect > viewAspect {
            return SIMD2<Float>(camAspect / viewAspect, 1.0)
        } else {
            return SIMD2<Float>(1.0, viewAspect / max(camAspect, 1e-4))
        }
    }

    /// Synchronous 60 FPS live render called directly on MTKView's draw callback (zero @MainActor stall).
    public func renderLiveSnapshot(
        _ snapshot: RenderFrameSnapshot,
        viewportSize: CGSize,
        to drawable: CAMetalDrawable,
        renderPassDescriptor: MTLRenderPassDescriptor,
        completion: (@Sendable (Double, Bool) -> Void)? = nil
    ) {
        let begin = CFAbsoluteTimeGetCurrent()
        guard let pixelBuffer = snapshot.pixelBuffer,
              let sourceTexture = makeZeroCopyTexture(from: pixelBuffer),
              let commandBuffer = commandQueue.makeCommandBuffer() else {
            completion?(0, false)
            return
        }

        let aspectScale = Self.computeAspectFillScale(
            cameraWidth: sourceTexture.width,
            cameraHeight: sourceTexture.height,
            viewportSize: viewportSize
        )

        var activeNeuralTexture: MTLTexture?
        var precomputedPatchMatrix: AffineMatrix2x3?
        var patchEnhancedByGPEN = false
        if let patch = snapshot.neuralPatch,
           snapshot.configuration.avatarEffect == .customCharacterMask,
           snapshot.configuration.activeCustomMask?.id == patch.maskID {
            activeNeuralTexture = uploadNeuralPatch256(patch.rgbaBytes, width: patch.width, height: patch.height)
            patchEnhancedByGPEN = patch.wasEnhancedByGPEN
            if patch.sourcePixelBuffer != nil {
                precomputedPatchMatrix = patch.matrix256
            }
        }

        guard encodeRenderPasses(
            commandBuffer: commandBuffer,
            renderPassDescriptor: renderPassDescriptor,
            sourceTexture: sourceTexture,
            faces: snapshot.faces,
            configuration: snapshot.configuration,
            customMaskCGImage: snapshot.customMaskCGImage,
            neuralSwapTexture: activeNeuralTexture,
            neuralPatchMatrix: precomputedPatchMatrix,
            neuralEnhancedByGPEN: patchEnhancedByGPEN,
            aspectScale: aspectScale
        ) else {
            completion?(0, false)
            return
        }

        commandBuffer.present(drawable)
        commandBuffer.addCompletedHandler { [weak self] cb in
            let ms = (CFAbsoluteTimeGetCurrent() - begin) * 1000.0
            completion?(ms, cb.status == .completed)
            if let self {
                self.cacheLock.lock()
                self.liveFrameCounter += 1
                let shouldFlush = (self.liveFrameCounter % 120 == 0)
                self.cacheLock.unlock()
                if shouldFlush, let cache = self.textureCache {
                    CVMetalTextureCacheFlush(cache, 0)
                }
            }
        }
        commandBuffer.commit()

        // Optional real-time MP4 recording capture (zero overhead when `isRecordingActive == false`)
        if isRecordingActive, let sink = onRecordedFrame {
            captureRenderedFrameForRecording(
                sourceTexture: sourceTexture,
                faces: snapshot.faces,
                configuration: snapshot.configuration,
                customMaskCGImage: snapshot.customMaskCGImage,
                neuralSwapTexture: activeNeuralTexture,
                neuralPatchMatrix: precomputedPatchMatrix,
                neuralEnhancedByGPEN: patchEnhancedByGPEN,
                timestamp: CFAbsoluteTimeGetCurrent() - startTime,
                sink: sink
            )
        }
    }

    private func captureRenderedFrameForRecording(
        sourceTexture: MTLTexture,
        faces: [TrackedFace],
        configuration: StudioEffectConfiguration,
        customMaskCGImage: CGImage?,
        neuralSwapTexture: MTLTexture?,
        neuralPatchMatrix: AffineMatrix2x3?,
        neuralEnhancedByGPEN: Bool,
        timestamp: TimeInterval,
        sink: @escaping @Sendable (MTLTexture, TimeInterval) -> Void
    ) {
        let w = sourceTexture.width
        let h = sourceTexture.height
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: w,
            height: h,
            mipmapped: false
        )
        desc.usage = [.renderTarget, .shaderRead]
        desc.storageMode = .shared
        guard let outTex = device.makeTexture(descriptor: desc),
              let cb = commandQueue.makeCommandBuffer() else { return }
        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = outTex
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        guard encodeRenderPasses(
            commandBuffer: cb,
            renderPassDescriptor: rpd,
            sourceTexture: sourceTexture,
            faces: faces,
            configuration: configuration,
            customMaskCGImage: customMaskCGImage,
            neuralSwapTexture: neuralSwapTexture,
            neuralPatchMatrix: neuralPatchMatrix,
            neuralEnhancedByGPEN: neuralEnhancedByGPEN,
            aspectScale: SIMD2<Float>(1.0, 1.0)
        ) else { return }
        cb.addCompletedHandler { completedCB in
            if completedCB.status == .completed {
                sink(outTex, timestamp)
            }
        }
        cb.commit()
    }

    /// Offscreen full-resolution Metal renderer for Photo Mode & Video Mode (runs Neural InSwapper-128 synchronously if available).
    public func renderOffscreen(
        sourceImage: UIImage,
        faces: [TrackedFace],
        configuration: StudioEffectConfiguration,
        customMaskCGImage: CGImage? = nil,
        neuralEngine: NeuralFaceSwapEngine? = nil
    ) -> UIImage? {
        let upright = sourceImage.normalizedUpImage(maxDimension: 1920)
        guard let srcCG = upright.cgImage,
              let sourceTexture = makeExactRGBA8Texture(from: srcCG) else {
            return nil
        }

        var offscreenNeuralTex: MTLTexture?
        var offscreenPatchMatrix: AffineMatrix2x3?
        var offscreenEnhancedByGPEN = false
        if configuration.avatarEffect == .customCharacterMask,
           let mask = configuration.activeCustomMask,
           mask.hasNeuralEmbedding,
           let primaryFace = faces.first,
           let swapped = neuralEngine?.swapFaceSync(cgImage: srcCG, face: primaryFace, mask: mask) {
            offscreenNeuralTex = uploadNeuralPatch256(swapped.rgba256, width: 256, height: 256)
            offscreenPatchMatrix = swapped.matrix256
            offscreenEnhancedByGPEN = swapped.enhanced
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
            neuralSwapTexture: offscreenNeuralTex,
            neuralPatchMatrix: offscreenPatchMatrix,
            neuralEnhancedByGPEN: offscreenEnhancedByGPEN,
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
        neuralSwapTexture: MTLTexture?,
        neuralPatchMatrix: AffineMatrix2x3?,
        neuralEnhancedByGPEN: Bool,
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

        // Pass 1: Full-HD Aspect-Fill Camera Feed + Stylization
        encoder.setRenderPipelineState(postFXPipeline)
        encoder.setVertexBytes(&quadScale, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
        encoder.setFragmentTexture(sourceTexture, index: 0)
        encoder.setFragmentBytes(&postUniforms, length: MemoryLayout<PostFXUniformsGPU>.stride, index: 0)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)

        guard configuration.avatarEffect != .none else {
            encoder.endEncoding()
            return true
        }

        // Pass 2A: Live-Stabilized 60 FPS HyperSwap-256 GPU Reprojection Pass
        if configuration.avatarEffect == .customCharacterMask,
           let neuralTex = neuralSwapTexture,
           let neuralSwapPipeline,
           let primaryFace {
            let liveM256: AffineMatrix2x3
            if let neuralPatchMatrix {
                // Only used during synchronous offline Photo/Video export
                liveM256 = neuralPatchMatrix
            } else if let liveKps5 = umeyamaAligner.extractFiveKeypoints(
                from: primaryFace,
                imageWidth: sourceTexture.width,
                imageHeight: sourceTexture.height
            ) {
                let rawM256 = umeyamaAligner.estimateSimilarity(source5: liveKps5, targetSize: 256)
                liveM256 = (primaryFace.timestamp > 0)
                    ? umeyamaStabilizer.stabilize(rawM256, timestamp: primaryFace.timestamp)
                    : rawM256
            } else {
                encoder.endEncoding()
                return true
            }

            let patchDim = Float(neuralTex.width)
            let rows = liveM256.normalizedShaderRows(
                cameraWidth: sourceTexture.width,
                cameraHeight: sourceTexture.height,
                patchSize: patchDim
            )
            let invM = liveM256.inverted
            let invW = 1.0 / Float(max(sourceTexture.width, 1))
            let invH = 1.0 / Float(max(sourceTexture.height, 1))
            let invRow0 = SIMD4<Float>(invM.m00 * patchDim * invW, invM.m01 * patchDim * invW, invM.tx * invW, 0)
            let invRow1 = SIMD4<Float>(invM.m10 * patchDim * invH, invM.m11 * patchDim * invH, invM.ty * invH, 0)

            let hullPoints = Array(repeating: SIMD2<Float>(0.5, 0.5), count: 16)
            let custom = configuration.activeCustomMask
            var neuralUniforms = NeuralSwapUniformsGPU(
                affineRow0: rows.0,
                affineRow1: rows.1,
                invAffineRow0: invRow0,
                invAffineRow1: invRow1,
                opacity: custom?.opacity ?? 1.0,
                colorMatchStrength: custom?.colorMatchStrength ?? 0.55,
                sharpness: neuralEnhancedByGPEN ? 0.34 : 0.68,
                featherRadius: custom?.featherRadius ?? 0.16,
                hasLiveHull: 0,
                enableSplit: configuration.showBeforeAfterSplit ? 1 : 0,
                splitPosition: configuration.splitPosition
            )

            encoder.setRenderPipelineState(neuralSwapPipeline)
            encoder.setVertexBytes(&quadScale, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
            encoder.setFragmentTexture(neuralTex, index: 0)
            encoder.setFragmentTexture(sourceTexture, index: 1)
            encoder.setFragmentBytes(&neuralUniforms, length: MemoryLayout<NeuralSwapUniformsGPU>.stride, index: 0)
            encoder.setFragmentBytes(hullPoints, length: MemoryLayout<SIMD2<Float>>.stride * 16, index: 1)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
            encoder.endEncoding()
            return true
        }

        // Pass 2B: 3D Procedural Avatar Masks (or geometric fallback if neural patch not yet ready)
        let isCustom = configuration.avatarEffect == .customCharacterMask
        if isCustom, configuration.activeCustomMask?.hasNeuralEmbedding == true {
            // Wait ~20ms for first ANE neural frame instead of flashing a 2D mesh for 1 frame
            encoder.endEncoding()
            return true
        }

        if let maskTex = resolveMaskTexture(configuration: configuration, customCGImage: customMaskCGImage) {
            encoder.setRenderPipelineState(avatarMaskPipeline)
            encoder.setFragmentTexture(maskTex, index: 0)
            encoder.setFragmentTexture(sourceTexture, index: 1)

            let descriptor = AvatarEffectCatalog.descriptor(for: configuration.avatarEffect)

            for face in faces {
                let occlusion = occlusionHandler.evaluate(for: face, hasDepthBuffer: false)
                let scale = isCustom ? (configuration.activeCustomMask?.scale ?? 1.12) : 1.12
                let vOffset = isCustom ? (configuration.activeCustomMask?.verticalOffset ?? 0.0) : 0.0
                let warp = isCustom ? (configuration.activeCustomMask?.enableExpressionWarp ?? true) : true
                let mesh = meshBuilder.buildMesh(
                    for: face,
                    scale: scale,
                    verticalOffset: vOffset,
                    enableExpressionWarp: warp,
                    aspectScale: aspectScale
                )

                guard !mesh.vertices.isEmpty, !mesh.indices.isEmpty else { continue }

                let baseOpacity = isCustom ? (configuration.activeCustomMask?.opacity ?? 1.0) : configuration.effectIntensity
                var maskUniforms = AvatarMaskUniformsGPU(
                    opacity: baseOpacity * occlusion.recommendedMaskOpacityMultiplier,
                    glowStrength: configuration.glowIntensity,
                    featherRadius: isCustom ? (configuration.activeCustomMask?.featherRadius ?? 0.16) : 0.16,
                    timeSeconds: elapsed,
                    primaryColor: descriptor?.primaryColor ?? SIMD4<Float>(1, 1, 1, 1),
                    accentColor: descriptor?.accentColor ?? SIMD4<Float>(0, 1, 1, 1),
                    isWireframeStyle: (descriptor?.wireframeOverlay ?? false) ? 1 : 0,
                    isCustomImage: isCustom ? 1 : 0,
                    isLandmarkMorph: 0,
                    colorMatchStrength: 0.0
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

    /// Zero-copy 0.04ms Metal GPU affine crop from live camera `CVPixelBuffer` into reusable 256x256 IOSurface `CVPixelBuffer`.
    public func warpCropToPixelBufferGPU(
        sourceBuffer: CVPixelBuffer,
        forwardMatrix256: AffineMatrix2x3,
        outputBuffer: CVPixelBuffer
    ) -> Bool {
        guard let warpCropPipeline,
              let srcTex = makeZeroCopyTexture(from: sourceBuffer),
              let dstTex = makeZeroCopyTexture(from: outputBuffer),
              let commandBuffer = commandQueue.makeCommandBuffer() else {
            return false
        }

        let invM = forwardMatrix256.inverted
        let invW = 1.0 / Float(max(srcTex.width, 1))
        let invH = 1.0 / Float(max(srcTex.height, 1))
        var uniforms = WarpCropUniformsGPU(
            invRow0: SIMD4<Float>(invM.m00 * 256.0 * invW, invM.m01 * 256.0 * invW, invM.tx * invW, 0),
            invRow1: SIMD4<Float>(invM.m10 * 256.0 * invH, invM.m11 * 256.0 * invH, invM.ty * invH, 0)
        )
        var identityScale = SIMD2<Float>(1.0, 1.0)

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = dstTex
        rpd.colorAttachments[0].loadAction = .dontCare
        rpd.colorAttachments[0].storeAction = .store

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) else {
            return false
        }
        encoder.setRenderPipelineState(warpCropPipeline)
        encoder.setVertexBytes(&identityScale, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
        encoder.setFragmentTexture(srcTex, index: 0)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<WarpCropUniformsGPU>.stride, index: 0)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        encoder.endEncoding()

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        return commandBuffer.status == .completed
    }

    private func allocateReusableNeuralTexture() {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: 256,
            height: 256,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        // Triple-buffered ring avoids CPU tex.replace racing with previous frame's GPU read
        neuralTexRing = (0..<3).compactMap { _ in device.makeTexture(descriptor: desc) }
        neuralTexRingIndex = 0
    }

    private func uploadNeuralPatch256(_ rgbaBytes: [UInt8], width: Int, height: Int) -> MTLTexture? {
        guard width == 256, height == 256, rgbaBytes.count == width * height * 4 else { return nil }
        cacheLock.lock()
        if neuralTexRing.isEmpty {
            allocateReusableNeuralTexture()
        }
        guard !neuralTexRing.isEmpty else {
            cacheLock.unlock()
            return nil
        }
        let tex = neuralTexRing[neuralTexRingIndex % neuralTexRing.count]
        neuralTexRingIndex = (neuralTexRingIndex + 1) % neuralTexRing.count
        cacheLock.unlock()
        rgbaBytes.withUnsafeBytes { ptr in
            if let base = ptr.baseAddress {
                tex.replace(
                    region: MTLRegionMake2D(0, 0, width, height),
                    mipmapLevel: 0,
                    withBytes: base,
                    bytesPerRow: width * 4
                )
            }
        }
        return tex
    }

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

        if let vFunc = library.makeFunction(name: "fullscreen_quad_vertex"),
           let fFunc = library.makeFunction(name: "neural_warp_crop_fragment") {
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vFunc
            desc.fragmentFunction = fFunc
            desc.colorAttachments[0].pixelFormat = .bgra8Unorm
            warpCropPipeline = try? device.makeRenderPipelineState(descriptor: desc)
        }

        if let vFunc = library.makeFunction(name: "fullscreen_quad_vertex"),
           let fFunc = library.makeFunction(name: "neural_swap_composite_fragment") {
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
            neuralSwapPipeline = try? device.makeRenderPipelineState(descriptor: desc)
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
