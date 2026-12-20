import Foundation
import CoreVideo
import CoreGraphics
import simd

/// 2x3 Affine Similarity Matrix mapping source pixel (x, y) -> destination pixel (x', y'):
/// x' = m00 * x + m01 * y + tx
/// y' = m10 * x + m11 * y + ty
public struct AffineMatrix2x3: Equatable, Sendable {
    public var m00: Float
    public var m01: Float
    public var tx: Float
    public var m10: Float
    public var m11: Float
    public var ty: Float

    public static let identity = AffineMatrix2x3(m00: 1, m01: 0, tx: 0, m10: 0, m11: 1, ty: 0)

    public init(m00: Float, m01: Float, tx: Float, m10: Float, m11: Float, ty: Float) {
        self.m00 = m00
        self.m01 = m01
        self.tx = tx
        self.m10 = m10
        self.m11 = m11
        self.ty = ty
    }

    @inline(__always)
    public func apply(_ pt: SIMD2<Float>) -> SIMD2<Float> {
        SIMD2<Float>(
            m00 * pt.x + m01 * pt.y + tx,
            m10 * pt.x + m11 * pt.y + ty
        )
    }

    /// Exact inverse 2x3 matrix mapping destination pixel (x', y') back to source pixel (x, y).
    public var inverted: AffineMatrix2x3 {
        let det = m00 * m11 - m01 * m10
        guard abs(det) > 1e-8 else { return .identity }
        let invDet = 1.0 / det
        let im00 =  m11 * invDet
        let im01 = -m01 * invDet
        let im10 = -m10 * invDet
        let im11 =  m00 * invDet
        let itx = -(im00 * tx + im01 * ty)
        let ity = -(im10 * tx + im11 * ty)
        return AffineMatrix2x3(m00: im00, m01: im01, tx: itx, m10: im10, m11: im11, ty: ity)
    }

    /// Converts pixel-space matrix (camera px -> [0..patchSize]) into normalized UV rows for Metal shader:
    /// patchUV.x = dot(row0.xy, camUV) + row0.z
    /// patchUV.y = dot(row1.xy, camUV) + row1.z
    public func normalizedShaderRows(cameraWidth: Int, cameraHeight: Int, patchSize: Float = 128.0) -> (SIMD4<Float>, SIMD4<Float>) {
        let w = Float(max(cameraWidth, 1))
        let h = Float(max(cameraHeight, 1))
        let invP = 1.0 / max(patchSize, 1.0)
        let r0 = SIMD4<Float>(m00 * w * invP, m01 * h * invP, tx * invP, 0)
        let r1 = SIMD4<Float>(m10 * w * invP, m11 * h * invP, ty * invP, 0)
        return (r0, r1)
    }
}

/// Exact InsightFace 5-Point Umeyama Similarity Alignment (`face_align.py` `estimate_norm` & `norm_crop`).
/// Eliminates non-uniform jawline stretching ("fat face") and 2D triangle folding/tearing completely.
public struct UmeyamaAligner: Sendable {
    /// Canonical 5-point ArcFace template for 112x112 (`w600k_r50` embedding input).
    public static let arcfaceDst112: [SIMD2<Float>] = [
        SIMD2<Float>(38.2946, 51.6963), // Screen-left eye center
        SIMD2<Float>(73.5318, 51.5014), // Screen-right eye center
        SIMD2<Float>(56.0252, 71.7366), // Nose tip
        SIMD2<Float>(41.5493, 92.3655), // Screen-left mouth corner
        SIMD2<Float>(70.7299, 92.2041)  // Screen-right mouth corner
    ]

    /// Canonical 5-point InSwapper template for 128x128 (`ratio = 1.0, diff_x = +8.0` per InsightFace `face_align.py`).
    public static let inswapperDst128: [SIMD2<Float>] = [
        SIMD2<Float>(38.2946 + 8.0, 51.6963),
        SIMD2<Float>(73.5318 + 8.0, 51.5014),
        SIMD2<Float>(56.0252 + 8.0, 71.7366),
        SIMD2<Float>(41.5493 + 8.0, 92.3655),
        SIMD2<Float>(70.7299 + 8.0, 92.2041)
    ]

    public init() {}

    /// Extracts the 5 canonical ArcFace keypoints in pixel coordinates [0..width, 0..height] from a TrackedFace.
    public func extractFiveKeypoints(from face: TrackedFace, imageWidth: Int, imageHeight: Int) -> [SIMD2<Float>]? {
        let w = Float(max(imageWidth, 1))
        let h = Float(max(imageHeight, 1))
        let scale = SIMD2<Float>(w, h)
        let lm = face.landmarks

        if lm.leftEye.count >= 3 && lm.rightEye.count >= 3 && lm.outerLips.count >= 4 {
            let rollAxis = SIMD2<Float>(cos(face.headPose.roll), sin(face.headPose.roll))
            // Skull-locked eye socket center (midpoint of inner & outer eye canthus + contour centroid,
            // intentionally ignoring moving pupil excursion so darting eye gaze never shifts the head pose!)
            func skullLockedEyeCenter(_ pts: [SIMD2<Float>]) -> SIMD2<Float> {
                let c = centroid(pts)
                guard let minPt = pts.min(by: { simd_dot($0, rollAxis) < simd_dot($1, rollAxis) }),
                      let maxPt = pts.max(by: { simd_dot($0, rollAxis) < simd_dot($1, rollAxis) }) else {
                    return c
                }
                let canthusMid = (minPt + maxPt) * 0.5
                return canthusMid * 0.70 + c * 0.30
            }

            let cA = skullLockedEyeCenter(lm.leftEye)
            let cB = skullLockedEyeCenter(lm.rightEye)
            let aIsLeft = simd_dot(cA, rollAxis) <= simd_dot(cB, rollAxis)

            let eyeLeft = (aIsLeft ? cA : cB) * scale
            let eyeRight = (aIsLeft ? cB : cA) * scale
            let eyeMid = (eyeLeft + eyeRight) * 0.5
            let rightVec = simd_normalize(eyeRight - eyeLeft)
            let downVec = SIMD2<Float>(-rightVec.y, rightVec.x)

            // Anatomical nose tip: lowest point of noseCrest along downVec blended with nostril-base centroid
            let eyeMidNorm = ((aIsLeft ? cA : cB) + (aIsLeft ? cB : cA)) * 0.5
            let downNorm = downVec
            let noseNorm: SIMD2<Float>
            if let crestTip = lm.noseCrest.max(by: { simd_dot($0 - eyeMidNorm, downNorm) < simd_dot($1 - eyeMidNorm, downNorm) }) {
                if !lm.nose.isEmpty {
                    noseNorm = crestTip * 0.85 + centroid(lm.nose) * 0.15
                } else {
                    noseNorm = crestTip
                }
            } else if !lm.nose.isEmpty {
                noseNorm = centroid(lm.nose)
            } else {
                noseNorm = SIMD2<Float>(Float(face.boundingBox.midX), Float(face.boundingBox.midY))
            }
            let noseTip = noseNorm * scale

            // Left & right mouth corners: minimum & maximum projection of outerLips onto rightVec
            let lipsPx = lm.outerLips.map { $0 * scale }
            let mouthLeft = lipsPx.min { simd_dot($0 - eyeMid, rightVec) < simd_dot($1 - eyeMid, rightVec) } ?? lipsPx[0]
            let mouthRight = lipsPx.max { simd_dot($0 - eyeMid, rightVec) < simd_dot($1 - eyeMid, rightVec) } ?? lipsPx[lipsPx.count - 1]
            _ = downVec

            return [eyeLeft, eyeRight, noseTip, mouthLeft, mouthRight]
        }

        // Fallback if landmarks come from projected 5-point meshUVs[0..<5] stored by ARKitFaceTracker
        if face.meshUVs.count >= 5 && face.source == .arkitTrueDepth {
            return (0..<5).map { face.meshUVs[$0] * scale }
        }

        return nil
    }

    /// Extracts a 16-vertex live anatomical jawline + forehead polygon mapped into canonical [0..1] patchUV space.
    /// Guarantees the swapped face clips tightly along the user's real live jaw contour and never bulges into the background.
    public func extractLiveHull16InPatchUV(
        from face: TrackedFace,
        imageWidth: Int,
        imageHeight: Int,
        forwardMatrix: AffineMatrix2x3,
        patchSize: Float = 256.0
    ) -> [SIMD2<Float>]? {
        let lm = face.landmarks
        guard lm.faceContour.count >= 5, lm.leftEye.count >= 3, lm.rightEye.count >= 3 else {
            return nil
        }
        let w = Float(max(imageWidth, 1))
        let h = Float(max(imageHeight, 1))
        let imgScale = SIMD2<Float>(w, h)
        let invP: Float = 1.0 / max(patchSize, 1.0)

        let cA = centroid(lm.leftEye)
        let cB = centroid(lm.rightEye)
        let rollAxis = SIMD2<Float>(cos(face.headPose.roll), sin(face.headPose.roll))
        let eyeL = (simd_dot(cA, rollAxis) <= simd_dot(cB, rollAxis)) ? cA : cB
        let eyeR = (simd_dot(cA, rollAxis) <= simd_dot(cB, rollAxis)) ? cB : cA
        let eyeMid = (eyeL + eyeR) * 0.5
        let interOcular = max(simd_length(eyeR - eyeL), 0.03)
        let rightVec = (eyeR - eyeL) / interOcular
        let downVec = SIMD2<Float>(-rightVec.y, rightVec.x)

        var rawContour = lm.faceContour
        if simd_dot(rawContour.first! - eyeMid, rightVec) > simd_dot(rawContour.last! - eyeMid, rightVec) {
            rawContour.reverse()
        }

        // Resample 12 jawline points from left temple (0) -> chin (5..6) -> right temple (11)
        var jaw12: [SIMD2<Float>] = []
        jaw12.reserveCapacity(12)
        for k in 0..<12 {
            let t = Float(k) / 11.0 * Float(rawContour.count - 1)
            let i0 = min(Int(t), rawContour.count - 1)
            let i1 = min(i0 + 1, rawContour.count - 1)
            let frac = t - Float(i0)
            let ptNorm = rawContour[i0] + (rawContour[i1] - rawContour[i0]) * frac
            jaw12.append(forwardMatrix.apply(ptNorm * imgScale) * invP)
        }

        // 4 forehead arc points from right temple over eyebrows back to left temple
        let browPts = lm.leftEyebrow + lm.rightEyebrow
        let templeLeft = rawContour.first!
        let templeRight = rawContour.last!
        let templeMid = (templeLeft + templeRight) * 0.5
        let maxBrowLift = browPts.map { simd_dot(templeMid - $0, downVec) }.max() ?? (interOcular * 0.30)
        let foreheadLift = max(interOcular * 0.68, maxBrowLift * 1.32)

        var hull16 = jaw12
        hull16.reserveCapacity(16)
        for k in 1...4 {
            let ang = Float.pi * (Float(k) / 5.0)
            let ptNorm = templeMid + (templeRight - templeMid) * cos(ang) - downVec * (foreheadLift * sin(ang))
            hull16.append(forwardMatrix.apply(ptNorm * imgScale) * invP)
        }
        return hull16.count == 16 ? hull16 : nil
    }

    /// Closed-form proper 2D Umeyama Similarity Transform (`det > 0`, exact match with `skimage.transform.SimilarityTransform`).
    public func estimateSimilarity(source5: [SIMD2<Float>], targetSize: Int) -> AffineMatrix2x3 {
        guard source5.count == 5 else { return .identity }
        let dst5: [SIMD2<Float>]
        if targetSize == 112 {
            dst5 = Self.arcfaceDst112
        } else {
            let scale = Float(targetSize) / 128.0
            dst5 = Self.inswapperDst128.map { $0 * scale }
        }

        let srcMean = centroid(source5)
        let dstMean = centroid(dst5)

        var denom: Float = 0
        var numA: Float = 0
        var numB: Float = 0

        for i in 0..<5 {
            let sx = source5[i].x - srcMean.x
            let sy = source5[i].y - srcMean.y
            let dx = dst5[i].x - dstMean.x
            let dy = dst5[i].y - dstMean.y

            denom += sx * sx + sy * sy
            numA += sx * dx + sy * dy
            numB += sx * dy - sy * dx
        }

        guard denom > 1e-6 else { return .identity }
        let a = numA / denom
        let b = numB / denom
        let tx = dstMean.x - (a * srcMean.x - b * srcMean.y)
        let ty = dstMean.y - (b * srcMean.x + a * srcMean.y)

        return AffineMatrix2x3(m00: a, m01: -b, tx: tx, m10: b, m11: a, ty: ty)
    }

    /// Warps a live camera CVPixelBuffer (supports both 32BGRA and BiPlanar YCbCr 420f/420v from ARKit!)
    /// into an IOSurface-backed 32BGRA CVPixelBuffer (`112x112` or `128x128`) ready for CoreML Neural Engine.
    public func warpCropToPixelBuffer(
        from sourceBuffer: CVPixelBuffer,
        forwardMatrix: AffineMatrix2x3,
        outputSize: Int,
        reusableOutput: CVPixelBuffer? = nil
    ) -> CVPixelBuffer? {
        let outBuf: CVPixelBuffer
        if let reusableOutput,
           CVPixelBufferGetWidth(reusableOutput) == outputSize,
           CVPixelBufferGetHeight(reusableOutput) == outputSize {
            outBuf = reusableOutput
        } else {
            var created: CVPixelBuffer?
            let attrs: [String: Any] = [
                kCVPixelBufferIOSurfacePropertiesKey as String: [:],
                kCVPixelBufferCGImageCompatibilityKey as String: true,
                kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
            ]
            let status = CVPixelBufferCreate(
                kCFAllocatorDefault,
                outputSize,
                outputSize,
                kCVPixelFormatType_32BGRA,
                attrs as CFDictionary,
                &created
            )
            guard status == kCVReturnSuccess, let created else { return nil }
            outBuf = created
        }

        let inv = forwardMatrix.inverted
        CVPixelBufferLockBaseAddress(sourceBuffer, .readOnly)
        CVPixelBufferLockBaseAddress(outBuf, [])
        defer {
            CVPixelBufferUnlockBaseAddress(outBuf, [])
            CVPixelBufferUnlockBaseAddress(sourceBuffer, .readOnly)
        }

        guard let dstBase = CVPixelBufferGetBaseAddress(outBuf)?.assumingMemoryBound(to: UInt8.self) else {
            return nil
        }
        let dstBPR = CVPixelBufferGetBytesPerRow(outBuf)
        let pixelFormat = CVPixelBufferGetPixelFormatType(sourceBuffer)

        if pixelFormat == kCVPixelFormatType_32BGRA {
            guard let srcBase = CVPixelBufferGetBaseAddress(sourceBuffer)?.assumingMemoryBound(to: UInt8.self) else {
                return nil
            }
            let srcW = CVPixelBufferGetWidth(sourceBuffer)
            let srcH = CVPixelBufferGetHeight(sourceBuffer)
            let srcBPR = CVPixelBufferGetBytesPerRow(sourceBuffer)

            warpBilinearBGRA(
                srcBase: srcBase, srcW: srcW, srcH: srcH, srcBPR: srcBPR,
                dstBase: dstBase, dstSize: outputSize, dstBPR: dstBPR,
                inv: inv
            )
            return outBuf
        } else if CVPixelBufferIsPlanar(sourceBuffer) && CVPixelBufferGetPlaneCount(sourceBuffer) >= 2 {
            // Direct zero-intermediate YCbCr 420f/420v (ARKit capturedImage) -> 32BGRA bilinear warp!
            guard let yBase = CVPixelBufferGetBaseAddressOfPlane(sourceBuffer, 0)?.assumingMemoryBound(to: UInt8.self),
                  let uvBase = CVPixelBufferGetBaseAddressOfPlane(sourceBuffer, 1)?.assumingMemoryBound(to: UInt8.self) else {
                return nil
            }
            let srcW = CVPixelBufferGetWidthOfPlane(sourceBuffer, 0)
            let srcH = CVPixelBufferGetHeightOfPlane(sourceBuffer, 0)
            let yBPR = CVPixelBufferGetBytesPerRowOfPlane(sourceBuffer, 0)
            let uvBPR = CVPixelBufferGetBytesPerRowOfPlane(sourceBuffer, 1)

            warpBilinearYCbCr420ToBGRA(
                yBase: yBase, uvBase: uvBase,
                srcW: srcW, srcH: srcH, yBPR: yBPR, uvBPR: uvBPR,
                dstBase: dstBase, dstSize: outputSize, dstBPR: dstBPR,
                inv: inv
            )
            return outBuf
        }

        return nil
    }

    /// Warps a static CGImage into a 32BGRA CVPixelBuffer (`112x112` for one-time ArcFace source embedding).
    public func warpCropCGImageToPixelBuffer(
        cgImage: CGImage,
        forwardMatrix: AffineMatrix2x3,
        outputSize: Int
    ) -> CVPixelBuffer? {
        let w = cgImage.width
        let h = cgImage.height
        guard w > 0, h > 0 else { return nil }

        var srcBGRA = [UInt8](repeating: 0, count: w * h * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        let ok = srcBGRA.withUnsafeMutableBytes { ptr -> Bool in
            guard let base = ptr.baseAddress,
                  let ctx = CGContext(
                    data: base, width: w, height: h,
                    bitsPerComponent: 8, bytesPerRow: w * 4,
                    space: colorSpace, bitmapInfo: bitmapInfo
                  ) else { return false }
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { return nil }

        var outBuf: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:]]
        guard CVPixelBufferCreate(
            kCFAllocatorDefault, outputSize, outputSize,
            kCVPixelFormatType_32BGRA, attrs as CFDictionary, &outBuf
        ) == kCVReturnSuccess, let dstBuffer = outBuf else {
            return nil
        }

        CVPixelBufferLockBaseAddress(dstBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(dstBuffer, []) }
        guard let dstBase = CVPixelBufferGetBaseAddress(dstBuffer)?.assumingMemoryBound(to: UInt8.self) else {
            return nil
        }
        let dstBPR = CVPixelBufferGetBytesPerRow(dstBuffer)
        let inv = forwardMatrix.inverted

        srcBGRA.withUnsafeBufferPointer { srcPtr in
            guard let base = srcPtr.baseAddress else { return }
            warpBilinearBGRA(
                srcBase: base, srcW: w, srcH: h, srcBPR: w * 4,
                dstBase: dstBase, dstSize: outputSize, dstBPR: dstBPR,
                inv: inv
            )
        }
        return dstBuffer
    }

    // MARK: - Fast Bilinear Kernels

    private func warpBilinearBGRA(
        srcBase: UnsafePointer<UInt8>, srcW: Int, srcH: Int, srcBPR: Int,
        dstBase: UnsafeMutablePointer<UInt8>, dstSize: Int, dstBPR: Int,
        inv: AffineMatrix2x3
    ) {
        let maxW = Float(srcW - 1)
        let maxH = Float(srcH - 1)

        for y in 0..<dstSize {
            let fy = Float(y)
            let dstRow = dstBase + y * dstBPR
            let rowXBase = inv.m01 * fy + inv.tx
            let rowYBase = inv.m11 * fy + inv.ty

            for x in 0..<dstSize {
                let fx = Float(x)
                let sx = inv.m00 * fx + rowXBase
                let sy = inv.m10 * fx + rowYBase
                let outPx = dstRow + x * 4

                if sx < 0 || sy < 0 || sx >= maxW || sy >= maxH {
                    outPx[0] = 0; outPx[1] = 0; outPx[2] = 0; outPx[3] = 255
                    continue
                }

                let x0 = Int(sx)
                let y0 = Int(sy)
                let wx = sx - Float(x0)
                let wy = sy - Float(y0)
                let w00 = (1 - wx) * (1 - wy)
                let w10 = wx * (1 - wy)
                let w01 = (1 - wx) * wy
                let w11 = wx * wy

                let p00 = srcBase + y0 * srcBPR + x0 * 4
                let p10 = p00 + 4
                let p01 = p00 + srcBPR
                let p11 = p01 + 4

                outPx[0] = UInt8(clamping: Int(Float(p00[0]) * w00 + Float(p10[0]) * w10 + Float(p01[0]) * w01 + Float(p11[0]) * w11))
                outPx[1] = UInt8(clamping: Int(Float(p00[1]) * w00 + Float(p10[1]) * w10 + Float(p01[1]) * w01 + Float(p11[1]) * w11))
                outPx[2] = UInt8(clamping: Int(Float(p00[2]) * w00 + Float(p10[2]) * w10 + Float(p01[2]) * w01 + Float(p11[2]) * w11))
                outPx[3] = 255
            }
        }
    }

    private func warpBilinearYCbCr420ToBGRA(
        yBase: UnsafePointer<UInt8>, uvBase: UnsafePointer<UInt8>,
        srcW: Int, srcH: Int, yBPR: Int, uvBPR: Int,
        dstBase: UnsafeMutablePointer<UInt8>, dstSize: Int, dstBPR: Int,
        inv: AffineMatrix2x3
    ) {
        let maxW = Float(srcW - 1)
        let maxH = Float(srcH - 1)
        let uvMaxW = max(0, (srcW / 2) - 1)
        let uvMaxH = max(0, (srcH / 2) - 1)

        for y in 0..<dstSize {
            let fy = Float(y)
            let dstRow = dstBase + y * dstBPR
            let rowXBase = inv.m01 * fy + inv.tx
            let rowYBase = inv.m11 * fy + inv.ty

            for x in 0..<dstSize {
                let fx = Float(x)
                let sx = inv.m00 * fx + rowXBase
                let sy = inv.m10 * fx + rowYBase
                let outPx = dstRow + x * 4

                if sx < 0 || sy < 0 || sx >= maxW || sy >= maxH {
                    outPx[0] = 0; outPx[1] = 0; outPx[2] = 0; outPx[3] = 255
                    continue
                }

                let x0 = Int(sx)
                let y0 = Int(sy)
                let wx = sx - Float(x0)
                let wy = sy - Float(y0)

                let yp00 = Float(yBase[y0 * yBPR + x0])
                let yp10 = Float(yBase[y0 * yBPR + x0 + 1])
                let yp01 = Float(yBase[(y0 + 1) * yBPR + x0])
                let yp11 = Float(yBase[(y0 + 1) * yBPR + x0 + 1])
                let lum = (yp00 * (1 - wx) + yp10 * wx) * (1 - wy) + (yp01 * (1 - wx) + yp11 * wx) * wy

                let uvX = min(uvMaxW, x0 >> 1)
                let uvY = min(uvMaxH, y0 >> 1)
                let uvOffset = uvY * uvBPR + uvX * 2
                let cb = Float(uvBase[uvOffset]) - 128.0
                let cr = Float(uvBase[uvOffset + 1]) - 128.0

                let r = lum + 1.402 * cr
                let g = lum - 0.344136 * cb - 0.714136 * cr
                let b = lum + 1.772 * cb

                outPx[0] = UInt8(clamping: Int(b))
                outPx[1] = UInt8(clamping: Int(g))
                outPx[2] = UInt8(clamping: Int(r))
                outPx[3] = 255
            }
        }
    }

    private func centroid(_ pts: [SIMD2<Float>]) -> SIMD2<Float> {
        guard !pts.isEmpty else { return .zero }
        var sum = SIMD2<Float>.zero
        for p in pts { sum += p }
        return sum / Float(pts.count)
    }
}

/// Stabilizes the 4 independent 2D similarity matrix parameters (a=m00, b=m10, tx, ty)
/// directly with One-Euro Filters to eliminate sub-pixel landmark shimmer during live 60 FPS rendering.
public final class UmeyamaMatrixStabilizer: @unchecked Sendable {
    private let lock = NSLock()
    private let filterA = OneEuroFilter1D(minCutoff: 1.8, beta: 0.45, dCutoff: 1.0)
    private let filterB = OneEuroFilter1D(minCutoff: 1.8, beta: 0.45, dCutoff: 1.0)
    private let filterTX = OneEuroFilter1D(minCutoff: 1.6, beta: 0.06, dCutoff: 1.0)
    private let filterTY = OneEuroFilter1D(minCutoff: 1.6, beta: 0.06, dCutoff: 1.0)

    public init() {}

    public func stabilize(_ m: AffineMatrix2x3, timestamp: TimeInterval) -> AffineMatrix2x3 {
        lock.lock()
        defer { lock.unlock() }
        let a = filterA.filter(value: m.m00, timestamp: timestamp)
        let b = filterB.filter(value: m.m10, timestamp: timestamp)
        let tx = filterTX.filter(value: m.tx, timestamp: timestamp)
        let ty = filterTY.filter(value: m.ty, timestamp: timestamp)
        return AffineMatrix2x3(m00: a, m01: -b, tx: tx, m10: b, m11: a, ty: ty)
    }

    public func reset() {
        lock.lock()
        filterA.reset()
        filterB.reset()
        filterTX.reset()
        filterTY.reset()
        lock.unlock()
    }
}
