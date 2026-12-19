import Foundation
import Metal

/// Reusable GPU Texture Pool preventing per-frame MTLTexture allocations
/// and supporting instant eviction on iOS memory warnings.
public final class MetalTexturePool: @unchecked Sendable {
    private struct TextureKey: Hashable {
        let width: Int
        let height: Int
        let pixelFormat: MTLPixelFormat
    }

    private let device: MTLDevice
    private let lock = NSLock()
    private var pool: [TextureKey: [MTLTexture]] = [:]
    private let maxTexturesPerKey: Int

    public init(device: MTLDevice, maxTexturesPerKey: Int = 3) {
        self.device = device
        self.maxTexturesPerKey = max(1, maxTexturesPerKey)
    }

    public func dequeue(
        width: Int,
        height: Int,
        pixelFormat: MTLPixelFormat = .bgra8Unorm,
        usage: MTLTextureUsage = [.shaderRead, .renderTarget]
    ) -> MTLTexture? {
        guard width > 0, height > 0 else { return nil }
        let key = TextureKey(width: width, height: height, pixelFormat: pixelFormat)

        lock.lock()
        if var bucket = pool[key], let reused = bucket.popLast() {
            pool[key] = bucket
            lock.unlock()
            return reused
        }
        lock.unlock()

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.usage = usage
        descriptor.storageMode = .private
        return device.makeTexture(descriptor: descriptor)
    }

    public func recycle(_ texture: MTLTexture) {
        let key = TextureKey(width: texture.width, height: texture.height, pixelFormat: texture.pixelFormat)
        lock.lock()
        var bucket = pool[key] ?? []
        if bucket.count < maxTexturesPerKey {
            bucket.append(texture)
            pool[key] = bucket
        }
        lock.unlock()
    }

    public func purgeAll() {
        lock.lock()
        pool.removeAll()
        lock.unlock()
    }
}
