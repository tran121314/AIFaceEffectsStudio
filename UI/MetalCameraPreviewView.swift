import SwiftUI
import MetalKit

/// 60 FPS Zero-MainActor-Stall MTKView preview reading snapshots directly from `RealtimeRenderBridge`.
public struct MetalCameraPreviewView: UIViewRepresentable {
    public let metalEngine: MetalRenderingEngine?
    public let renderBridge: RealtimeRenderBridge
    public let preferredFPS: Int

    public init(appState: StudioAppState) {
        self.metalEngine = appState.metalEngine
        self.renderBridge = appState.renderBridge
        self.preferredFPS = appState.targetFPS
    }

    public func makeCoordinator() -> Coordinator {
        Coordinator(metalEngine: metalEngine, renderBridge: renderBridge)
    }

    public func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        view.device = metalEngine?.device ?? MTLCreateSystemDefaultDevice()
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = false
        view.preferredFramesPerSecond = preferredFPS
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        view.clearColor = MTLClearColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 1.0)
        view.delegate = context.coordinator
        return view
    }

    public func updateUIView(_ uiView: MTKView, context: Context) {
        if uiView.preferredFramesPerSecond != preferredFPS {
            uiView.preferredFramesPerSecond = preferredFPS
        }
    }

    public final class Coordinator: NSObject, MTKViewDelegate {
        private let metalEngine: MetalRenderingEngine?
        private let renderBridge: RealtimeRenderBridge

        init(metalEngine: MetalRenderingEngine?, renderBridge: RealtimeRenderBridge) {
            self.metalEngine = metalEngine
            self.renderBridge = renderBridge
        }

        public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        public func draw(in view: MTKView) {
            guard let engine = metalEngine,
                  let drawable = view.currentDrawable,
                  let rpd = view.currentRenderPassDescriptor else {
                return
            }

            let snapshot = renderBridge.snapshot()
            guard snapshot.pixelBuffer != nil else {
                // Present a steady cleared dark frame before first camera buffer arrives (prevents swapchain strobe/flicker)
                if let queue = engine.commandQueue.makeCommandBuffer(),
                   let encoder = queue.makeRenderCommandEncoder(descriptor: rpd) {
                    encoder.endEncoding()
                    queue.present(drawable)
                    queue.commit()
                }
                return
            }

            let bridge = renderBridge
            engine.renderLiveSnapshot(
                snapshot,
                viewportSize: view.drawableSize,
                to: drawable,
                renderPassDescriptor: rpd
            ) { renderMs, _ in
                bridge.recordRenderCompleted(durationMs: renderMs)
            }
        }
    }
}
