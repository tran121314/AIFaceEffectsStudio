import SwiftUI
import MetalKit

/// Live MTKView preview wired directly to MetalRenderingEngine and StudioAppState.
public struct MetalCameraPreviewView: UIViewRepresentable {
    @ObservedObject public var appState: StudioAppState

    public init(appState: StudioAppState) {
        self.appState = appState
    }

    public func makeCoordinator() -> Coordinator {
        Coordinator(appState: appState)
    }

    public func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        view.device = appState.metalEngine?.device ?? MTLCreateSystemDefaultDevice()
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = false
        view.preferredFramesPerSecond = appState.targetFPS
        view.clearColor = MTLClearColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 1.0)
        view.delegate = context.coordinator
        return view
    }

    public func updateUIView(_ uiView: MTKView, context: Context) {
        uiView.preferredFramesPerSecond = appState.targetFPS
    }

    public final class Coordinator: NSObject, MTKViewDelegate {
        private let appState: StudioAppState

        init(appState: StudioAppState) {
            self.appState = appState
        }

        public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        public func draw(in view: MTKView) {
            guard let drawable = view.currentDrawable,
                  let rpd = view.currentRenderPassDescriptor else {
                return
            }
            let viewportSize = view.drawableSize

            Task { @MainActor [weak self] in
                guard let self,
                      let engine = self.appState.metalEngine,
                      let pixelBuffer = self.appState.latestPixelBuffer else {
                    return
                }

                let config = self.appState.effectConfig
                let faces = self.appState.latestTrackedFaces
                var customCG: CGImage?
                if config.avatarEffect == .customCharacterMask, let mask = config.activeCustomMask {
                    customCG = self.appState.customMaskImporter.loadMaskCGImage(for: mask)
                }

                engine.render(
                    pixelBuffer: pixelBuffer,
                    faces: faces,
                    configuration: config,
                    customMaskCGImage: customCG,
                    viewportSize: viewportSize,
                    to: drawable,
                    renderPassDescriptor: rpd
                ) { [weak self] renderMs, _ in
                    Task { @MainActor in
                        guard let self else { return }
                        self.appState.telemetry.renderTimeMs = renderMs
                        self.appState.telemetry.fps = self.appState.performanceMonitor.recordFrameRendered()
                    }
                }
            }
        }
    }
}
