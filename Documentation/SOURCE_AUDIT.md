# SOURCE CODE AUDIT — AI FACE EFFECTS STUDIO

## 1. Environment & Repository State
- **Audit Date:** 2026-12-19
- **Host OS:** Windows (PowerShell 5.1, Build 22621)
- **Workspace Status:** Clean greenfield project created at `C:\Users\Admin\.gemini\antigravity\scratch\AIFaceEffectsStudio`. No pre-existing Swift files, `.xcodeproj`, `Package.swift`, Core ML models, or Metal shaders were present in the workspace.
- **Local Toolchain Available:**
  - Python 3.13.8 (available for project verification, manifest hashing, license checks, and Xcode project generation/validation).
  - Xcode / Swift Compiler / `xcodebuild` / iOS Simulator / Physical iPhone: **NOT AVAILABLE** on this Windows host.
- **Build & Test Blocker Disclosure:**
  - Native compilation (`xcodebuild`), XCTest execution, Metal shader compilation (`xcrun metal`), and physical iPhone benchmarking require a macOS environment (Xcode 15/16+ on macOS 14/15+).
  - To ensure the project is genuinely buildable and testable, we will generate a complete, valid `AIFaceEffectsStudio.xcodeproj/project.pbxproj`, `project.yml` (XcodeGen spec), SwiftUI/AVFoundation/Vision/ARKit/Metal/CoreML sources, XCTest suites, Python verification scripts, and a GitHub Actions `macos-15` CI workflow to build, test, and archive/export IPA when signing credentials are provided.

## 2. Existing Modules & Reusability Assessment
| Category | Status | Notes |
|---|---|---|
| Existing Swift Sources | None (0 files) | Greenfield native iOS architecture required. |
| Xcode Project | None | Must generate complete `.xcodeproj` + `project.yml` with App, UnitTest, and UITest targets. |
| Package Dependencies | None | Zero third-party dependencies required; 100% Apple native frameworks (`SwiftUI`, `AVFoundation`, `Vision`, `ARKit`, `CoreML`, `Metal`, `MetalKit`, `CoreImage`, `Accelerate`, `Photos`, `PhotosUI`, `AVFAudio`). |
| Deployment Target | Planned: iOS 16.0+ | Balances modern SwiftUI (`PhotosPicker`, `NavigationStack`), Vision 3D/landmarks, ARKit Face Tracking, and CoreML `MLComputePlan` (guarded with `@available(iOS 17.4, *)`). |
| Info.plist & Privacy | None | Must configure `NSCameraUsageDescription`, `NSPhotoLibraryUsageDescription`, `NSPhotoLibraryAddUsageDescription`, `NSMicrophoneUsageDescription`, `UIRequiredDeviceCapabilities`. |
| Signing & Entitlements | None | Configure `CODE_SIGN_STYLE = Automatic` / manual override via env vars in `scripts/build_ipa.sh`. No certificates or private keys stored in repo. |
| Core ML Models | None | Implement strict `ModelManager` with SHA-256 verification, license registry, and built-in CoreImage/Metal procedural stylizers + optional verified `.mlpackage` slot. |
| Metal Shaders | None | Implement full `.metal` shader suite (Face Mesh, Neon Glow, Bloom, Cartoon/Cel Shading, Edge/Outline, Pixel Art, Digital Grid, Background Blur, Custom Character Mask Warping). |

## 3. Deprecated APIs & Compatibility Risks
- **Deprecated APIs Avoided:**
  - Do NOT use `UIImagePickerController` (use `PhotosUI.PhotosPicker` + `UniformTypeIdentifiers` file importer).
  - Do NOT use `AVCaptureVideoOrientation` directly where iOS 17 `videoRotationAngle` is preferred (guard cleanly with `#available(iOS 17.0, *)` fallback to `videoOrientation` for iOS 16).
  - Do NOT use `UIScreen.main.bounds` in SwiftUI layouts (use `GeometryReader`).
  - Do NOT assume TrueDepth / `ARFaceTrackingConfiguration.isSupported` on all devices (e.g., iPhone SE, rear camera mode). Always provide Vision `VNDetectFaceLandmarksRequest` fallback.
- **Hardware & Thermal Risks:**
  - TrueDepth ARKit Face Tracking only works on front camera on TrueDepth-equipped devices. Rear camera always falls back to Vision.
  - High-resolution camera frames (4K) + Metal post-processing + CoreML can trigger `.serious` / `.critical` thermal states; adaptive resolution and frame dropping are mandatory.
  - `CVMetalTextureCache` must be flushed on memory warnings and never allocate per-frame `MTLTexture` objects outside a `MetalTexturePool`.

## 4. Core Data Structures & Unified Coordinate System
- **Canonical Normalized Coordinate Space (`NormalizedFaceSpace`):**
  - Origin: Top-Left `(0.0, 0.0)` to Bottom-Right `(1.0, 1.0)` in portrait-up display space.
  - Front camera mirroring is normalized at the `OrientationNormalizer` layer so Camera Preview, Vision Landmarks (converted from Vision's bottom-left origin), ARKit 2D projections, 3D Face Mesh, and Metal Shaders all share one consistent coordinate system.
- **Core Pipeline Models:**
  - `VideoFramePacket`: `CVPixelBuffer`, `CMTime` presentation timestamp, `CameraPosition`, `DeviceOrientation`, `isMirrored`.
  - `FaceTrackingResult`: `faceID`, `boundingBox`, `landmarks` (normalized 2D points), `headPose` (yaw, pitch, roll, translation), `expressions` (blink L/R, jawOpen, smile, browInnerUp, headTilt), `meshVertices`/`meshUVs` (ARKit 1220-vertex or Vision 65-point synthetic mesh), `trackingSource` (`.arkit` vs `.visionFallback`), `confidence`.
  - `AvatarEffectPreset`: 10 built-in fictional presets + Custom Character Image Mask (`CustomCharacterMaskAsset`) that maps user-imported fictional character graphics onto the tracked face mesh with real-time expression deformation.

## 5. Frame Processing Flow
```
[AVCaptureVideoDataOutput / ARSession] (Camera Queue)
        │ (drop oldest if busy; max inflight = 2)
        ▼
[OrientationNormalizer] -> Unified Top-Left [0..1] Space
        │
        ▼
[FaceTrackingCoordinator] (Tracking Queue)
   ├─ TrueDepth Front -> ARKitFaceTracker (52 BlendShapes + 3D Mesh)
   └─ Fallback / Rear -> VisionFaceTracker (76-pt Landmarks + HeadPose + Heuristic Expressions)
        │
        ▼
[AdaptiveLandmarkStabilizer] (One-Euro Filter per landmark + pose + expression)
        │
        ▼
[AIStylizationEngine] (AI Queue, optional CoreML / Metal NPR)
        │
        ▼
[MetalRenderingEngine] (Metal Queue, CVMetalTextureCache + TexturePool)
   ├─ 3D Avatar / Custom Character Mask Mesh Pass (with Expression Deformation)
   ├─ Depth / Hand-Hair Occlusion Safe Pass
   └─ Post-FX Pass (Neon Glow, Bloom, Cartoon Outline, Color Grading, Particle)
        │
        ▼
[MTKView Preview / Photo Capture / AVAssetWriter Video Export]
```

## 6. Phased Implementation Plan
- **Phase 1:** Native iOS modular folder structure (`App/`, `UI/`, `Camera/`, `Vision/`, `FaceTracking/`, `HeadPose/`, `ExpressionTracking/`, `Avatar/`, `ARObjects/`, `Rendering/`, `Metal/`, `Effects/`, `Stylization/`, `Video/`, `Photo/`, `Audio/`, `ModelManager/`, `Storage/`, `Privacy/`, `Performance/`, `Tests/`).
- **Phase 2:** `CameraManager`, `OrientationNormalizer`, `VideoFrameProcessor`, `CameraSessionCoordinator` + orientation/front-back unit tests.
- **Phase 3:** `FaceTrackingCoordinator`, `ARKitFaceTracker`, `VisionFaceTracker`, `HeadPoseEstimator`, `ExpressionAnalyzer`.
- **Phase 4:** `AdaptiveLandmarkStabilizer` (One-Euro Filter) + motion/blink/tracking-loss unit tests.
- **Phase 5:** 3D Avatar & Face Effects Engine (10 fictional presets + Custom Character Graphic Auto-Face-Mapper with landmark alignment & expression warping + safe occlusion).
- **Phase 6:** AI Stylization Engine (CoreML `MLComputePlan` integration + verified manifest + Metal NPR stylizers).
- **Phase 7:** Metal Rendering Engine (`.metal` shaders, `MetalTexturePool`, `CVMetalTextureCache`, command buffer recovery).
- **Phase 8 & 9:** Photo Mode (Photos/Files import, crop/rotate, AI GENERATED EFFECT watermark, non-destructive export) & Video Mode (`AVAssetReader` -> offline temporal smoothing -> `AVAssetWriter` with audio sync, progress, cancel).
- **Phase 10:** Audio Engine (`AVAudioEngine` SFX, mute toggle, passthrough audio export).
- **Phase 11 & 12:** `ModelManager` (SHA-256, license, safe import) & `PrivacyManager`, `LocalStorageManager`, `DataLifecycleManager`.
- **Phase 13 & 14:** SwiftUI Dark Pro Studio (4 functional tabs: Live Studio, Photo & Video Lab, Avatar Studio with Custom Character Import, Settings) & Performance/Thermal/Memory adaptive controller.
- **Phase 15–17:** Unit/UI Tests, Xcode `.xcodeproj` + `project.yml`, build/verify scripts, GitHub Actions macOS CI, and `Documentation/FINAL_REPORT.md`.
