#!/usr/bin/env python3
"""Verifies AI Face Effects Studio repository structure, required modules, Info.plist, and Swift/Metal files."""

import os
import plistlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DIRS = [
    "App", "UI", "Camera", "Vision", "FaceTracking", "HeadPose",
    "ExpressionTracking", "Avatar", "ARObjects", "Rendering", "Metal",
    "Effects", "Stylization", "Video", "Photo", "Audio", "ModelManager",
    "Storage", "Privacy", "Performance", "Tests/UnitTests", "Tests/UITests",
    "Documentation", "scripts"
]

REQUIRED_FILES = [
    "project.yml",
    "App/AIFaceEffectsStudioApp.swift",
    "App/DomainModels.swift",
    "App/StudioAppState.swift",
    "App/Resources/Info.plist",
    "App/Resources/AIFaceEffectsStudio.entitlements",
    "App/Resources/Models/model_manifest.json",
    "Camera/CameraManager.swift",
    "Camera/OrientationNormalizer.swift",
    "Camera/VideoFrameProcessor.swift",
    "Camera/CameraSessionCoordinator.swift",
    "FaceTracking/AdaptiveLandmarkStabilizer.swift",
    "FaceTracking/ARKitFaceTracker.swift",
    "FaceTracking/FaceTrackingCoordinator.swift",
    "Vision/VisionFaceTracker.swift",
    "HeadPose/HeadPoseEstimator.swift",
    "ExpressionTracking/ExpressionAnalyzer.swift",
    "Avatar/AvatarEffectCatalog.swift",
    "Avatar/FaceMeshBuilder.swift",
    "Avatar/CustomCharacterMaskImporter.swift",
    "ARObjects/ProceduralMaskTextureGenerator.swift",
    "Effects/OcclusionHandler.swift",
    "Stylization/AIStylizationEngine.swift",
    "Stylization/CoreMLComputeConfigurator.swift",
    "Metal/FaceEffectsShaders.metal",
    "Metal/MetalTexturePool.swift",
    "Rendering/MetalRenderingEngine.swift",
    "Photo/PhotoEffectsPipeline.swift",
    "Video/VideoProcessingPipeline.swift",
    "Audio/StudioAudioEngine.swift",
    "ModelManager/ModelManager.swift",
    "Storage/LocalStorageManager.swift",
    "Storage/DataLifecycleManager.swift",
    "Privacy/PrivacyManager.swift",
    "Performance/PerformanceMonitor.swift",
    "UI/MainTabView.swift",
    "UI/LiveStudioView.swift",
    "UI/PhotoVideoLabView.swift",
    "UI/AvatarStudioView.swift",
    "UI/SettingsView.swift",
    "UI/MetalCameraPreviewView.swift",
    "Tests/UnitTests/OrientationNormalizerTests.swift",
    "Tests/UnitTests/AdaptiveLandmarkStabilizerTests.swift",
    "Tests/UnitTests/AvatarAndPrivacyTests.swift",
    "Tests/UITests/AIFaceEffectsStudioUITests.swift",
    "Documentation/SOURCE_AUDIT.md",
]

REQUIRED_PLIST_KEYS = [
    "NSCameraUsageDescription",
    "NSPhotoLibraryUsageDescription",
    "NSPhotoLibraryAddUsageDescription",
    "NSMicrophoneUsageDescription",
]

def main() -> int:
    errors = []

    for rel in REQUIRED_DIRS:
        if not (ROOT / rel).is_dir():
            errors.append(f"Missing directory: {rel}")

    for rel in REQUIRED_FILES:
        p = ROOT / rel
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"Missing or empty file: {rel}")

    plist_path = ROOT / "App/Resources/Info.plist"
    if plist_path.is_file():
        with open(plist_path, "rb") as f:
            plist_data = plistlib.load(f)
        for key in REQUIRED_PLIST_KEYS:
            if not plist_data.get(key):
                errors.append(f"Missing Info.plist key: {key}")

    swift_files = list(ROOT.rglob("*.swift"))
    metal_files = list(ROOT.rglob("*.metal"))

    if errors:
        print("[FAIL] Project verification found errors:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"[PASS] Project structure verified: {len(swift_files)} Swift files, {len(metal_files)} Metal shaders, Info.plist valid.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
