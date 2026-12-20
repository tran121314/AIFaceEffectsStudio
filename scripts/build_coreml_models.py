#!/usr/bin/env python3
"""
Builds Native Apple CoreML FP16 GPU/ANE models for iOS 16+:
1. `ArcFaceEmbedder.mlmodelc`: InsightFace `w600k_r50.onnx` -> L2-normalized [1, 512] embedding.
2. `HyperSwap256.mlmodelc`: FaceFusion `hyperswap_1a_256.onnx` (native 256x256 FP16, 25.3 GFLOPs,
   4x pixel density vs InSwapper-128, zero Pad(reflect) nodes, built-in neural occlusion mask).
   Outputs `swappedRGBA` [1, 4, 256, 256] where RGB = swapped face [0, 1] and A = neural mask [0, 1].
"""

import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
ONNX_CACHE_DIR = BUILD_DIR / "onnx_cache"
COMPILED_DIR = BUILD_DIR / "CompiledModels"

ARCFACE_URL = "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx"
HYPERSWAP_URL = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1a_256.onnx"


def download_file(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"[INFO] Using cached {dest.name} ({dest.stat().st_size} bytes)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading {url} -> {dest} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "AIFaceEffectsStudio-CI/4.0"})
    with urllib.request.urlopen(req, timeout=240) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f, length=4 * 1024 * 1024)
    print(f"[INFO] Downloaded {dest.name} ({dest.stat().st_size} bytes)")


def upcast_fp16_onnx_to_fp32(model):
    import numpy as np
    from onnx import TensorProto, numpy_helper

    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(arr, name=init.name))

    for tlist in (model.graph.input, model.graph.output, model.graph.value_info):
        for vi in tlist:
            if vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
                vi.type.tensor_type.elem_type = TensorProto.FLOAT

    for n in model.graph.node:
        if n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to" and a.i == TensorProto.FLOAT16:
                    a.i = TensorProto.FLOAT
        elif n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value" and a.t.data_type == TensorProto.FLOAT16:
                    arr = numpy_helper.to_array(a.t).astype(np.float32)
                    a.t.CopyFrom(numpy_helper.from_array(arr))
    return model


def main() -> int:
    arc_compiled = COMPILED_DIR / "ArcFaceEmbedder.mlmodelc"
    hs_compiled = COMPILED_DIR / "HyperSwap256.mlmodelc"

    if arc_compiled.is_dir() and hs_compiled.is_dir():
        print("[CACHE HIT] Pre-compiled CoreML models found in build/CompiledModels.")
        return 0

    import coremltools as ct
    import numpy as np
    import onnx
    import torch
    import torch.nn as nn
    from onnx2torch import convert
    from PIL import Image

    COMPILED_DIR.mkdir(parents=True, exist_ok=True)
    arc_onnx_path = ONNX_CACHE_DIR / "w600k_r50.onnx"
    hs_onnx_path = ONNX_CACHE_DIR / "hyperswap_1a_256.onnx"

    download_file(ARCFACE_URL, arc_onnx_path)
    download_file(HYPERSWAP_URL, hs_onnx_path)

    print("[1/4] Converting ArcFaceEmbedder (w600k_r50 L2-norm) -> CoreML FP16...")
    arc_onnx = onnx.load(str(arc_onnx_path))
    for dim in arc_onnx.graph.input[0].type.tensor_type.shape.dim:
        if dim.dim_param:
            dim.ClearField("dim_param")
            dim.dim_value = 1

    arc_backbone = convert(arc_onnx).eval()

    class ArcFaceEmbedderModule(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, faceImage: torch.Tensor) -> torch.Tensor:
            v = self.backbone(faceImage)
            return v / torch.clamp(torch.norm(v, p=2, dim=1, keepdim=True), min=1e-6)

    arc_module = ArcFaceEmbedderModule(arc_backbone).eval()
    test_rgb_112 = np.random.RandomState(42).randint(20, 235, size=(112, 112, 3), dtype=np.uint8)
    test_tensor_112 = torch.from_numpy((test_rgb_112.astype(np.float32).transpose(2, 0, 1)[None]) / 127.5 - 1.0)

    with torch.no_grad():
        traced_arc = torch.jit.trace(arc_module, test_tensor_112)
        ref_latent = traced_arc(test_tensor_112).numpy()

    arc_mlmodel = ct.convert(
        traced_arc,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS16,
        inputs=[
            ct.ImageType(
                name="faceImage",
                shape=(1, 3, 112, 112),
                scale=1.0 / 127.5,
                bias=[-1.0, -1.0, -1.0],
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=[ct.TensorType(name="latent", dtype=np.float32)],
    )

    pil_112 = Image.fromarray(test_rgb_112, mode="RGB")
    cm_arc_out = arc_mlmodel.predict({"faceImage": pil_112})["latent"]
    cos_sim = float(np.dot(ref_latent.ravel(), cm_arc_out.ravel()) / (
        np.linalg.norm(ref_latent) * np.linalg.norm(cm_arc_out) + 1e-8
    ))
    print(f"      ArcFaceEmbedder CoreML vs PyTorch cosine similarity: {cos_sim:.6f}")
    if cos_sim < 0.995:
        raise RuntimeError(f"ArcFaceEmbedder numerical check failed: cos_sim={cos_sim}")

    arc_pkg_path = BUILD_DIR / "ArcFaceEmbedder.mlpackage"
    if arc_pkg_path.exists():
        shutil.rmtree(arc_pkg_path)
    arc_mlmodel.save(str(arc_pkg_path))

    print("[2/4] Loading HyperSwap-1A-256 ONNX & converting to CoreML FP16 (256x256 RGB + Neural Mask)...")
    hs_onnx = upcast_fp16_onnx_to_fp32(onnx.load(str(hs_onnx_path)))
    hs_backbone = convert(hs_onnx).eval()

    class HyperSwap256Module(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, targetFace: torch.Tensor, sourceLatent: torch.Tensor) -> torch.Tensor:
            out_img, out_mask = self.net(sourceLatent, targetFace)
            rgb01 = torch.clamp(out_img * 0.5 + 0.5, 0.0, 1.0)
            mask01 = torch.clamp(out_mask, 0.0, 1.0)
            return torch.cat([rgb01, mask01], dim=1)

    hs_module = HyperSwap256Module(hs_backbone).eval()

    yy, xx = np.linspace(-1.0, 1.0, 256, dtype=np.float32)[:, None], np.linspace(-1.0, 1.0, 256, dtype=np.float32)[None, :]
    radial = np.clip(1.0 - 0.55 * (xx * xx + yy * yy), 0.15, 0.95)
    test_rgb_256 = np.stack([
        np.clip(radial * 215.0 + 18.0 * np.cos(xx * 5.0), 10, 245),
        np.clip(radial * 175.0 + 15.0 * np.sin(yy * 5.0), 10, 245),
        np.clip(radial * 150.0 + 12.0 * np.cos((xx + yy) * 4.0), 10, 245),
    ], axis=-1).astype(np.uint8)
    test_tensor_256 = torch.from_numpy((test_rgb_256.astype(np.float32).transpose(2, 0, 1)[None]) / 127.5 - 1.0)
    ref_latent_2d = torch.from_numpy(ref_latent.astype(np.float32).reshape(1, 512))

    with torch.no_grad():
        ref_rgba = hs_module(test_tensor_256, ref_latent_2d).numpy()
        traced_hs = torch.jit.trace(hs_module, (test_tensor_256, ref_latent_2d))

    hs_mlmodel = ct.convert(
        traced_hs,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS16,
        inputs=[
            ct.ImageType(
                name="targetFace",
                shape=(1, 3, 256, 256),
                scale=1.0 / 127.5,
                bias=[-1.0, -1.0, -1.0],
                color_layout=ct.colorlayout.RGB,
            ),
            ct.TensorType(name="sourceLatent", shape=(1, 512), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="swappedRGBA", dtype=np.float32)],
    )

    print("[3/4] Cross-validating HyperSwap256 CoreML FP16 vs PyTorch reference...")
    pil_256 = Image.fromarray(test_rgb_256, mode="RGB")
    cm_hs_out = hs_mlmodel.predict({
        "targetFace": pil_256,
        "sourceLatent": ref_latent.astype(np.float32).reshape(1, 512),
    })["swappedRGBA"]

    mae = float(np.mean(np.abs(ref_rgba - cm_hs_out)))
    hs_cos = float(np.dot(ref_rgba.ravel(), cm_hs_out.ravel()) / (
        np.linalg.norm(ref_rgba) * np.linalg.norm(cm_hs_out) + 1e-8
    ))
    print(f"      HyperSwap256 CoreML FP16 MAE: {mae:.6f}, CosineSim: {hs_cos:.6f}")
    if not np.isfinite(mae) or mae > 0.035 or hs_cos < 0.992:
        raise RuntimeError(f"HyperSwap256 numerical check failed: MAE={mae}, cos={hs_cos}")

    hs_pkg_path = BUILD_DIR / "HyperSwap256.mlpackage"
    if hs_pkg_path.exists():
        shutil.rmtree(hs_pkg_path)
    hs_mlmodel.save(str(hs_pkg_path))

    print("[4/4] Compiling .mlpackage -> .mlmodelc via xcrun coremlcompiler...")
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(arc_pkg_path), str(COMPILED_DIR)], check=True)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(hs_pkg_path), str(COMPILED_DIR)], check=True)

    if not arc_compiled.is_dir() or not hs_compiled.is_dir():
        raise RuntimeError("Compiled .mlmodelc bundles were not created.")

    print("[SUCCESS] Compiled CoreML FP16 ArcFaceEmbedder.mlmodelc and HyperSwap256.mlmodelc!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
