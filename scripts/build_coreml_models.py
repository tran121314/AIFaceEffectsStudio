#!/usr/bin/env python3
"""
Downloads open-source InsightFace w600k_r50 (ArcFace) and inswapper_128_fp16 ONNX models,
converts them via PyTorch JIT trace to Apple Native CoreML FP16 MLPrograms (.mlpackage),
numerically cross-validates CoreML predictions against PyTorch reference outputs,
and compiles them with `xcrun coremlcompiler compile` into `.mlmodelc` bundles for iOS ANE.
"""

import os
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
INSWAPPER_URL = "https://huggingface.co/nguyenhoanghuy/inswapper_128_fp16/resolve/main/inswapper_128_fp16.onnx"


def download_file(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"[INFO] Using cached {dest.name} ({dest.stat().st_size} bytes)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading {url} -> {dest} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "AIFaceEffectsStudio-CI/2.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f, length=4 * 1024 * 1024)
    print(f"[INFO] Downloaded {dest.name} ({dest.stat().st_size} bytes)")


def upcast_fp16_onnx_to_fp32(onnx_model):
    import numpy as np
    from onnx import TensorProto, numpy_helper

    for i in range(len(onnx_model.graph.initializer)):
        init = onnx_model.graph.initializer[i]
        if init.data_type == TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32)
            onnx_model.graph.initializer[i].CopyFrom(numpy_helper.from_array(arr, name=init.name))

    for node in onnx_model.graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                    attr.i = TensorProto.FLOAT
        elif node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT16:
                    arr = numpy_helper.to_array(attr.t).astype(np.float32)
                    attr.t.CopyFrom(numpy_helper.from_array(arr, name=attr.t.name))

    all_vis = (
        list(onnx_model.graph.value_info)
        + list(onnx_model.graph.input)
        + list(onnx_model.graph.output)
    )
    for vi in all_vis:
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT

    used_inputs = {inp for n in onnx_model.graph.node for inp in n.input}
    kept = [init for init in onnx_model.graph.initializer if init.name in used_inputs]
    del onnx_model.graph.initializer[:]
    onnx_model.graph.initializer.extend(kept)
    return onnx_model


def main() -> int:
    arc_compiled = COMPILED_DIR / "ArcFaceLatent.mlmodelc"
    insw_compiled = COMPILED_DIR / "InSwapper128.mlmodelc"

    if arc_compiled.is_dir() and insw_compiled.is_dir():
        print("[CACHE HIT] Pre-compiled CoreML ANE models found in build/CompiledModels.")
        return 0

    import coremltools as ct
    import numpy as np
    import onnx
    import torch
    from onnx import numpy_helper
    from onnx2torch import convert
    from PIL import Image

    COMPILED_DIR.mkdir(parents=True, exist_ok=True)
    arc_onnx_path = ONNX_CACHE_DIR / "w600k_r50.onnx"
    insw_onnx_path = ONNX_CACHE_DIR / "inswapper_128_fp16.onnx"

    download_file(ARCFACE_URL, arc_onnx_path)
    download_file(INSWAPPER_URL, insw_onnx_path)

    print("[1/4] Loading InSwapper ONNX & extracting 512x512 emap matrix...")
    insw_onnx = onnx.load(str(insw_onnx_path))
    emap_np = numpy_helper.to_array(insw_onnx.graph.initializer[-1]).astype(np.float32)
    if emap_np.shape != (512, 512):
        raise RuntimeError(f"Unexpected emap shape: {emap_np.shape}")
    insw_onnx = upcast_fp16_onnx_to_fp32(insw_onnx)

    print("[2/4] Tracing & converting ArcFaceLatent (w600k_r50 + emap) -> CoreML FP16...")
    arc_onnx = onnx.load(str(arc_onnx_path))
    for dim in arc_onnx.graph.input[0].type.tensor_type.shape.dim:
        if dim.dim_param:
            dim.ClearField("dim_param")
            dim.dim_value = 1

    arc_backbone = convert(arc_onnx).eval()

    class ArcFaceLatentModule(torch.nn.Module):
        def __init__(self, backbone, emap):
            super().__init__()
            self.backbone = backbone
            self.register_buffer("emap", torch.from_numpy(emap))

        def forward(self, faceImage):
            v = self.backbone(faceImage)
            v = v / torch.clamp(torch.norm(v, p=2, dim=1, keepdim=True), min=1e-6)
            lat = torch.matmul(v, self.emap)
            lat = lat / torch.clamp(torch.norm(lat, p=2, dim=1, keepdim=True), min=1e-6)
            return lat

    arc_module = ArcFaceLatentModule(arc_backbone, emap_np).eval()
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

    # Numerical cross-validation against PyTorch reference
    pil_112 = Image.fromarray(test_rgb_112, mode="RGB")
    cm_arc_out = arc_mlmodel.predict({"faceImage": pil_112})["latent"]
    cos_sim = float(np.dot(ref_latent.ravel(), cm_arc_out.ravel()) / (
        np.linalg.norm(ref_latent) * np.linalg.norm(cm_arc_out) + 1e-8
    ))
    print(f"      ArcFaceLatent CoreML vs PyTorch cosine similarity: {cos_sim:.6f}")
    if cos_sim < 0.995:
        raise RuntimeError(f"ArcFaceLatent numerical check failed: cos_sim={cos_sim}")

    arc_pkg_path = BUILD_DIR / "ArcFaceLatent.mlpackage"
    if arc_pkg_path.exists():
        shutil.rmtree(arc_pkg_path)
    arc_mlmodel.save(str(arc_pkg_path))

    print("[3/4] Tracing & converting InSwapper128 -> CoreML Mixed-Precision (FP16 Conv/Linear + FP32 AdaIN/Norm/Resize)...")
    insw_backbone = convert(insw_onnx).eval()

    class InSwapper128Module(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, targetFace, sourceLatent):
            out = self.net(targetFace, sourceLatent)
            return torch.clamp(out, 0.0, 1.0)

    insw_module = InSwapper128Module(insw_backbone).eval()
    test_rgb_128 = np.random.RandomState(99).randint(30, 225, size=(128, 128, 3), dtype=np.uint8)
    test_tensor_128 = torch.from_numpy(test_rgb_128.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
    ref_latent_t = torch.from_numpy(ref_latent.astype(np.float32))

    with torch.no_grad():
        traced_insw = torch.jit.trace(insw_module, (test_tensor_128, ref_latent_t))
        ref_swapped = traced_insw(test_tensor_128, ref_latent_t).numpy()

    # Profiling proved InSwapper's AdaIN/InstanceNorm variance (x - mean)^2 reaches ~1,948,891
    # which overflows FP16 (max 65,504) into +INF -> MAE=0.1626.
    # Keep heavy conv/linear layers in FP16 for ANE speed & small size (~268 MB),
    # while keeping normalization/reduction/math/resize ops in exact FP32.
    insw_pipeline = ct.PassPipeline.DEFAULT
    fp32_protected_ops = ",".join([
        "mul", "sub", "add", "reduce_mean", "sqrt", "rsqrt",
        "real_div", "div", "pow", "square",
        "resize_bilinear", "upsample_bilinear",
        "instance_norm", "layer_norm",
    ])
    insw_pipeline.set_options(
        "common::add_fp16_cast",
        {"skip_ops_by_type": fp32_protected_ops},
    )

    insw_mlmodel = ct.convert(
        traced_insw,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        pass_pipeline=insw_pipeline,
        minimum_deployment_target=ct.target.iOS16,
        inputs=[
            ct.ImageType(
                name="targetFace",
                shape=(1, 3, 128, 128),
                scale=1.0 / 255.0,
                bias=[0.0, 0.0, 0.0],
                color_layout=ct.colorlayout.RGB,
            ),
            ct.TensorType(name="sourceLatent", shape=(1, 512), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="swappedFace", dtype=np.float32)],
    )

    pil_128 = Image.fromarray(test_rgb_128, mode="RGB")
    cm_insw_out = insw_mlmodel.predict({
        "targetFace": pil_128,
        "sourceLatent": ref_latent.astype(np.float32),
    })["swappedFace"]
    abs_diff = np.abs(ref_swapped - cm_insw_out)
    mae = float(np.mean(abs_diff))
    max_diff = float(np.max(abs_diff))
    print(f"      PyTorch ref min/max/mean: {ref_swapped.min():.4f} / {ref_swapped.max():.4f} / {ref_swapped.mean():.4f}")
    print(f"      CoreML  out min/max/mean: {cm_insw_out.min():.4f} / {cm_insw_out.max():.4f} / {cm_insw_out.mean():.4f}")
    print(f"      InSwapper128 CoreML vs PyTorch MAE: {mae:.6f}, MaxDiff: {max_diff:.6f}")

    # Safety fallback: if any residual FP16 activation still diverges, retry full FP32
    if not np.isfinite(mae) or mae > 0.025:
        print(f"      [WARN] Mixed-precision MAE={mae:.6f} > 0.025; retrying full FP32 conversion...")
        insw_mlmodel = ct.convert(
            traced_insw,
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT32,
            minimum_deployment_target=ct.target.iOS16,
            inputs=[
                ct.ImageType(
                    name="targetFace",
                    shape=(1, 3, 128, 128),
                    scale=1.0 / 255.0,
                    bias=[0.0, 0.0, 0.0],
                    color_layout=ct.colorlayout.RGB,
                ),
                ct.TensorType(name="sourceLatent", shape=(1, 512), dtype=np.float32),
            ],
            outputs=[ct.TensorType(name="swappedFace", dtype=np.float32)],
        )
        cm_insw_out = insw_mlmodel.predict({
            "targetFace": pil_128,
            "sourceLatent": ref_latent.astype(np.float32),
        })["swappedFace"]
        abs_diff = np.abs(ref_swapped - cm_insw_out)
        mae = float(np.mean(abs_diff))
        max_diff = float(np.max(abs_diff))
        print(f"      [FP32] InSwapper128 CoreML vs PyTorch MAE: {mae:.6f}, MaxDiff: {max_diff:.6f}")

    if not np.isfinite(mae) or mae > 0.025:
        raise RuntimeError(f"InSwapper128 numerical check failed: MAE={mae}")

    insw_pkg_path = BUILD_DIR / "InSwapper128.mlpackage"
    if insw_pkg_path.exists():
        shutil.rmtree(insw_pkg_path)
    insw_mlmodel.save(str(insw_pkg_path))

    print("[4/4] Compiling .mlpackage -> .mlmodelc via xcrun coremlcompiler...")
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(arc_pkg_path), str(COMPILED_DIR)], check=True)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(insw_pkg_path), str(COMPILED_DIR)], check=True)

    if not arc_compiled.is_dir() or not insw_compiled.is_dir():
        raise RuntimeError("Compiled .mlmodelc bundles were not created.")

    print("[SUCCESS] Verified & compiled ArcFaceLatent.mlmodelc and InSwapper128.mlmodelc!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
