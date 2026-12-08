"""Model-only FP32 benchmark and arithmetic counts on the study workstation."""
import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

MODELS = ("resnet50_bce", "resnet50_asl", "msf_bce", "mlgcn_resnet50_bce",
          "ml_decoder_resnet50_bce", "unified_graph_prior_only_bce", "priorbridge_v2_static_anchor_bce")


def profile_complexity(model, sample_input) -> dict[str, Any]:
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    info: dict[str, Any] = {
        "conventions": {
            "pytorch_flop_counter": "Counts FLOPs (2 * MACs) for conv, mm, bmm, addmm, scaled_dot_product_attention; does NOT include elementwise/norm/pooling ops (BN, ReLU, GELU, LayerNorm, tanh, clamp, adaptive_avg_pool, RowNorm).",
            "fvcore": "Counts MACs (1 MAC = 1 multiply-accumulate = 2 FLOPs); explicitly lists unsupported/uncounted ops in fvcore_unsupported_ops.",
            "thop": "Counts MACs via forward hooks on registered PyTorch modules; custom bmm/LayerNorm/GELU/MultiheadAttention may be partially uncounted.",
        }
    }
    # 1. PyTorch FlopCounterMode (use requires_grad_(False) on a copy under torch.no_grad()
    # to avoid ModuleTracker autograd hook issue when nn.Parameter is passed as submodule arg)
    import copy

    m_fcm = copy.deepcopy(model)
    for p in m_fcm.parameters():
        p.requires_grad_(False)
    m_fcm.eval()
    with torch.no_grad():
        with FlopCounterMode(display=False) as fcm:
            _ = m_fcm(sample_input)
        tot_flops = int(fcm.get_total_flops())
        by_op: dict[str, int] = {}
        for op, val in fcm.get_flop_counts().get("Global", {}).items():
            by_op[str(op)] = int(val)
    info["pytorch_flops"] = tot_flops
    info["pytorch_macs_derived"] = tot_flops / 2.0
    info["pytorch_op_breakdown"] = by_op

    # 2. fvcore FlopCountAnalysis
    try:
        from fvcore.nn import FlopCountAnalysis  # type: ignore

        with torch.no_grad():
            fca = FlopCountAnalysis(m_fcm, sample_input)
            fca.unsupported_ops_warnings(False)
            fca.uncalled_modules_warnings(False)
            info["fvcore_macs"] = int(fca.total())
            info["fvcore_flops_derived"] = int(fca.total()) * 2
            info["fvcore_by_operator"] = {str(k): int(v) for k, v in fca.by_operator().items()}
            info["fvcore_unsupported_ops"] = {str(k): int(v) for k, v in fca.unsupported_ops().items()}
    except Exception as e:
        info["fvcore_error"] = str(e)

    # 3. thop profile (on a clean copy without leaving hooks)
    try:
        from thop import profile as thop_profile  # type: ignore

        m_copy = copy.deepcopy(m_fcm)
        with torch.no_grad():
            macs, params = thop_profile(m_copy, inputs=(sample_input,), verbose=False)
        info["thop_macs"] = float(macs)
        info["thop_flops_derived"] = float(macs) * 2.0
        info["thop_params_reported"] = float(params)
        del m_copy
    except Exception as e:
        info["thop_error"] = str(e)

    # 4. Relation-head dedicated FLOPs (if unified_graph present)
    if getattr(m_fcm, "unified_graph", None) is not None:
        pr = model.unified_graph.parameter_report()
        z_dummy = torch.randn((1, 768), device=sample_input.device, dtype=torch.float32)
        with torch.no_grad():
            with FlopCounterMode(display=False) as fcm_head:
                _ = m_fcm.unified_graph(z_dummy)
            head_flops = int(fcm_head.get_total_flops())
            head_ops: dict[str, int] = {}
            for op, val in fcm_head.get_flop_counts().get("Global", {}).items():
                head_ops[str(op)] = int(val)
        info["unified_graph_head_audit"] = {
            "head_pytorch_flops_b1": head_flops,
            "head_pytorch_macs_b1": head_flops / 2.0,
            "head_pytorch_op_breakdown": head_ops,
            "parameter_report_relation_specific_params": pr.relation_specific,
            "parameter_report_computable_flops": pr.flops_per_sample_computable,
            "uncounted_elementwise_ops_in_head": [
                "tanh (hidden & dynamic_delta & alpha)",
                "clamp (score clipping [-10, 10])",
                "diag_embed / diagonal zeroing",
                "ReLU & row-sum normalization",
                "LayerNorm(256)",
                "GELU",
            ],
        }
    del m_fcm
    return info


def time_model_only(model, batch_size: int, device, warmup: int, repeats: int) -> dict[str, Any]:
    import torch

    x = torch.randn((batch_size, 3, 224, 224), dtype=torch.float32, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize(device)
        cuda_ms = []
        wall_ms = []
        for _ in range(repeats):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            ev0.record()
            _ = model(x)
            ev1.record()
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            cuda_ms.append(float(ev0.elapsed_time(ev1)))
            wall_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(cuda_ms, dtype=np.float64)
    warr = np.asarray(wall_ms, dtype=np.float64)
    p25, p50, p75, p90, p95, p99 = np.percentile(arr, [25, 50, 75, 90, 95, 99])
    med_batch_ms = float(p50)
    mean_batch_ms = float(arr.mean())
    return {
        "batch_size": batch_size,
        "cuda_batch_ms_mean": round(mean_batch_ms, 4),
        "cuda_batch_ms_sd": round(float(arr.std(ddof=1)), 4),
        "cuda_batch_ms_p50": round(med_batch_ms, 4),
        "cuda_batch_ms_iqr": round(float(p75 - p25), 4),
        "cuda_batch_ms_p90": round(float(p90), 4),
        "cuda_batch_ms_p95": round(float(p95), 4),
        "cuda_batch_ms_p99": round(float(p99), 4),
        "wall_batch_ms_p50": round(float(np.percentile(warr, 50)), 4),
        "per_sample_ms_from_p50": round(med_batch_ms / batch_size, 4),
        "per_sample_ms_from_mean": round(mean_batch_ms / batch_size, 4),
        "throughput_img_s_from_p50": round(batch_size / (med_batch_ms / 1000.0), 2),
        "throughput_img_s_from_mean": round(batch_size / (mean_batch_ms / 1000.0), 2),
        "peak_vram_alloc_mib": round(float(torch.cuda.max_memory_allocated(device) / (1024**2)), 2),
        "peak_vram_reserved_mib": round(float(torch.cuda.max_memory_reserved(device) / (1024**2)), 2),
    }


def time_synthetic_pipeline_ref(model, device, warmup: int = 15, repeats: int = 100) -> dict[str, Any]:
    """Synthetic 320x320 RGB PIL -> Resize(224) -> CenterCrop(224) -> ToTensor -> H2D -> Forward (B=1)."""
    import torch
    from PIL import Image
    from torchvision import transforms

    tfm = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor()])
    rng = np.random.default_rng(42)
    pil_img = Image.fromarray(rng.integers(0, 256, size=(320, 320, 3), dtype=np.uint8), mode="RGB")

    with torch.inference_mode():
        for _ in range(warmup):
            x = tfm(pil_img).unsqueeze(0).to(device)
            _ = model(x)
        torch.cuda.synchronize(device)
        ms = []
        for _ in range(repeats):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            x = tfm(pil_img).unsqueeze(0).to(device)
            _ = model(x)
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            ms.append((t1 - t0) * 1000.0)
    arr = np.asarray(ms, dtype=np.float64)
    p25, p50, p75, p95 = np.percentile(arr, [25, 50, 75, 95])
    return {
        "scope": "synthetic_pipeline_reference_only_not_real_field_system",
        "b1_p50_ms": round(float(p50), 4),
        "b1_iqr_ms": round(float(p75 - p25), 4),
        "b1_p95_ms": round(float(p95), 4),
        "b1_mean_ms": round(float(arr.mean()), 4),
        "b1_fps_from_p50": round(1000.0 / float(p50), 2),
    }


def main():
    import torch
    from priorbridge.data import read_prior
    from priorbridge.protocol import configuration, construct

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The timing protocol requires a CUDA device.")
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    prior = read_prior(args.prepared)
    results = {}
    cfg = configuration()
    for name in MODELS:
        model = construct(name, prior, cfg).to(device).eval()
        counts = profile_complexity(model, torch.randn(1, 3, 224, 224, device=device))
        pipeline = time_synthetic_pipeline_ref(model, device)
        timings = {batch: time_model_only(model, batch, device, warmup=50, repeats=300)
                   for batch in (1, 16, 64)}
        results[name] = {"parameters": sum(p.numel() for p in model.parameters()),
                         "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
                         "complexity": counts, "synthetic_pipeline": pipeline, "model_only": timings}
        del model
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"gpu": gpu, "precision": "FP32", "tf32": False,
                                    "torch": str(torch.__version__), "cuda": torch.version.cuda,
                                    "cudnn": torch.backends.cudnn.version(),
                                    "warmup": 50, "timed_forwards": 300, "models": results},
                                   indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
