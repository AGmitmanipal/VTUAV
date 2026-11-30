"""
Hardware & latency/FLOPs/parameter benchmark for VTUAV models.
Supports `birdsai_yolo11` (default) and legacy `vthmft_plus` / `hmft`.
"""

import os
import sys
import time

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def benchmark_birdsai_yolo11(model_yaml="configs/custom_yolo11_vtuav.yaml", imgsz=640, num_runs=50):
    from models.birdsai_yolo11 import build_birdsai_yolo11_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo = build_birdsai_yolo11_model(model_yaml)
    model = yolo.model.to(device).eval()

    x = torch.randn(1, 3, imgsz, imgsz, device=device)

    with torch.no_grad():
        for _ in range(10):
            _ = model(x)

    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.time()
            _ = model(x)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.time()
            latencies.append((t1 - t0) * 1000.0)

    avg_latency = float(np.mean(latencies))
    std_latency = float(np.std(latencies))
    fps = 1000.0 / avg_latency
    num_params = sum(p.numel() for p in model.parameters()) / 1e6

    try:
        from thop import profile

        flops, _ = profile(model, inputs=(x,), verbose=False)
        flops_g = flops / 1e9
    except Exception:
        flops_g = 0.0

    print(f"Target Model       : BIRDSAI_YOLO11 ({model_yaml})")
    print(f"Input Resolution   : 1 x 3 x {imgsz} x {imgsz}")
    print(f"Total Parameters   : {num_params:.2f} M")
    if flops_g > 0:
        print(f"FLOPs              : {flops_g:.2f} GFLOPs")
    print(f"Average Latency    : {avg_latency:.2f} ms ± {std_latency:.2f} ms")
    print(f"Inference Speed    : {fps:.1f} FPS")
    print("=" * 60)

    return {
        "model_name": "birdsai_yolo11",
        "parameters_M": num_params,
        "flops_G": flops_g,
        "latency_ms": avg_latency,
        "fps": fps,
    }


def benchmark_model_performance(model_name="birdsai_yolo11", num_runs=50):
    print("=" * 60)
    print("      HARDWARE ENVIRONMENT & MODEL BENCHMARK")
    print("=" * 60)
    print(f"PyTorch Version : {torch.__version__}")
    print(f"CUDA Available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU Name        : {torch.cuda.get_device_name(0)}")
        print(f"VRAM Total      : {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("Compute Device  : CPU")
    print("-" * 60)

    if model_name == "birdsai_yolo11":
        return benchmark_birdsai_yolo11(num_runs=num_runs)

    from models.vthmft_plus import HMFTBaseline, VTHMFTPlus

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {
        "use_cif": True,
        "use_dff": True,
        "use_adf": True,
        "use_cross_attention": True,
        "use_spatial_attention": True,
        "use_small_object_fpn": True,
        "use_segmentation": True,
    }
    model = VTHMFTPlus(cfg).to(device) if model_name == "vthmft_plus" else HMFTBaseline(cfg).to(device)
    model.eval()

    x_rgb = torch.randn(1, 3, 288, 288, device=device)
    x_ir = torch.randn(1, 3, 288, 288, device=device)

    with torch.no_grad():
        for _ in range(10):
            _ = model(x_rgb, x_ir)

    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.time()
            _ = model(x_rgb, x_ir)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.time()
            latencies.append((t1 - t0) * 1000.0)

    avg_latency = float(np.mean(latencies))
    std_latency = float(np.std(latencies))
    fps = 1000.0 / avg_latency
    num_params = sum(p.numel() for p in model.parameters()) / 1e6

    try:
        from thop import profile

        flops, _ = profile(model, inputs=(x_rgb, x_ir), verbose=False)
        flops_g = flops / 1e9
    except Exception:
        flops_g = 0.0

    print(f"Target Model       : {model_name.upper()}")
    print(f"Total Parameters   : {num_params:.2f} M")
    if flops_g > 0:
        print(f"FLOPs              : {flops_g:.2f} GFLOPs")
    print(f"Average Latency    : {avg_latency:.2f} ms ± {std_latency:.2f} ms")
    print(f"Inference Speed    : {fps:.1f} FPS")
    print("=" * 60)

    return {
        "model_name": model_name,
        "parameters_M": num_params,
        "flops_G": flops_g,
        "latency_ms": avg_latency,
        "fps": fps,
    }


if __name__ == "__main__":
    m_name = sys.argv[1] if len(sys.argv) > 1 else "birdsai_yolo11"
    benchmark_model_performance(m_name)
