"""
Main training entry point for VTUAV using the BIRDSAI Custom YOLO11 Architecture.

Architecture:
    Custom YOLO11 with EMA · C2f_EMA · CBAM · LKA · CBAM_LKA · BiFPN · ASFF · 4-Head (P2-P5)

Usage (Kaggle / Local):
    python train.py
    python train.py --config configs/birdsai_vtuav.yaml --epochs 100 --batch 16
    python train.py --debug
"""

import argparse
import os
from pathlib import Path

import torch
import yaml

from datasets.yolo_vtuav import prepare_yolo_vtuav_dataset
from models.birdsai_yolo11 import build_birdsai_yolo11_model


def load_config(path: str) -> dict:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def main():
    parser = argparse.ArgumentParser(
        description="VTUAV Training with BIRDSAI Custom YOLO11 (EMA, CBAM_LKA, 4-Head P2-P5)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/birdsai_vtuav.yaml",
        help="Training config YAML path",
    )
    parser.add_argument(
        "--model-yaml",
        type=str,
        default=None,
        help="Override Custom YOLO11 model architecture YAML path",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Dataset root directory (defaults to /kaggle/working/datasets/vtuav on Kaggle or datasets/vtuav)",
    )
    parser.add_argument(
        "--data-yaml",
        type=str,
        default=None,
        help="Output/existing YOLO data.yaml path",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=None, help="Input image size")
    parser.add_argument("--batch", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Initial learning rate (lr0)")
    parser.add_argument("--project", type=str, default=None, help="Output project directory")
    parser.add_argument("--name", type=str, default=None, help="Run name")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt) to resume")
    parser.add_argument(
        "--thermal-only",
        action="store_true",
        help="Train on thermal/IR images only (IDs >= 5548 in VTUAV zip). "
             "Runs filter_thermal.py logic automatically.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="CUDA device(s): '0', '0,1' (multi-GPU), 'cpu'. Auto-detects GPU if not specified.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Quick sanity run (creates synthetic YOLO dataset if missing, 1 epoch, imgsz=320, batch=2)",
    )
    args = parser.parse_args()

    os.environ.setdefault("WANDB_MODE", "disabled")

    cfg = load_config(args.config)
    model_cfg = cfg.get("model", {})
    ds_cfg = cfg.get("dataset", {})
    tr_cfg = cfg.get("training", {})

    model_yaml = args.model_yaml or model_cfg.get("yaml", "configs/custom_yolo11_vtuav.yaml")
    data_yaml_path = args.data_yaml or ds_cfg.get("data_yaml", "vtuav_data.yaml")

    epochs = args.epochs if args.epochs is not None else tr_cfg.get("epochs", 100)
    imgsz = args.imgsz if args.imgsz is not None else tr_cfg.get("imgsz", 640)
    default_batch = tr_cfg.get("batch", 16) if torch.cuda.is_available() else 2
    batch = args.batch if args.batch is not None else default_batch
    lr0 = args.lr if args.lr is not None else tr_cfg.get("lr0", 0.01)
    project = args.project or tr_cfg.get("project", "runs/vtuav")
    name = args.name or tr_cfg.get("name", "custom_yolo11_run")

    # Device resolution: CLI --device > auto-detect GPU > CPU
    if args.device is not None:
        device = args.device
    elif torch.cuda.is_available():
        device = 0  # default to first GPU
    else:
        device = "cpu"

    if args.debug:
        print("[DEBUG MODE] Overriding to 1 epoch, imgsz=320, batch=2 (with mock fallback).")
        epochs = 1
        imgsz = 320
        batch = 2

    print("=" * 64)
    print("  VTUAV — BIRDSAI Custom YOLO11 Training Pipeline")
    print("  Modules: EMA · C2f_EMA · CBAM · LKA · BiFPN · ASFF · 4-Head (P2-P5)")
    print("=" * 64)
    print(f"PyTorch : {torch.__version__}")
    print(f"CUDA    : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU     : {torch.cuda.get_device_name(0)}")
        print(f"VRAM    : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    data_dir, resolved_data_yaml = prepare_yolo_vtuav_dataset(
        data_dir=args.data,
        yaml_out=data_yaml_path,
        create_mock_if_missing=args.debug,
        thermal_only=getattr(args, "thermal_only", False),
    )
    print(f"Dataset Dir : {data_dir.resolve()}")
    print(f"Data YAML   : {resolved_data_yaml.resolve()}")

    model_source = args.resume if args.resume else model_yaml
    model = build_birdsai_yolo11_model(model_source)

    model.train(
        data=str(resolved_data_yaml),
        project=project,
        name=name,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=4 if os.name != "nt" else 0,
        seed=tr_cfg.get("seed", 42),
        optimizer=tr_cfg.get("optimizer", "AdamW"),
        lr0=lr0,
        lrf=tr_cfg.get("lrf", 0.01),
        cos_lr=tr_cfg.get("cos_lr", True),
        warmup_epochs=tr_cfg.get("warmup_epochs", 3),
        warmup_momentum=tr_cfg.get("warmup_momentum", 0.8),
        weight_decay=tr_cfg.get("weight_decay", 0.0005),
        amp=torch.cuda.is_available(),
        label_smoothing=tr_cfg.get("label_smoothing", 0.1),
        patience=tr_cfg.get("patience", 20),
        hsv_h=tr_cfg.get("hsv_h", 0.015),
        hsv_s=tr_cfg.get("hsv_s", 0.7),
        hsv_v=tr_cfg.get("hsv_v", 0.4),
        degrees=tr_cfg.get("degrees", 10.0),
        translate=tr_cfg.get("translate", 0.1),
        scale=tr_cfg.get("scale", 0.2),
        fliplr=tr_cfg.get("fliplr", 0.5),
        mosaic=tr_cfg.get("mosaic", 1.0),
        mixup=tr_cfg.get("mixup", 0.1),
        copy_paste=tr_cfg.get("copy_paste", 0.1),
        close_mosaic=tr_cfg.get("close_mosaic", 10),
        plots=True,
        save_json=True,
        val=True,
        save=True,
        save_period=tr_cfg.get("save_period", 10),
        resume=bool(args.resume),
        verbose=True,
    )

    found_best = sorted(Path(project).rglob("best.pt"))
    best_weights = str(found_best[-1]) if found_best else f"{project}/{name}/weights/best.pt"
    print("=" * 64)
    print(f"Training complete! Best weights: {best_weights}")
    print("=" * 64)


if __name__ == "__main__":
    main()
