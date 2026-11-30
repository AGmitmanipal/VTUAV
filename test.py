"""
Evaluation, TTA Inference, and Grad-CAM XAI entry point for VTUAV (BIRDSAI Custom YOLO11).

Usage:
    python test.py --weights runs/vtuav/custom_yolo11_run/weights/best.pt
    python test.py --weights best.pt --split test --predict --gradcam
"""

import argparse
import os
import random
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datasets.yolo_vtuav import IMAGE_EXTS, prepare_yolo_vtuav_dataset
from models.birdsai_yolo11 import build_birdsai_yolo11_model


def _collect_images(folder: Path):
    imgs = []
    if not folder.exists():
        return imgs
    for ext in IMAGE_EXTS:
        imgs.extend(folder.glob(ext))
    return sorted(imgs)


def run_test_predictions(model_eval, test_imgs, out_path: Path, conf: float, iou: float, augment: bool):
    if not test_imgs:
        print("No test images found for prediction plot.")
        return
    samples = random.sample(test_imgs, min(6, len(test_imgs)))
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("BIRDSAI Custom YOLO11 – VTUAV Test Predictions (TTA)", fontsize=16, fontweight="bold")

    for ax in axes.flat:
        ax.axis("off")

    for ax, img_p in zip(axes.flat, samples):
        res = model_eval.predict(
            str(img_p), conf=conf, iou=iou, augment=augment, verbose=False
        )[0]
        im = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].cpu().numpy())
            score = float(b.conf[0])
            cv2.rectangle(im, (x1, y1), (x2, y2), (255, 140, 0), 2)
            cv2.putText(
                im,
                f"human {score:.2f}",
                (x1, max(y1 - 6, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 140, 0),
                2,
            )
        ax.imshow(im)
        ax.set_title(img_p.name[:25], fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Test predictions grid saved -> {out_path}")


def run_gradcam_visualization(model_eval, sample_img: Path, out_path: Path, conf: float, layer_indices=(7, 10)):
    backbone = model_eval.model.model
    activations = {}

    def hook_fn(name):
        def _hook(_m, _inp, out):
            activations[name] = out.detach()

        return _hook

    handles = []
    for idx in layer_indices:
        try:
            handles.append(backbone[idx].register_forward_hook(hook_fn(f"layer_{idx}_cbam_lka")))
        except Exception:
            pass

    _ = model_eval.predict(str(sample_img), conf=conf, verbose=False)
    for h in handles:
        h.remove()

    if not activations:
        print("No feature activations captured for Grad-CAM.")
        return

    img_bgr = cv2.imread(str(sample_img))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 1 + len(activations), figsize=(5 * (1 + len(activations)), 5))
    axes[0].imshow(img_rgb)
    axes[0].set_title("Input")
    axes[0].axis("off")

    for idx, (name, feat) in enumerate(activations.items()):
        cam = feat[0].mean(0).cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_resized = cv2.resize(cam, (img_rgb.shape[1], img_rgb.shape[0]))
        heatmap = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img_bgr, 0.5, heatmap, 0.5, 0)
        axes[idx + 1].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        axes[idx + 1].set_title(name)
        axes[idx + 1].axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Grad-CAM feature visualization saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="VTUAV Evaluation & XAI for BIRDSAI Custom YOLO11"
    )
    parser.add_argument(
        "--weights",
        "--checkpoint",
        dest="weights",
        type=str,
        default=None,
        help="Path to trained .pt weights (auto-discovers runs/vtuav/**/best.pt if omitted)",
    )
    parser.add_argument("--data", type=str, default=None, help="Dataset root directory")
    parser.add_argument("--data-yaml", type=str, default="vtuav_data.yaml", help="YOLO data.yaml path")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Validation split")
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--no-tta", action="store_true", help="Disable Test-Time Augmentation (TTA)")
    parser.add_argument("--predict", action="store_true", help="Save 2x3 test prediction grid")
    parser.add_argument("--gradcam", action="store_true", help="Save Grad-CAM CBAM_LKA feature map plot")
    args = parser.parse_args()

    os.environ.setdefault("WANDB_MODE", "disabled")

    weights = args.weights
    if weights is None:
        found = sorted(Path("runs/vtuav").rglob("best.pt"))
        if found:
            weights = str(found[-1])
        else:
            raise FileNotFoundError(
                "No --weights provided and no best.pt found under runs/vtuav/."
            )

    data_dir, yaml_path = prepare_yolo_vtuav_dataset(
        data_dir=args.data, yaml_out=args.data_yaml
    )

    model_eval = build_birdsai_yolo11_model(weights)
    tta = not args.no_tta

    val_results = model_eval.val(
        data=str(yaml_path),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0 if torch.cuda.is_available() else "cpu",
        conf=args.conf,
        iou=args.iou,
        plots=True,
        save_json=True,
        augment=tta,
    )

    print("=" * 60)
    print("  BIRDSAI CUSTOM YOLO11 — VTUAV EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Weights   : {weights}")
    print(f"  Split     : {args.split} (TTA={tta})")
    print(f"  Precision : {val_results.box.mp:.4f}")
    print(f"  Recall    : {val_results.box.mr:.4f}")
    print(f"  mAP50     : {val_results.box.map50:.4f}")
    print(f"  mAP50-95  : {val_results.box.map:.4f}")
    print("=" * 60)

    test_imgs = _collect_images(data_dir / "test" / "images") or _collect_images(
        data_dir / "valid" / "images"
    )
    if args.predict:
        run_test_predictions(
            model_eval,
            test_imgs,
            Path("outputs/test_predictions_tta.png"),
            conf=args.conf,
            iou=args.iou,
            augment=tta,
        )
    if args.gradcam and test_imgs:
        run_gradcam_visualization(
            model_eval,
            test_imgs[0],
            Path("outputs/gradcam_cbam_lka.png"),
            conf=args.conf,
        )


if __name__ == "__main__":
    main()
