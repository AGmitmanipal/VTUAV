# 🦅 VTUAV – Custom YOLO11 Aerial Drone Pedestrian Detection (BIRDSAI Architecture)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11-00FFFF.svg)](https://docs.ultralytics.com/)
[![Kaggle](https://img.shields.io/badge/Platform-Kaggle%20%7C%20Colab-20BEFF.svg)](https://www.kaggle.com/)
[![Dataset](https://img.shields.io/badge/Dataset-VTUAV-green.svg)](https://github.com/)

Training and evaluation pipeline for the **VTUAV** (Visible Drone Frames — `human` class) dataset using the **BIRDSAI Custom YOLO11 Aerial Architecture**, ready for **Kaggle** (`P100` / `T4 x2`), **Google Colab** (`T4`), or local CLI execution.

---

## 1. Architecture Overview (Adapted from BIRDSAI)

The detector extends **YOLO11n** (`scales.n: [0.50, 0.25, 1024]`, `nc: 1`) with custom aerial small-object and attention modules defined in [`models/birdsai_yolo11.py`](models/birdsai_yolo11.py) and wired in [`configs/custom_yolo11_vtuav.yaml`](configs/custom_yolo11_vtuav.yaml):

- **EMA (`EMA` & `C2f_EMA`)**: Grouped Exponential Moving Average channel attention embedded inside CSP bottlenecks (`Bottleneck_EMA`) across all backbone and neck stages.
- **CBAM (`CBAM`)**: Sequential channel (`ChannelGate` with GAP + GMP MLP) and spatial (`SpatialGate` 7x7 conv) attention.
- **LKA & `CBAM_LKA`**: Large Kernel Attention (5x5 depthwise + 7x7 dilated depthwise `dilation=3` + 1x1 pointwise conv) stacked after CBAM at deep backbone stages **P4 (layer 7)** and **P5 (layer 10)**.
- **4-Head Multi-Scale Detection (P2–P5)**: Top-down + bottom-up PAN-FPN predicting across four scales (`layers [19, 22, 25, 28]` -> `P2/4` tiny, `P3/8` small, `P4/16` medium, `P5/32` large) to preserve tiny aerial pedestrian targets.
- **BiFPN & ASFF (`BiFPN`, `ASFF`)**: Registered bidirectional weighted feature pyramid and adaptive spatial feature fusion modules in `CUSTOM_MODULES` / `custom_parse_model`.
- **TTA & Grad-CAM XAI**: Test-Time Augmentation (`augment=True`) during validation/inference and activation map overlays hooked on backbone layers `7` and `10` (`CBAM_LKA`).

---

## 2. Project Structure

```
VTUAV/
├── vtuav.ipynb                         # Kaggle / Colab ready end-to-end training notebook
├── configs/
│   ├── custom_yolo11_vtuav.yaml        # Custom YOLO11 4-head (P2-P5) model YAML
│   └── birdsai_vtuav.yaml              # Training, dataset, and TTA evaluation config
├── datasets/
│   ├── __init__.py
│   └── yolo_vtuav.py                   # Kaggle zip/folder extraction, data.yaml & mock builder
├── models/
│   └── birdsai_yolo11.py               # EMA, C2f_EMA, CBAM, LKA, CBAM_LKA, BiFPN, ASFF + custom_parse_model
├── tools/
│   ├── inspect_dataset.py              # YOLO dataset inspection & mock dataset creation
│   ├── benchmark.py                    # Params, GFLOPs, latency & FPS benchmark (640x640)
│   └── generate_diagram.py             # Generates outputs/birdsai_yolo11_vtuav_architecture.png
├── tests/
│   ├── test_dataset.py                 # YOLO VTUAV dataset & YAML generation unit tests
│   └── test_model.py                   # BIRDSAI custom module & YOLO11 YAML build tests
├── train.py                            # CLI training entry point (Kaggle & local)
├── test.py                             # CLI evaluation (TTA), test plot & Grad-CAM XAI
├── dataset_inspection.py               # Top-level dataset inspection wrapper
└── requirements.txt                    # Python dependencies (including ultralytics & albumentations)
```

> Legacy VT-HMFT+ tracking files (`configs/hmft.yaml`, `configs/vthmft_plus.yaml`, `models/vthmft_plus.py`, `tracker/`, `losses/`, `evaluation/`, `training/`, `train_ST_005.py`) remain in the repository for reference.

---

## 3. Quickstart on Kaggle / Colab

### Option A: Notebook (`vtuav.ipynb`)
1. **Kaggle**: Create a new notebook, set **Accelerator** to **GPU P100** or **T4 x2**, and attach `VTUAV.v2i.yolov11.zip` (or an extracted `train/` / `valid/` / `test/` YOLO dataset) as a Kaggle Input Dataset.
2. **Colab**: Set Runtime to **T4 GPU**, mount Google Drive or upload the dataset zip.
3. Open [`vtuav.ipynb`](vtuav.ipynb) and run all cells sequentially:
   - **Cell 1**: Installs `ultralytics`, `albumentations`, `pyyaml`, `opencv-python-headless`, `matplotlib` and checks GPU/VRAM.
   - **Cell 2–3**: Defines and registers `EMA`, `C2f_EMA`, `CBAM`, `LKA`, `CBAM_LKA`, `BiFPN`, `ASFF` + `custom_parse_model`, and writes `custom_yolo11_vtuav.yaml`.
   - **Cell 4**: Auto-discovers `/kaggle/input/**` zip or split folders, extracts/copies to `/kaggle/working/datasets/vtuav` (or `datasets/vtuav` locally), and generates `vtuav_data.yaml` (`nc: 1`, `names: {0: 'human'}`).
   - **Cell 5**: Trains for `100` epochs at `imgsz=640`, `batch=16`, `optimizer='AdamW'`, `lr0=0.01`, `cos_lr=True`, `label_smoothing=0.1`, `patience=20`.
   - **Cell 6–8**: Runs TTA validation (`Precision`, `Recall`, `mAP50`, `mAP50-95`), plots 6 random test predictions, and visualizes **Grad-CAM** overlays on `CBAM_LKA` backbone layers `[7, 10]`.

### Option B: CLI Execution (Kaggle Terminal or Local)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Inspect dataset (or generate synthetic mock data for local testing):**
   ```bash
   python tools/inspect_dataset.py
   # Or create a synthetic YOLO dataset if none is present:
   python tools/inspect_dataset.py --create-mock
   ```

3. **Run a quick debug sanity training run (1 epoch, 320px, batch 2):**
   ```bash
   python train.py --debug
   ```

4. **Train full BIRDSAI Custom YOLO11 on VTUAV:**
   ```bash
   python train.py --config configs/birdsai_vtuav.yaml
   ```
   Key CLI overrides:
   ```bash
   python train.py --epochs 100 --imgsz 640 --batch 16 --lr 0.01 --data /kaggle/working/datasets/vtuav
   ```

5. **Evaluate with TTA, plot test predictions, and generate Grad-CAM overlays:**
   ```bash
   python test.py --weights runs/vtuav/custom_yolo11_run/weights/best.pt --split val --predict --gradcam
   ```

6. **Benchmark model parameters, FLOPs, latency, and FPS:**
   ```bash
   python tools/benchmark.py birdsai_yolo11
   ```

7. **Generate the architecture diagram (`outputs/birdsai_yolo11_vtuav_architecture.png`):**
   ```bash
   python tools/generate_diagram.py
   ```

8. **Run unit tests:**
   ```bash
   python -m unittest discover tests/
   ```

---

## 4. Dataset Format Expected

YOLO11 object detection layout (`human` class = `0`):
```
datasets/vtuav/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

---

## 5. Default Training Hyperparameters

Defined in [`configs/birdsai_vtuav.yaml`](configs/birdsai_vtuav.yaml) and [`vtuav.ipynb`](vtuav.ipynb):
- **Epochs / Image Size / Batch**: `100` epochs · `640x640` · `batch=16` (GPU) / `2` (CPU)
- **Optimizer & Schedule**: `AdamW` · `lr0=0.01` · `lrf=0.01` · `cos_lr=True` · `warmup_epochs=3` · `weight_decay=0.0005`
- **Regularization & Augmentations**: `label_smoothing=0.1` · `patience=20` · `mosaic=1.0` (`close_mosaic=10`) · `mixup=0.1` · `copy_paste=0.1` · `fliplr=0.5` · `degrees=10.0` · `seed=42`
