"""
YOLO-format VTUAV Dataset Preparation & Inspection Utilities for Kaggle / Colab / Local.

Supports:
- Auto-extracting `VTUAV.v2i.yolov11.zip` or `vtuav_kaggle.zip` from `/kaggle/input/**` or workspace
- Copying pre-extracted YOLO splits (`train/`, `valid/`, `test/`) to `/kaggle/working/datasets/vtuav`
- Generating `vtuav_data.yaml` (`nc: 1`, `names: {0: 'human'}`)
- Creating a tiny synthetic YOLO dataset for `--debug` and unit testing
- Filtering to thermal-only images (IDs >= THERMAL_ID_THRESHOLD)

Thermal / Visible separation
-----------------------------
The original VTUAV dataset has two image modalities stored in one sequence:
  IDs 00001–05547 → Visible (RGB) frames
  IDs 05548–11392 → Infrared / Thermal frames

Use `prepare_yolo_vtuav_dataset(thermal_only=True)` or run
`python filter_thermal.py` to extract only the thermal subset.
"""

import glob
import re
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp")

# IDs >= this threshold are classified as thermal/infrared (VTUAV paper)
THERMAL_ID_THRESHOLD = 5548


def resolve_data_dir(custom_dir: Optional[str] = None, thermal_only: bool = False) -> Path:
    """Resolve writable dataset directory for Kaggle or local execution."""
    if custom_dir:
        data_dir = Path(custom_dir)
    elif Path("/kaggle").exists():
        data_dir = Path("/kaggle/working/datasets/vtuav_thermal" if thermal_only else "/kaggle/working/datasets/vtuav")
    else:
        data_dir = Path("datasets/vtuav_thermal" if thermal_only else "datasets/vtuav")
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def _is_thermal_image(filename: str, threshold: int = THERMAL_ID_THRESHOLD) -> bool:
    """Return True if the image numeric ID >= threshold (infrared/thermal)."""
    m = re.match(r"^(\d+)_jpg", filename)
    return int(m.group(1)) >= threshold if m else False


def _filter_thermal_from_zip(zip_path: Path, out_dir: Path, threshold: int = THERMAL_ID_THRESHOLD):
    """Extract only thermal images + labels from zip into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    split_counts: Dict[str, int] = {}

    with zipfile.ZipFile(zip_path) as zf:
        all_names = set(zf.namelist())
        image_entries: List[str] = [
            n for n in all_names
            if re.match(r"(train|valid|test)/images/", n)
            and n.lower().endswith((".jpg", ".jpeg", ".png"))
            and _is_thermal_image(Path(n).name, threshold)
        ]
        print(f"  Thermal images found in zip: {len(image_entries)}")
        for img_zip in image_entries:
            split = img_zip.split("/")[0]
            img_name = Path(img_zip).name
            lbl_zip = img_zip.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            lbl_name = Path(lbl_zip).name

            img_dest = out_dir / split / "images" / img_name
            lbl_dest = out_dir / split / "labels" / lbl_name
            img_dest.parent.mkdir(parents=True, exist_ok=True)
            lbl_dest.parent.mkdir(parents=True, exist_ok=True)

            img_dest.write_bytes(zf.read(img_zip))
            lbl_dest.write_bytes(zf.read(lbl_zip) if lbl_zip in all_names else b"")
            split_counts[split] = split_counts.get(split, 0) + 1

    print("  Thermal extraction complete:", split_counts)
    return out_dir


def _count_images(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(len(list(folder.glob(ext))) for ext in IMAGE_EXTS)


def create_mock_yolo_vtuav_dataset(
    target_dir: str = "datasets/vtuav",
    num_train: int = 8,
    num_valid: int = 4,
    num_test: int = 4,
    img_size: int = 640,
) -> Path:
    """Create a synthetic YOLO-format VTUAV dataset (human class = 0) for debug/testing."""
    from PIL import Image

    root = Path(target_dir)
    splits = {"train": num_train, "valid": num_valid, "test": num_test}

    rng = np.random.default_rng(42)
    for split, count in splits.items():
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            arr = rng.integers(30, 180, size=(img_size, img_size, 3), dtype=np.uint8)
            cx = float(rng.uniform(0.25, 0.75))
            cy = float(rng.uniform(0.25, 0.75))
            bw = float(rng.uniform(0.06, 0.14))
            bh = float(rng.uniform(0.10, 0.22))

            x1 = max(0, int((cx - bw / 2) * img_size))
            y1 = max(0, int((cy - bh / 2) * img_size))
            x2 = min(img_size, int((cx + bw / 2) * img_size))
            y2 = min(img_size, int((cy + bh / 2) * img_size))
            arr[y1:y2, x1:x2] = [220, 160, 80]

            stem = f"vtuav_{split}_{idx:04d}"
            Image.fromarray(arr).save(img_dir / f"{stem}.jpg")
            (lbl_dir / f"{stem}.txt").write_text(
                f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8"
            )

    return root


def _find_extracted_split_root(base_dir: Path) -> Optional[Path]:
    """Handle archives that extract directly or inside one nested top-level directory."""
    if (base_dir / "train" / "images").exists():
        return base_dir
    for candidate in base_dir.glob("*/train/images"):
        return candidate.parent.parent
    return None


def prepare_yolo_vtuav_dataset(
    data_dir: Optional[str] = None,
    yaml_out: str = "vtuav_data.yaml",
    create_mock_if_missing: bool = False,
    thermal_only: bool = False,
) -> Tuple[Path, Path]:
    """
    Prepare YOLO-format VTUAV dataset on Kaggle/Colab/local and write `vtuav_data.yaml`.

    Args:
        data_dir: Optional override for dataset root directory.
        yaml_out: Output path for YOLO data.yaml.
        create_mock_if_missing: If True, generate a tiny synthetic dataset when none found.
        thermal_only: If True, extract and use ONLY thermal/IR images (IDs >= 5548).

    Returns:
        (resolved_data_dir, yaml_path)
    """
    target_dir = resolve_data_dir(data_dir, thermal_only=thermal_only)

    if thermal_only:
        print(f"[thermal_only=True] Using thermal images only (IDs >= {THERMAL_ID_THRESHOLD})")

    if _count_images(target_dir / "train" / "images") == 0:
        found_zips = (
            glob.glob("/kaggle/input/**/*.zip", recursive=True)
            + glob.glob("**/*vtuav*.zip", recursive=True)
            + glob.glob("**/*VTUAV*.zip", recursive=True)
        )
        found_train = glob.glob("/kaggle/input/**/train/images", recursive=True) + glob.glob(
            "**/train/images", recursive=True
        )

        if found_zips and thermal_only:
            zip_file = found_zips[0]
            print(f"Extracting THERMAL images from: {zip_file} -> {target_dir}")
            _filter_thermal_from_zip(Path(zip_file), target_dir)
        elif found_zips:
            zip_file = found_zips[0]
            print(f"Extracting archive: {zip_file} -> {target_dir}")
            with zipfile.ZipFile(zip_file, "r") as zf:
                zf.extractall(str(target_dir))
            nested = _find_extracted_split_root(target_dir)
            if nested is not None and nested != target_dir:
                for sp in ("train", "valid", "test"):
                    if (nested / sp).exists():
                        shutil.move(str(nested / sp), str(target_dir / sp))
        elif found_train:
            src_root = Path(found_train[0]).parent.parent
            if src_root.resolve() != target_dir.resolve():
                print(f"Found dataset at {src_root}. Copying to writable directory {target_dir}...")
                for sp in ("train", "valid", "test"):
                    if (src_root / sp).exists():
                        shutil.copytree(src_root / sp, target_dir / sp, dirs_exist_ok=True)
        elif create_mock_if_missing:
            print(f"No VTUAV dataset found; creating synthetic mock dataset at {target_dir}...")
            create_mock_yolo_vtuav_dataset(str(target_dir))
        else:
            print(
                "Dataset not found. Attach VTUAV.v2i.yolov11.zip / vtuav_kaggle.zip in Kaggle input "
                f"or place train/valid/test splits under '{target_dir}'."
            )

    # Support datasets using 'val' instead of 'valid'
    val_split = "valid/images"
    if not (target_dir / "valid" / "images").exists() and (target_dir / "val" / "images").exists():
        val_split = "val/images"

    data_cfg = {
        "path": str(target_dir.resolve()),
        "train": "train/images",
        "val": val_split,
        "test": "test/images",
        "nc": 1,
        "names": {0: "human"},
    }
    yaml_path = Path(yaml_out)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_cfg, f, sort_keys=False)

    return target_dir, yaml_path


def inspect_yolo_vtuav_dataset(data_dir: Optional[str] = None) -> Dict[str, Dict[str, int]]:
    """Inspect image/label counts and resolutions for a YOLO-format VTUAV dataset."""
    root = Path(data_dir) if data_dir else resolve_data_dir()
    stats: Dict[str, Dict[str, int]] = {}
    resolutions = set()

    for sp in ("train", "valid", "val", "test"):
        img_dir = root / sp / "images"
        lbl_dir = root / sp / "labels"
        if not img_dir.exists() and sp == "val":
            continue
        imgs = []
        for ext in IMAGE_EXTS:
            imgs.extend(img_dir.glob(ext)) if img_dir.exists() else None
        lbls = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        boxes = 0
        for lbl in lbls:
            lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            boxes += len(lines)
        if imgs:
            try:
                from PIL import Image

                with Image.open(imgs[0]) as im:
                    resolutions.add(im.size)
            except Exception:
                pass
        stats[sp] = {"images": len(imgs), "labels": len(lbls), "boxes": boxes}

    print("=" * 60)
    print("      VTUAV YOLO DATASET INSPECTION REPORT")
    print("=" * 60)
    print(f"Dataset Directory : {root.resolve()}")
    print(f"Image Resolutions : {sorted(resolutions) if resolutions else 'N/A'}")
    for sp, s in stats.items():
        print(f"  {sp:6s}: {s['images']:5d} images | {s['labels']:5d} labels | {s['boxes']:6d} boxes")
    print("=" * 60)
    return stats
