"""
filter_thermal.py  –  Extract ONLY thermal/IR images from VTUAV.v2i.yolov11.zip
=================================================================================
Background
----------
The VTUAV dataset (as used in the BIRDSAI paper) contains two image modalities:
  • Visible (RGB)   : images with numeric IDs  00001 – 05547
  • Infrared/Thermal: images with numeric IDs  05548 – 11392

The Roboflow export (VTUAV.v2i.yolov11.zip) stores ALL images as 3-channel JPEG
in a flat {train,valid,test}/images/ folder.  This script:
  1. Extracts ONLY the thermal images + their label files from the zip.
  2. Writes them to a new dataset folder (default: datasets/vtuav_thermal/).
  3. Creates a fresh data.yaml pointing only to the thermal split.

Usage (Kaggle or local):
  python filter_thermal.py
  python filter_thermal.py --zip /kaggle/input/vtuav/VTUAV.v2i.yolov11.zip --out /kaggle/working/datasets/vtuav_thermal
"""

import argparse
import os
import re
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# IDs >= THERMAL_ID_THRESHOLD are classified as thermal/infrared
# Based on VTUAV paper: 5547 visible frames + 5547 IR frames per sequence
THERMAL_ID_THRESHOLD = 5548

SPLITS = ["train", "valid", "test"]

DATA_YAML_TEMPLATE = """\
# VTUAV – Thermal-only subset
# Extracted from VTUAV.v2i.yolov11.zip by filter_thermal.py
# IDs >= {threshold} are infrared/thermal frames

train: {train}
val:   {valid}
test:  {test}

nc: 1
names: ['0']   # 0 = human (pedestrian)
"""


# ---------------------------------------------------------------------------
def is_thermal(filename: str, threshold: int = THERMAL_ID_THRESHOLD) -> bool:
    """Return True if the image numeric ID >= threshold (i.e. thermal/IR)."""
    m = re.match(r"^(\d+)_jpg", filename)
    if m:
        return int(m.group(1)) >= threshold
    return False


def label_path_for(img_zip_path: str) -> str:
    """Convert  train/images/XXXXX_jpg.rf.....jpg  ->  train/labels/XXXXX_jpg.rf.....txt"""
    return img_zip_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"


# ---------------------------------------------------------------------------
def extract_thermal(zip_path: str, out_dir: str, threshold: int = THERMAL_ID_THRESHOLD):
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)

    print(f"Source zip : {zip_path}")
    print(f"Output dir : {out_dir}")
    print(f"Threshold  : IDs >= {threshold} → thermal/IR")
    print()

    split_counts = {s: 0 for s in SPLITS}
    skipped = 0

    with zipfile.ZipFile(zip_path) as zf:
        all_names = set(zf.namelist())
        image_entries = [
            n for n in all_names
            if re.match(r"(train|valid|test)/images/", n)
            and n.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"Total images in zip : {len(image_entries)}")
        thermal_images = [
            n for n in image_entries
            if is_thermal(Path(n).name, threshold)
        ]
        print(f"Thermal images found: {len(thermal_images)}")
        print()

        for img_zip_path in thermal_images:
            split = img_zip_path.split("/")[0]           # train / valid / test
            img_name = Path(img_zip_path).name
            lbl_zip_path = label_path_for(img_zip_path)
            lbl_name = Path(lbl_zip_path).name

            # Destination paths
            img_dest = out_dir / split / "images" / img_name
            lbl_dest = out_dir / split / "labels" / lbl_name

            img_dest.parent.mkdir(parents=True, exist_ok=True)
            lbl_dest.parent.mkdir(parents=True, exist_ok=True)

            # Write image
            img_dest.write_bytes(zf.read(img_zip_path))

            # Write label (may not exist for empty-label images)
            if lbl_zip_path in all_names:
                lbl_dest.write_bytes(zf.read(lbl_zip_path))
            else:
                lbl_dest.write_text("")   # create empty label file

            split_counts[split] += 1

        print("Extraction complete:")
        for s, c in split_counts.items():
            print(f"  {s:5s}: {c} images")

    # Write data.yaml
    yaml_path = out_dir / "data.yaml"
    yaml_content = DATA_YAML_TEMPLATE.format(
        threshold=threshold,
        train=str((out_dir / "train" / "images").resolve()),
        valid=str((out_dir / "valid" / "images").resolve()),
        test=str((out_dir / "test" / "images").resolve()),
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"\ndata.yaml written to: {yaml_path}")
    return str(yaml_path)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Extract thermal-only subset from VTUAV.v2i.yolov11.zip"
    )
    parser.add_argument(
        "--zip",
        type=str,
        default="VTUAV.v2i.yolov11.zip",
        help="Path to the VTUAV zip file (default: VTUAV.v2i.yolov11.zip)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="datasets/vtuav_thermal",
        help="Output directory for the thermal-only dataset",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=THERMAL_ID_THRESHOLD,
        help=f"Numeric ID threshold: IDs >= this are treated as thermal (default: {THERMAL_ID_THRESHOLD})",
    )
    args = parser.parse_args()
    extract_thermal(args.zip, args.out, args.threshold)


if __name__ == "__main__":
    main()
