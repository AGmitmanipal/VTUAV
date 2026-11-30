"""
Dataset inspection & mock dataset generator for VTUAV (YOLO11 format for BIRDSAI training).
"""

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.yolo_vtuav import (
    create_mock_yolo_vtuav_dataset,
    inspect_yolo_vtuav_dataset,
    prepare_yolo_vtuav_dataset,
)


def create_mock_vtuav_dataset(target_dir="datasets/vtuav"):
    """Create a synthetic YOLO-format VTUAV dataset (human class = 0) for local testing."""
    return create_mock_yolo_vtuav_dataset(target_dir=target_dir)


def inspect_vtuav_dataset(dataset_root=None, create_mock=False):
    data_dir, yaml_path = prepare_yolo_vtuav_dataset(
        data_dir=dataset_root,
        yaml_out="vtuav_data.yaml",
        create_mock_if_missing=create_mock,
    )
    stats = inspect_yolo_vtuav_dataset(str(data_dir))
    print(f"Generated data YAML: {yaml_path.resolve()}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VTUAV YOLO Dataset Inspection")
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="VTUAV dataset directory (auto-detects Kaggle or datasets/vtuav if omitted)",
    )
    parser.add_argument(
        "--create-mock",
        action="store_true",
        help="Create a synthetic YOLO VTUAV dataset if none is present",
    )
    args = parser.parse_args()

    inspect_vtuav_dataset(args.root, create_mock=args.create_mock)
