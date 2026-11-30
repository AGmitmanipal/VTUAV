import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.inspect_dataset import inspect_vtuav_dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VTUAV YOLO Dataset Inspection")
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="VTUAV YOLO dataset root directory (auto-detects Kaggle or datasets/vtuav)",
    )
    parser.add_argument(
        "--create-mock",
        action="store_true",
        help="Create a synthetic YOLO dataset if none exists",
    )
    args = parser.parse_args()

    inspect_vtuav_dataset(args.root, create_mock=args.create_mock)
