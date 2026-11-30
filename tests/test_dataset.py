import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

from datasets.yolo_vtuav import (
    create_mock_yolo_vtuav_dataset,
    inspect_yolo_vtuav_dataset,
    prepare_yolo_vtuav_dataset,
)


class TestYOLOVTUAVDataset(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="vtuav_yolo_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_mock_creation_and_prepare_yaml(self):
        ds_root = self.tmp_dir / "vtuav"
        yaml_path = self.tmp_dir / "vtuav_data.yaml"

        create_mock_yolo_vtuav_dataset(
            str(ds_root), num_train=4, num_valid=2, num_test=2, img_size=128
        )
        resolved_dir, out_yaml = prepare_yolo_vtuav_dataset(
            data_dir=str(ds_root), yaml_out=str(yaml_path)
        )

        self.assertEqual(resolved_dir.resolve(), ds_root.resolve())
        self.assertTrue(out_yaml.exists())

        with open(out_yaml, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.assertEqual(cfg["nc"], 1)
        self.assertEqual(cfg["names"], {0: "human"})
        self.assertEqual(cfg["train"], "train/images")
        self.assertEqual(cfg["val"], "valid/images")
        self.assertEqual(cfg["test"], "test/images")

        stats = inspect_yolo_vtuav_dataset(str(ds_root))
        self.assertEqual(stats["train"]["images"], 4)
        self.assertEqual(stats["valid"]["images"], 2)
        self.assertEqual(stats["test"]["images"], 2)
        self.assertEqual(stats["train"]["boxes"], 4)


if __name__ == "__main__":
    unittest.main()
