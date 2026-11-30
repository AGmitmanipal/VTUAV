import unittest
import torch
import numpy as np
from PIL import Image

from models.vthmft_plus import VTHMFTPlus
from tracker.tracker import RGBTTracker

class TestTracker(unittest.TestCase):
    def test_tracker_init_and_track(self):
        cfg = {'use_cif': True, 'use_dff': True, 'use_adf': True}
        model = VTHMFTPlus(cfg)
        tracker = RGBTTracker(model)

        img_rgb = Image.new('RGB', (288, 288), color=(100, 100, 100))
        img_ir  = Image.new('RGB', (288, 288), color=(150, 150, 150))
        init_box = [100.0, 100.0, 40.0, 50.0]

        tracker.initialize(img_rgb, img_ir, init_box)
        res = tracker.track(img_rgb, img_ir)

        self.assertIn('bbox', res)
        self.assertIn('confidence', res)
        self.assertEqual(len(res['bbox']), 4)

if __name__ == "__main__":
    unittest.main()
