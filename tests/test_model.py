import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_ULTRALYTICS = importlib.util.find_spec("ultralytics") is not None

if HAS_TORCH:
    import torch
    from models.birdsai_yolo11 import (
        ASFF,
        BiFPN,
        C2f_EMA,
        CBAM,
        CBAM_LKA,
        EMA,
        LKA,
        build_birdsai_yolo11_model,
    )


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for model unit tests")
class TestBIRDSAIYOLO11Modules(unittest.TestCase):
    def test_attention_and_c2f_modules(self):
        x = torch.randn(2, 64, 32, 32)
        for mod in (
            EMA(64),
            C2f_EMA(64, 64, n=2),
            CBAM(64),
            LKA(64),
            CBAM_LKA(64),
        ):
            out = mod(x)
            self.assertEqual(out.shape, x.shape)
            out.sum().backward()
            x.grad = None

    def test_bifpn_and_asff(self):
        feats = [
            torch.randn(1, 64, 80, 80),
            torch.randn(1, 64, 40, 40),
            torch.randn(1, 64, 20, 20),
            torch.randn(1, 64, 10, 10),
        ]
        bifpn = BiFPN(64, rounds=2)
        out_feats = bifpn(feats)
        self.assertEqual(len(out_feats), 4)
        for f_in, f_out in zip(feats, out_feats):
            self.assertEqual(f_out.shape, f_in.shape)

        asff = ASFF(64, n_scales=4, level=0)
        fused = asff(out_feats)
        self.assertEqual(fused.shape, feats[0].shape)

    @unittest.skipUnless(HAS_ULTRALYTICS, "ultralytics is required for full YAML build test")
    def test_custom_yolo11_yaml_forward(self):
        yolo = build_birdsai_yolo11_model("configs/custom_yolo11_vtuav.yaml")
        x = torch.randn(1, 3, 640, 640)
        out = yolo.model(x)
        self.assertIsNotNone(out)


if __name__ == "__main__":
    unittest.main()
