"""
BIRDSAI Custom YOLO11 Architecture Modules for VTUAV Aerial Drone Detection.

Adapted from the BIRDSAI Custom YOLO11 Aerial Architecture:
- EMA (Exponential Moving Average Channel Attention)
- C2f_EMA (C2f block with EMA channel attention)
- CBAM (Convolutional Block Attention Module)
- LKA (Large Kernel Attention) & CBAM_LKA
- BiFPN (Bidirectional Feature Pyramid Network)
- ASFF (Adaptive Spatial Feature Fusion)
- Custom Ultralytics parse_model & module registration for 4-head (P2-P5) detection
"""

import ast
import contextlib
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. EMA — Exponential Moving Average Channel Attention
class EMA(nn.Module):
    """Channel attention via grouped EMA pooling."""

    def __init__(self, channels: int, factor: int = 8, *args, **kwargs):
        super().__init__()
        self.groups = factor
        assert channels // self.groups > 0, (
            f"channels ({channels}) must be >= factor ({self.groups})"
        )
        self.softmax = nn.Softmax(dim=-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(channels // self.groups, channels // self.groups)
        self.conv1x1 = nn.Conv2d(
            channels // self.groups, channels // self.groups, 1, bias=False
        )
        self.conv3x3 = nn.Conv2d(
            channels // self.groups, channels // self.groups, 3, padding=1, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        group_x = x.reshape(B * self.groups, C // self.groups, H, W)
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [H, W], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)
        x1_gap = self.agp(x1).squeeze(-1).squeeze(-1)
        x2_gap = self.agp(x2).squeeze(-1).squeeze(-1)
        t = torch.stack([x1_gap, x2_gap], dim=-1)
        weights = self.softmax(t)
        w1 = weights[:, :, 0].unsqueeze(-1).unsqueeze(-1)
        w2 = weights[:, :, 1].unsqueeze(-1).unsqueeze(-1)
        out = x1 * w1 + x2 * w2
        return out.reshape(B, C, H, W)


# 2. C2f-EMA — C2f block with EMA channel attention
class Conv(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU block."""

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p=None, g: int = 1, act: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(
            c1, c2, k, s, k // 2 if p is None else p, groups=g, bias=False
        )
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck_EMA(nn.Module):
    """Residual bottleneck enhanced with EMA channel attention."""

    def __init__(self, c: int, shortcut: bool = True):
        super().__init__()
        self.cv1 = Conv(c, c, 3)
        self.cv2 = Conv(c, c, 3)
        self.ema = EMA(c)
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.ema(self.cv2(self.cv1(x)))
        return x + y if self.add else y


class C2f_EMA(nn.Module):
    """CSP Bottleneck with 2 convolutions and EMA-augmented bottlenecks."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, *args, **kwargs):
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1, c2, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_EMA(self.c, shortcut) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).split(self.c, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


# 3. CBAM — Convolutional Block Attention Module
class ChannelGate(nn.Module):
    """Channel attention sub-module for CBAM."""

    def __init__(self, c: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, c // reduction)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c, hidden),
            nn.ReLU(),
            nn.Linear(hidden, c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * (avg + mx).sigmoid().unsqueeze(-1).unsqueeze(-1)


class SpatialGate(nn.Module):
    """Spatial attention sub-module for CBAM."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(1, keepdim=True)
        mx, _ = x.max(1, keepdim=True)
        return x * self.conv(torch.cat([avg, mx], 1)).sigmoid()


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial attention)."""

    def __init__(self, c1: int, c2: Optional[int] = None, reduction: int = 16, *args, **kwargs):
        super().__init__()
        c = c2 if c2 is not None else c1
        self.ca = ChannelGate(c, reduction)
        self.sa = SpatialGate()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sa(self.ca(x))


# 4. LKA — Large Kernel Attention
class LKA(nn.Module):
    """Large Kernel Attention via depthwise + dilated depthwise + pointwise conv."""

    def __init__(self, c1: int, c2: Optional[int] = None, *args, **kwargs):
        super().__init__()
        c = c2 if c2 is not None else c1
        self.dw = nn.Conv2d(c, c, 5, padding=2, groups=c, bias=False)
        self.dw_d = nn.Conv2d(c, c, 7, padding=9, groups=c, dilation=3, bias=False)
        self.pw = nn.Conv2d(c, c, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.pw(self.dw_d(self.dw(x)))
        return x * attn.sigmoid()


class CBAM_LKA(nn.Module):
    """Sequential CBAM + Large Kernel Attention refinement block."""

    def __init__(self, c1: int, c2: Optional[int] = None, *args, **kwargs):
        super().__init__()
        c = c2 if c2 is not None else c1
        self.cbam = CBAM(c)
        self.lka = LKA(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lka(self.cbam(x))


# 5. BiFPN — Bidirectional Feature Pyramid Network
class BiFPNBlock(nn.Module):
    """Single bidirectional weighted multi-scale fusion block over [P2, P3, P4, P5]."""

    def __init__(self, c: int):
        super().__init__()
        self.w_td = nn.ParameterList([nn.Parameter(torch.ones(2)) for _ in range(3)])
        self.w_bu = nn.ParameterList(
            [nn.Parameter(torch.ones(3)) for _ in range(2)] + [nn.Parameter(torch.ones(2))]
        )
        self.eps = 1e-4
        self.convs_td = nn.ModuleList([Conv(c, c, 3) for _ in range(3)])
        self.convs_bu = nn.ModuleList([Conv(c, c, 3) for _ in range(3)])
        self.resize = nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest") for _ in range(3)])
        self.down = nn.ModuleList([nn.MaxPool2d(2) for _ in range(3)])

    def _fuse(self, feats, w):
        w = F.relu(w)
        w = w / (w.sum() + self.eps)
        return sum(w[i] * feats[i] for i in range(len(feats)))

    def forward(self, features):
        p2, p3, p4, p5 = features
        p4_td = self.convs_td[0](self._fuse([p4, self.resize[0](p5)], self.w_td[0]))
        p3_td = self.convs_td[1](self._fuse([p3, self.resize[1](p4_td)], self.w_td[1]))
        p2_td = self.convs_td[2](self._fuse([p2, self.resize[2](p3_td)], self.w_td[2]))
        p3_bu = self.convs_bu[0](self._fuse([p3, p3_td, self.down[0](p2_td)], self.w_bu[0]))
        p4_bu = self.convs_bu[1](self._fuse([p4, p4_td, self.down[1](p3_bu)], self.w_bu[1]))
        p5_bu = self.convs_bu[2](self._fuse([p5, self.down[2](p4_bu)], self.w_bu[2]))
        return [p2_td, p3_bu, p4_bu, p5_bu]


class BiFPN(nn.Module):
    """Stacked BiFPN feature pyramid fusion."""

    def __init__(self, c: int, rounds: int = 3):
        super().__init__()
        self.blocks = nn.ModuleList([BiFPNBlock(c) for _ in range(rounds)])

    def forward(self, features):
        for blk in self.blocks:
            features = blk(features)
        return features


# 6. ASFF — Adaptive Spatial Feature Fusion
class ASFF(nn.Module):
    """Adaptive Spatial Feature Fusion across multi-scale feature maps."""

    def __init__(self, c: int, n_scales: int = 4, level: int = 0):
        super().__init__()
        self.level = level
        self.n_scales = n_scales
        self.weight = nn.Parameter(torch.ones(n_scales))
        self.convs = nn.ModuleList([Conv(c, c, 1) for _ in range(n_scales)])

    def forward(self, features, target_size=None):
        ref = features[self.level]
        if target_size is None:
            target_size = ref.shape[-2:]
        w = F.softmax(self.weight, dim=0)
        return sum(
            w[i]
            * self.convs[i](
                F.interpolate(features[i], size=target_size, mode="bilinear", align_corners=False)
            )
            for i in range(self.n_scales)
        )


CUSTOM_MODULES: Dict[str, type] = {
    "EMA": EMA,
    "C2f_EMA": C2f_EMA,
    "CBAM": CBAM,
    "LKA": LKA,
    "CBAM_LKA": CBAM_LKA,
    "BiFPN": BiFPN,
    "ASFF": ASFF,
}

_REGISTERED = False


def register_custom_modules():
    """Register BIRDSAI custom modules and custom parse_model into Ultralytics."""
    global _REGISTERED
    import ultralytics.nn.modules as ult_modules
    import ultralytics.nn.tasks as ult_tasks
    from ultralytics.utils.ops import make_divisible

    for name, cls in CUSTOM_MODULES.items():
        setattr(ult_modules, name, cls)
        setattr(ult_tasks, name, cls)

    def custom_parse_model(d, ch, verbose=True):
        legacy = True
        max_channels = float("inf")
        nc, act, scales = (d.get(x) for x in ("nc", "activation", "scales"))
        depth, width, kpt_shape = (
            d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape")
        )
        scale = d.get("scale")
        if scales:
            if not scale:
                scale = next(iter(scales.keys()))
            depth, width, max_channels = scales[scale]

        ch = [ch]
        layers, save, c2 = [], [], ch[-1]
        base_modules = frozenset(
            {
                ult_modules.Classify,
                ult_modules.Conv,
                ult_modules.ConvTranspose,
                ult_modules.GhostConv,
                ult_modules.Bottleneck,
                ult_modules.GhostBottleneck,
                ult_modules.SPP,
                ult_modules.SPPF,
                ult_modules.C2fPSA,
                ult_modules.C2PSA,
                ult_modules.DWConv,
                ult_modules.Focus,
                ult_modules.BottleneckCSP,
                ult_modules.C1,
                ult_modules.C2,
                ult_modules.C2f,
                ult_modules.C3k2,
                ult_modules.RepNCSPELAN4,
                ult_modules.ELAN1,
                ult_modules.ADown,
                ult_modules.AConv,
                ult_modules.SPPELAN,
                ult_modules.C2fAttn,
                ult_modules.C3,
                ult_modules.C3TR,
                ult_modules.C3Ghost,
                torch.nn.ConvTranspose2d,
                ult_modules.DWConvTranspose2d,
                ult_modules.C3x,
                ult_modules.RepC3,
                ult_modules.PSA,
                ult_modules.SCDown,
                ult_modules.C2fCIB,
                ult_modules.A2C2f,
                EMA,
                C2f_EMA,
                CBAM,
                LKA,
                CBAM_LKA,
            }
        )
        repeat_modules = frozenset(
            {
                ult_modules.BottleneckCSP,
                ult_modules.C1,
                ult_modules.C2,
                ult_modules.C2f,
                ult_modules.C3k2,
                ult_modules.C2fAttn,
                ult_modules.C3,
                ult_modules.C3TR,
                ult_modules.C3Ghost,
                ult_modules.C3x,
                ult_modules.RepC3,
                ult_modules.C2fPSA,
                ult_modules.C2fCIB,
                ult_modules.C2PSA,
                ult_modules.A2C2f,
                C2f_EMA,
            }
        )

        for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):
            m = (
                getattr(torch.nn, m[3:])
                if "nn." in m
                else getattr(__import__("torchvision").ops, m[16:])
                if "torchvision.ops." in m
                else ult_tasks.__dict__.get(
                    m, ult_modules.__dict__.get(m, globals().get(m))
                )
            )
            args = list(args)
            for j, a in enumerate(args):
                if isinstance(a, str):
                    with contextlib.suppress(ValueError):
                        args[j] = locals()[a] if a in locals() else ast.literal_eval(a)
            n = n_ = max(round(n * depth), 1) if n > 1 else n
            if m in base_modules:
                c1, c2 = ch[f], args[0]
                if c2 != nc:
                    c2 = make_divisible(min(c2, max_channels) * width, 8)
                args = [c1, c2, *args[1:]]
                if m in repeat_modules:
                    args.insert(2, n)
                    n = 1
            elif m is ult_modules.Concat:
                c2 = sum(ch[x] for x in f)
            elif (
                m
                in frozenset(
                    {
                        ult_modules.Detect,
                        ult_modules.Segment,
                        ult_modules.Pose,
                        ult_modules.OBB,
                    }
                )
                or "Detect" in str(m)
            ):
                ch_list = [ch[x] for x in f]
                args.append(ch_list)
                if hasattr(m, "legacy"):
                    m.legacy = legacy
            else:
                c2 = ch[f]

            if (
                m
                in frozenset(
                    {
                        ult_modules.Detect,
                        ult_modules.Segment,
                        ult_modules.Pose,
                        ult_modules.OBB,
                    }
                )
                or "Detect" in str(m)
            ):
                ch_arg = args.pop()
                m_ = m(*args, ch=ch_arg)
            else:
                m_ = (
                    torch.nn.Sequential(*(m(*args) for _ in range(n)))
                    if n > 1
                    else m(*args)
                )

            t = str(m)[8:-2].replace("__main__.", "")
            m_.np = sum(x.numel() for x in m_.parameters())
            m_.i, m_.f, m_.type = i, f, t
            save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
            layers.append(m_)
            if i == 0:
                ch = []
            ch.append(c2)
        return torch.nn.Sequential(*layers), sorted(save)

    ult_tasks.parse_model = custom_parse_model
    _REGISTERED = True


def build_birdsai_yolo11_model(model_source: str = "configs/custom_yolo11_vtuav.yaml"):
    """Register custom modules and instantiate an Ultralytics YOLO model from YAML or .pt."""
    register_custom_modules()
    from ultralytics import YOLO

    if not Path(model_source).exists():
        raise FileNotFoundError(f"Model source not found: {model_source}")
    return YOLO(model_source)
