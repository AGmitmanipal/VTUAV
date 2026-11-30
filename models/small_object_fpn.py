import torch
import torch.nn as nn
import torch.nn.functional as F

class SmallObjectFPN(nn.Module):
    """
    Lightweight Feature Pyramid Network for Small/Low-Resolution Target Enhancement.
    Fuses multi-stage backbone features (C3, C4, C5) using lateral 1x1 convolutions
    and top-down upsampling to preserve spatial granularity.
    """
    def __init__(self, in_channels_list=[512, 1024, 2048], out_channels=256):
        super().__init__()
        c3_dim, c4_dim, c5_dim = in_channels_list

        self.lat_c5 = nn.Conv2d(c5_dim, out_channels, 1)
        self.lat_c4 = nn.Conv2d(c4_dim, out_channels, 1)
        self.lat_c3 = nn.Conv2d(c3_dim, out_channels, 1)

        self.smooth_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, c3, c4, c5):
        p5 = self.lat_c5(c5)
        p4 = self.lat_c4(c4) + F.interpolate(p5, size=c4.shape[2:], mode='nearest')
        p3 = self.lat_c3(c3) + F.interpolate(p4, size=c3.shape[2:], mode='nearest')

        out = self.smooth_conv(p3)
        return out
