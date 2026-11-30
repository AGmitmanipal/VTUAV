import torch
import torch.nn as nn
import torch.nn.functional as F

class TargetSegmentationHead(nn.Module):
    """
    Optional Target Segmentation Head.
    Decodes target binary mask from fused tracking features.
    """
    def __init__(self, in_channels=256, out_channels=1):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=1)
        )

    def forward(self, x, target_size=(288, 288)):
        mask_logits = self.decoder(x)
        mask_pred = F.interpolate(mask_logits, size=target_size, mode='bilinear', align_corners=False)
        return mask_pred
