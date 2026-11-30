import torch
import torch.nn as nn

class IoUHead(nn.Module):
    """
    IoU & Scale Estimation Head.
    Predicts bounding box offsets / IoU scores from fused tracking representations.
    """
    def __init__(self, in_channels=256, hidden_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc_bbox = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 4)  # [dx, dy, dw, dh]
        )
        self.fc_iou = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.conv(x).view(x.size(0), -1)
        pred_bbox = self.fc_bbox(feat)
        pred_iou = self.fc_iou(feat)
        return pred_bbox, pred_iou
