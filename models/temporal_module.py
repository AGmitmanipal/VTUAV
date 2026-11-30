import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalConsistencyModule(nn.Module):
    """
    Confidence-Aware Temporal Consistency Loss Module.
    Penalizes unrealistic inter-frame displacement and scale variance unless tracking confidence is low.
    """
    def __init__(self, displacement_weight=1.0, scale_weight=1.0):
        super().__init__()
        self.displacement_weight = displacement_weight
        self.scale_weight = scale_weight

    def forward(self, bbox_prev, bbox_curr, confidence):
        """
        bbox_prev: (B, 4) [x, y, w, h]
        bbox_curr: (B, 4) [x, y, w, h]
        confidence: (B, 1) confidence score [0, 1]
        """
        center_prev = bbox_prev[:, :2] + bbox_prev[:, 2:] / 2.0
        center_curr = bbox_curr[:, :2] + bbox_curr[:, 2:] / 2.0

        center_dist = torch.norm(center_curr - center_prev, dim=-1)
        scale_diff = torch.norm(torch.log(bbox_curr[:, 2:] / (bbox_prev[:, 2:] + 1e-6)), dim=-1)

        # Scale loss by tracking confidence (low confidence reduces loss weight)
        conf_weight = confidence.squeeze(-1).clamp(0.0, 1.0)
        
        l_temp = conf_weight * (self.displacement_weight * center_dist + self.scale_weight * scale_diff)
        return l_temp.mean()
