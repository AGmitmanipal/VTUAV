import torch
import torch.nn as nn
from models.temporal_module import TemporalConsistencyModule

class TemporalLoss(nn.Module):
    """Wrapper around TemporalConsistencyModule."""
    def __init__(self):
        super().__init__()
        self.module = TemporalConsistencyModule()

    def forward(self, bbox_prev, bbox_curr, confidence):
        return self.module(bbox_prev, bbox_curr, confidence)
