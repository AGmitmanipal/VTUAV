import torch
import torch.nn as nn
import torch.nn.functional as F

class RepresentationDivergenceLoss(nn.Module):
    """
    Symmetric KL Divergence Loss for Cross-Modal Feature Representations.
    L_div = 0.5 * KL(P_rgb || P_t) + 0.5 * KL(P_t || P_rgb)
    """
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, f_rgb, f_ir):
        p_rgb = F.softmax(f_rgb.view(f_rgb.size(0), -1), dim=-1) + self.eps
        p_ir  = F.softmax(f_ir.view(f_ir.size(0), -1), dim=-1) + self.eps

        kl_rgb_ir = F.kl_div(p_ir.log(), p_rgb, reduction='batchmean')
        kl_ir_rgb = F.kl_div(p_rgb.log(), p_ir, reduction='batchmean')

        return 0.5 * kl_rgb_ir + 0.5 * kl_ir_rgb
