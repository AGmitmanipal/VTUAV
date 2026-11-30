import torch
import torch.nn as nn
import torch.nn.functional as F
from .cross_modal_attention import CrossModalAttention

class ComplementaryImageFusion(nn.Module):
    """
    Complementary Image Fusion (CIF / CIF+) Module.
    Combines shared feature extraction, cross-modal interaction, feature concatenation,
    and symmetric representation divergence computation.
    """
    def __init__(self, in_channels, out_channels=256, use_cross_attention=True):
        super().__init__()
        self.use_cross_attention = use_cross_attention
        
        if use_cross_attention:
            self.cross_attn = CrossModalAttention(in_channels=in_channels)
            
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def compute_divergence_loss(self, f_rgb, f_ir):
        """
        Computes numerically stable symmetric KL divergence loss between RGB and Thermal representations.
        L_div = 0.5 * KL(P_rgb || P_t) + 0.5 * KL(P_t || P_rgb)
        """
        p_rgb = F.softmax(f_rgb.view(f_rgb.size(0), -1), dim=-1) + 1e-8
        p_ir = F.softmax(f_ir.view(f_ir.size(0), -1), dim=-1) + 1e-8

        kl_rgb_ir = F.kl_div(p_ir.log(), p_rgb, reduction='batchmean')
        kl_ir_rgb = F.kl_div(p_rgb.log(), p_ir, reduction='batchmean')

        return 0.5 * kl_rgb_ir + 0.5 * kl_ir_rgb

    def forward(self, f_rgb, f_ir):
        div_loss = self.compute_divergence_loss(f_rgb, f_ir)
        
        if self.use_cross_attention:
            f_rgb, f_ir = self.cross_attn(f_rgb, f_ir)

        concat_feat = torch.cat([f_rgb, f_ir], dim=1)
        f_comp = self.fuse_conv(concat_feat)

        return f_comp, div_loss
