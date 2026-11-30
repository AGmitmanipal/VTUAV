import torch
import torch.nn as nn
import torch.nn.functional as F

class DiscriminativeFeatureFusionPlus(nn.Module):
    """
    Discriminative Feature Fusion+ (DFF+) Module.
    Uses BOTH Channel Attention (GAP + GMP + MLP) and Spatial Attention refinement
    to calculate interpretable modality weights for visible and thermal modalities per frame.
    """
    def __init__(self, in_channels, out_channels=256, use_spatial_attention=True):
        super().__init__()
        self.use_spatial_attention = use_spatial_attention
        
        # Modality channel weight MLP
        hidden_dim = max(16, in_channels // 8)
        self.channel_mlp = nn.Sequential(
            nn.Linear(in_channels * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1)
        )

        # Spatial attention refinement
        if use_spatial_attention:
            self.spatial_conv = nn.Sequential(
                nn.Conv2d(2, 1, kernel_size=7, padding=3),
                nn.Sigmoid()
            )

        self.out_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, f_rgb, f_ir):
        b, c, h, w = f_rgb.shape

        # Global Average Pooling (GAP) & Global Max Pooling (GMP)
        gap_rgb = F.adaptive_avg_pool2d(f_rgb, 1).view(b, c)
        gmp_rgb = F.adaptive_max_pool2d(f_rgb, 1).view(b, c)
        vec_rgb = 0.5 * (gap_rgb + gmp_rgb)

        gap_ir = F.adaptive_avg_pool2d(f_ir, 1).view(b, c)
        gmp_ir = F.adaptive_max_pool2d(f_ir, 1).view(b, c)
        vec_ir = 0.5 * (gap_ir + gmp_ir)

        # Modality descriptor concatenation & MLP weights
        mod_desc = torch.cat([vec_rgb, vec_ir], dim=1) # (B, 2C)
        mod_weights = self.channel_mlp(mod_desc)       # (B, 2) -> [w_rgb, w_ir]

        w_rgb = mod_weights[:, 0].view(b, 1, 1, 1)
        w_ir  = mod_weights[:, 1].view(b, 1, 1, 1)

        # Weighted modality fusion
        f_weighted = w_rgb * f_rgb + w_ir * f_ir

        # Spatial attention refinement
        if self.use_spatial_attention:
            avg_out = torch.mean(f_weighted, dim=1, keepdim=True)
            max_out, _ = torch.max(f_weighted, dim=1, keepdim=True)
            spatial_desc = torch.cat([avg_out, max_out], dim=1)
            spatial_attn = self.spatial_conv(spatial_desc)
            f_weighted = f_weighted * spatial_attn

        f_d = self.out_conv(f_weighted)

        return f_d, mod_weights
