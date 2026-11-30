import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveDecisionFusionPlus(nn.Module):
    """
    Adaptive Decision Fusion+ (ADF+) Module.
    Fuses response map R_c (complementary branch) and R_d (discriminative branch)
    using spatial & modality confidence attention.
    Normalizes fusion weights via Softmax over branch dimension: E_c + E_d ≈ 1.
    """
    def __init__(self, in_channels=1):
        super().__init__()
        self.conv_attn = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, kernel_size=1) # 2 channels for [E_c, E_d]
        )

    def forward(self, r_c, r_d):
        """
        r_c: (B, 1, H, W) response map from Complementary branch
        r_d: (B, 1, H, W) response map from Discriminative branch
        """
        concat_r = torch.cat([r_c, r_d], dim=1) # (B, 2, H, W)
        attn_logits = self.conv_attn(concat_r)   # (B, 2, H, W)
        
        # Softmax across branch dimension (dim=1) -> E_c + E_d = 1
        branch_weights = F.softmax(attn_logits, dim=1)
        
        e_c = branch_weights[:, 0:1, :, :]
        e_d = branch_weights[:, 1:2, :, :]

        r_final = e_c * r_c + e_d * r_d

        return r_final, branch_weights
