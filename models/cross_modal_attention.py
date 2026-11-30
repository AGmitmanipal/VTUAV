import torch
import torch.nn as nn

class CrossModalAttention(nn.Module):
    """
    Lightweight Cross-Modal Attention Block.
    RGB queries Thermal and Thermal queries RGB to extract shared and complementary features.
    """
    def __init__(self, in_channels, dim_key=64, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.dim_key = dim_key
        
        self.q_rgb = nn.Conv2d(in_channels, dim_key * num_heads, 1)
        self.k_ir  = nn.Conv2d(in_channels, dim_key * num_heads, 1)
        self.v_ir  = nn.Conv2d(in_channels, in_channels, 1)

        self.q_ir  = nn.Conv2d(in_channels, dim_key * num_heads, 1)
        self.k_rgb = nn.Conv2d(in_channels, dim_key * num_heads, 1)
        self.v_rgb = nn.Conv2d(in_channels, in_channels, 1)

        self.out_rgb = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.out_ir = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.scale = dim_key ** -0.5

    def forward(self, f_rgb, f_ir):
        b, c, h, w = f_rgb.shape
        n_spatial = h * w

        # RGB queries IR
        q_r = self.q_rgb(f_rgb).view(b, self.num_heads, self.dim_key, n_spatial).transpose(2, 3) # (B, H, N, D)
        k_i = self.k_ir(f_ir).view(b, self.num_heads, self.dim_key, n_spatial)                    # (B, H, D, N)
        v_i = self.v_ir(f_ir).view(b, self.num_heads, c // self.num_heads, n_spatial).transpose(2, 3)

        attn_r2i = torch.matmul(q_r, k_i) * self.scale
        attn_r2i = torch.softmax(attn_r2i, dim=-1)
        f_r_attended = torch.matmul(attn_r2i, v_i).transpose(2, 3).contiguous().view(b, c, h, w)
        f_rgb_out = self.out_rgb(f_rgb + f_r_attended)

        # IR queries RGB
        q_i = self.q_ir(f_ir).view(b, self.num_heads, self.dim_key, n_spatial).transpose(2, 3)
        k_r = self.k_rgb(f_rgb).view(b, self.num_heads, self.dim_key, n_spatial)
        v_r = self.v_rgb(f_rgb).view(b, self.num_heads, c // self.num_heads, n_spatial).transpose(2, 3)

        attn_i2r = torch.matmul(q_i, k_r) * self.scale
        attn_i2r = torch.softmax(attn_i2r, dim=-1)
        f_i_attended = torch.matmul(attn_i2r, v_r).transpose(2, 3).contiguous().view(b, c, h, w)
        f_ir_out = self.out_ir(f_ir + f_i_attended)

        return f_rgb_out, f_ir_out
