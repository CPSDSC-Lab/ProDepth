import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class DepthGuidedCSFusion(nn.Module):
    """
    Depth-Guided Channel & Spatial Attention Fusion (DGCSA).
    Uses depth features to generate channel and spatial gates that modulate RGB features before fusion.
    """

    def __init__(self, channels: int):
        super().__init__()
        # Channel attention gate driven by depth features
        self.depth_channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(4, channels // 8), 1, bias=False),
            nn.GELU(),
            nn.Conv2d(max(4, channels // 8), channels, 1, bias=False),
            nn.Sigmoid(),
        )
        # Spatial attention gate driven by depth channel avg/max statistics
        self.depth_spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        # Post-gating fusion block
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        ca = self.depth_channel_gate(depth)
        rgb_ca = rgb * ca
        d_avg = depth.mean(dim=1, keepdim=True)
        d_max = depth.amax(dim=1, keepdim=True)
        sa = self.depth_spatial_gate(torch.cat([d_avg, d_max], dim=1))
        rgb_sa = rgb_ca * sa
        out = self.fuse(torch.cat([rgb_sa, depth], dim=1))
        return out
