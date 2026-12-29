"""Auxiliary branches operating on the aligned RGB and depth features before fusion."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundaryHead(nn.Module):
    """Predict one boundary logit per location on the coarsest feature grid."""

    def __init__(self, in_channels: int = 256, hidden_channels: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(2 * in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat((rgb, depth), dim=1))


class SPCLHead(nn.Module):
    """Project each modality into the SPCL embedding space and normalize per pixel."""

    def __init__(self, in_channels: int = 256, embedding_dim: int = 128):
        super().__init__()
        self.rgb_contrast_proj = nn.Conv2d(in_channels, embedding_dim, kernel_size=1, bias=False)
        self.depth_contrast_proj = nn.Conv2d(in_channels, embedding_dim, kernel_size=1, bias=False)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the RGB and depth embeddings, each shaped [B, embedding_dim, h, w]."""
        rgb_embedding = F.normalize(self.rgb_contrast_proj(rgb), dim=1)
        depth_embedding = F.normalize(self.depth_contrast_proj(depth), dim=1)
        return rgb_embedding, depth_embedding
