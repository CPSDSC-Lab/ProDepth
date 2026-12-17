import torch
import torch.nn as nn
import torch.nn.functional as F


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


class SobelEdge(nn.Module):
    """Differentiable Sobel edge operator for geometric/semantic boundary extraction."""

    def __init__(self):
        super().__init__()
        gx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        gy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", gx)
        self.register_buffer("sobel_y", gy)

    def forward(self, depth):
        # depth: [B, 1, H, W]
        gx = F.conv2d(depth, self.sobel_x, padding=1)
        gy = F.conv2d(depth, self.sobel_y, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        return mag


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


class BoundaryHead(nn.Module):
    """Lightweight auxiliary boundary prediction head (used during training only)."""

    def __init__(self, in_ch: int = 512, hid_ch: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, hid_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(hid_ch),
            nn.GELU(),
            nn.Conv2d(hid_ch, 1, 1),
        )

    def forward(self, rgb_feat: torch.Tensor, depth_feat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([rgb_feat, depth_feat], dim=1)
        return self.head(x)


class OhemCE(nn.Module):
    """Online Hard Example Mining Cross-Entropy Loss."""

    def __init__(self, ignore_index: int = 255, min_kept_ratio: float = 0.25):
        super().__init__()
        self.ignore_index = ignore_index
        self.min_kept_ratio = min_kept_ratio

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, ignore_index=self.ignore_index, reduction="none")
        valid_mask = target != self.ignore_index
        valid_ce = ce[valid_mask]
        if valid_ce.numel() == 0:
            return ce.mean()
        k = max(1, int(valid_ce.numel() * self.min_kept_ratio))
        threshold = torch.topk(valid_ce, k, largest=True)[0].min()
        hard_mask = (ce >= threshold) & valid_mask
        if hard_mask.sum() == 0:
            return ce[valid_mask].mean()
        return ce[hard_mask].mean()


def lovasz_grad(gt_sorted):
    """Computes gradient of the Lovasz extension w.r.t. sorted errors."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


class LovaszSoftmax(nn.Module):
    """
    Multi-class Lovasz-Softmax loss (Berman et al., CVPR 2018).
    """

    def __init__(self, ignore_index: int = 255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probas = F.softmax(logits, dim=1)
        B, C, H, W = probas.shape
        probas = probas.permute(0, 2, 3, 1).reshape(-1, C)
        labels = labels.reshape(-1)
        valid = labels != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0

        losses = []
        for c in range(C):
            fg = (labels == c).float()
            fg = fg[valid]
            pr_c = probas[valid, c]
            if fg.sum() == 0:
                continue
            if (fg == 0).sum() == 0:
                continue
            errors = (fg - pr_c).abs()
            errors_sorted, perm = torch.sort(errors, descending=True)
            fg_sorted = fg[perm]
            losses.append(torch.dot(errors_sorted, lovasz_grad(fg_sorted)))
        if len(losses) == 0:
            return logits.sum() * 0.0
        return torch.stack(losses).mean()


class BoundaryLoss(nn.Module):
    """Dice-style boundary loss using Sobel gradients on the semantic label map."""

    def __init__(self, ignore_index: int = 255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, pred_bd: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred_bd.shape[-2:] != target.shape[-2:]:
            pred_bd = F.interpolate(pred_bd, size=target.shape[-2:], mode="bilinear", align_corners=False)
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return pred_bd.sum() * 0.0
        target_f = target.unsqueeze(1).float()
        sobel = SobelEdge().to(target_f.device)
        gt_edge = sobel(target_f)
        gt_edge = gt_edge.float()
        gt_edge = (gt_edge > gt_edge.quantile(0.85)).float()
        pred = torch.sigmoid(pred_bd)
        pred = pred * valid.unsqueeze(1).float()
        gt_edge = gt_edge * valid.unsqueeze(1).float()
        inter = (pred * gt_edge).sum()
        union = pred.sum() + gt_edge.sum() + 1e-6
        return 1.0 - 2.0 * inter / union
