from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.advanced_fusion import ConvBNAct, DepthGuidedCSFusion


class DepthPyramid(nn.Module):
    def __init__(self, in_channels: int = 1, channels: Tuple[int, int, int, int] = (64, 128, 192, 256)):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.stem = nn.Sequential(
            ConvBNAct(in_channels, c1, 3, stride=2, padding=1),
            ConvBNAct(c1, c1, 3, stride=2, padding=1),
        )
        self.stage2 = nn.Sequential(ConvBNAct(c1, c2, 3, stride=2, padding=1), ConvBNAct(c2, c2, 3, padding=1))
        self.stage3 = nn.Sequential(ConvBNAct(c2, c3, 3, stride=2, padding=1), ConvBNAct(c3, c3, 3, padding=1))
        self.stage4 = nn.Sequential(ConvBNAct(c3, c4, 3, stride=2, padding=1), ConvBNAct(c4, c4, 3, padding=1))

    def forward(self, depth: torch.Tensor) -> List[torch.Tensor]:
        s1 = self.stem(depth)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        return [s1, s2, s3, s4]


class DINOBackbone(nn.Module):
    """Project DINOv3 blocks 3, 6, 9 and 12 to a four-level feature pyramid."""

    def __init__(self, model_name: str, local_repo: str):
        super().__init__()
        # ProDepth checkpoints already contain the complete RGB encoder.
        self.rgb_encoder = torch.hub.load(local_repo, model_name, source="local", pretrained=False)
        self.hierarchical_projs = nn.ModuleList(
            nn.Conv2d(self.rgb_encoder.embed_dim, channels, 1, bias=False)
            for channels in (64, 128, 192, 256)
        )

    def forward(self, rgb: torch.Tensor) -> List[torch.Tensor]:
        h, w = rgb.shape[-2:]
        pad_h, pad_w = -h % 16, -w % 16
        if pad_h or pad_w:
            rgb = F.pad(rgb, (0, pad_w, 0, pad_h), mode="replicate")
        features = self.rgb_encoder.get_intermediate_layers(
            rgb, n=[2, 5, 8, 11], reshape=True, norm=True
        )
        return [
            F.interpolate(proj(feat), size=(h // stride, w // stride), mode="bilinear", align_corners=False)
            for feat, proj, stride in zip(features, self.hierarchical_projs, (4, 8, 16, 32))
        ]


class FPNHead(nn.Module):
    def __init__(self, in_channels: Tuple[int, int, int, int], out_channels: int = 128, num_classes: int = 40):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, out_channels, kernel_size=1) for c in in_channels])
        self.smooth = nn.ModuleList([ConvBNAct(out_channels, out_channels, 3, padding=1) for _ in in_channels])
        self.fuse = ConvBNAct(out_channels * 4, out_channels, 3, padding=1)
        self.predictor = nn.Conv2d(out_channels, num_classes, kernel_size=1)

    def forward(self, feats: List[torch.Tensor], input_hw: Tuple[int, int]) -> torch.Tensor:
        lat = [layer(f) for layer, f in zip(self.lateral, feats)]
        p4 = self.smooth[3](lat[3])
        p3 = self.smooth[2](lat[2] + F.interpolate(p4, size=lat[2].shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth[1](lat[1] + F.interpolate(p3, size=lat[1].shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.smooth[0](lat[0] + F.interpolate(p2, size=lat[0].shape[-2:], mode="bilinear", align_corners=False))
        p2_u = F.interpolate(p2, size=p1.shape[-2:], mode="bilinear", align_corners=False)
        p3_u = F.interpolate(p3, size=p1.shape[-2:], mode="bilinear", align_corners=False)
        p4_u = F.interpolate(p4, size=p1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse(torch.cat([p1, p2_u, p3_u, p4_u], dim=1))
        logits = self.predictor(x)
        return F.interpolate(logits, size=input_hw, mode="bilinear", align_corners=False)


class DINORGBDSegmentor(nn.Module):
    def __init__(self, num_classes: int, dino_model_name: str, local_repo: str):
        super().__init__()
        channels = (64, 128, 192, 256)
        self.rgb_backbone = DINOBackbone(dino_model_name, local_repo)
        self.depth_backbone = DepthPyramid(channels=channels)
        self.fusion = nn.ModuleList(DepthGuidedCSFusion(c) for c in channels)
        self.decode_head = FPNHead(channels, num_classes=num_classes)

    def extract_pyramids(
        self, rgb: torch.Tensor, depth: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Return aligned features before fusion, ordered from finest to coarsest."""
        if depth.shape[1] != 1:
            depth = depth.mean(dim=1, keepdim=True)
        rgb_feats = self.rgb_backbone(rgb)
        depth_feats = self.depth_backbone(depth)
        for i, (rf, df) in enumerate(zip(rgb_feats, depth_feats)):
            if rf.shape[-2:] != df.shape[-2:]:
                depth_feats[i] = F.interpolate(df, size=rf.shape[-2:], mode="bilinear", align_corners=False)
        return rgb_feats, depth_feats

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor):
        rgb_feats, depth_feats = self.extract_pyramids(rgb, depth)
        fused = [fusion(rf, df) for fusion, rf, df in zip(self.fusion, rgb_feats, depth_feats)]
        return {"logits": self.decode_head(fused, input_hw=rgb.shape[-2:])}
