import os
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.advanced_fusion import ConvBNAct, DepthGuidedCSFusion, BoundaryHead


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


class MockDINO(nn.Module):
    def __init__(self, embed_dim: int = 384):
        super().__init__()
        self.embed_dim = embed_dim
        self.encoder = nn.Sequential(
            ConvBNAct(3, 64, 3, stride=2, padding=1),
            ConvBNAct(64, 128, 3, stride=2, padding=1),
            ConvBNAct(128, 256, 3, stride=2, padding=1),
            ConvBNAct(256, embed_dim, 3, stride=2, padding=1),
        )

    def forward_features(self, x: torch.Tensor):
        feat = self.encoder(x)
        b, c, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": tokens, "shape_hw": (h, w)}

    def get_intermediate_layers(self, x, n=1, reshape=False, norm=True):
        feat = self.encoder(x)
        if reshape:
            return [feat]
        return [feat.flatten(2).transpose(1, 2)]


class DINOBackbone(nn.Module):
    def __init__(
        self,
        model_name: str = "weights/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
        pretrained: bool = True,
        local_repo: str = "third_party/dinov3",
        use_mock_backbone: bool = False,
        backbone_type: str = "dinov3",
        use_hierarchical: bool = True,
    ):
        super().__init__()
        # The lightweight mock exposes one feature level rather than DINO blocks.
        self.use_hierarchical = bool(use_hierarchical and not use_mock_backbone)
        if use_mock_backbone:
            self.rgb_encoder = MockDINO(embed_dim=384)
            self.embed_dim = 384
            self.patch_size = (14, 14)
        else:
            self.rgb_encoder = self._load_backbone(model_name=model_name, pretrained=pretrained, local_repo=local_repo)
            self.embed_dim = self._infer_embed_dim()
            self.patch_size = self._get_patch_size_from_encoder()

        if self.use_hierarchical:
            # Extract intermediate features from blocks 3, 6, 9, and 12 (0-based indices 2, 5, 8, 11)
            self.hierarchical_layers = [2, 5, 8, 11]
            self.hierarchical_projs = nn.ModuleList([
                nn.Conv2d(self.embed_dim, 64, 1, bias=False),
                nn.Conv2d(self.embed_dim, 128, 1, bias=False),
                nn.Conv2d(self.embed_dim, 192, 1, bias=False),
                nn.Conv2d(self.embed_dim, 256, 1, bias=False),
            ])
            self.hierarchical_scales = [4.0, 2.0, 1.0, 0.5]
        else:
            # Single-scale fallback using final layer features + multi-scale projections
            self.rgb_proj = nn.Conv2d(self.embed_dim, 256, kernel_size=1)
            self.rgb_scale_convs = nn.ModuleList(
                [
                    ConvBNAct(256, 64, 3, padding=1),
                    ConvBNAct(256, 128, 3, padding=1),
                    ConvBNAct(256, 192, 3, padding=1),
                    ConvBNAct(256, 256, 3, padding=1),
                ]
            )

    def _infer_arch_from_weights(self, weights_path: str) -> str:
        name = os.path.basename(weights_path).lower()
        arch_candidates = [
            "dinov3_vits16plus",
            "dinov3_vits16",
            "dinov3_vitb16",
            "dinov3_vitl16",
            "dinov3_vith16plus",
            "dinov3_vit7b16",
        ]
        for arch in arch_candidates:
            if arch in name:
                return arch
        suffix_map = {
            "vits16plus": "dinov3_vits16plus",
            "vits16": "dinov3_vits16",
            "vitb16": "dinov3_vitb16",
            "vitl16": "dinov3_vitl16",
            "vith16plus": "dinov3_vith16plus",
            "vit7b16": "dinov3_vit7b16",
        }
        for key, arch in suffix_map.items():
            if key in name:
                return arch
        raise ValueError(f"Could not infer DINOv3 architecture from weight filename: {weights_path}")

    def _extract_state_dict(self, checkpoint_obj):
        if isinstance(checkpoint_obj, dict):
            for key in ("state_dict", "model", "teacher", "student"):
                if key in checkpoint_obj and isinstance(checkpoint_obj[key], dict):
                    return checkpoint_obj[key]
            return checkpoint_obj
        raise RuntimeError("Unsupported checkpoint format; expected a state_dict or dict containing state_dict.")

    def _load_state_dict_flexible(self, model: nn.Module, weights_path: str):
        ckpt = torch.load(weights_path, map_location="cpu")
        state_dict = self._extract_state_dict(ckpt)
        cleaned = {}
        for key, val in state_dict.items():
            new_key = key
            for prefix in ("module.", "backbone.", "teacher.", "student."):
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
            cleaned[new_key] = val
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        if len(unexpected) > 0:
            raise RuntimeError(f"Failed to load backbone weights; unexpected keys: {unexpected[:5]}")
        if len(missing) > 0:
            raise RuntimeError(f"Failed to load backbone weights; missing keys: {missing[:5]}")

    def _load_backbone(self, model_name: str, pretrained: bool, local_repo: str):
        name = str(model_name).strip()
        weights_path = name if os.path.isfile(name) or name.lower().endswith(".pth") else ""
        arch_name = self._infer_arch_from_weights(weights_path) if weights_path else name
        if "dinov3" not in arch_name.lower():
            raise ValueError(f"Only DINOv3 architectures are supported, got: {arch_name}")
        if not local_repo:
            raise RuntimeError("Specify --dino_local_repo pointing to a local clone of facebookresearch/dinov3.")
        if not os.path.isdir(local_repo):
            raise RuntimeError(f"Invalid --dino_local_repo directory: {local_repo}")
        if weights_path and not os.path.isfile(weights_path):
            raise RuntimeError(f"Backbone weight file not found: {weights_path}")
        if weights_path:
            try:
                return torch.hub.load(local_repo, arch_name, source="local", weights=weights_path)
            except TypeError:
                model = torch.hub.load(local_repo, arch_name, source="local", pretrained=False)
                self._load_state_dict_flexible(model, weights_path)
                return model
        return torch.hub.load(local_repo, arch_name, source="local", pretrained=pretrained)

    def _infer_embed_dim(self) -> int:
        if hasattr(self.rgb_encoder, "hidden_dim"):
            return int(self.rgb_encoder.hidden_dim)
        if hasattr(self.rgb_encoder, "embed_dim"):
            return int(self.rgb_encoder.embed_dim)
        if hasattr(self.rgb_encoder, "num_features"):
            return int(self.rgb_encoder.num_features)
        if hasattr(self.rgb_encoder, "norm") and hasattr(self.rgb_encoder.norm, "normalized_shape"):
            ns = self.rgb_encoder.norm.normalized_shape
            return int(ns[-1]) if isinstance(ns, tuple) else int(ns)
        return 384

    def _get_patch_size_from_encoder(self) -> Tuple[int, int]:
        if hasattr(self.rgb_encoder, "patch_size"):
            patch = self.rgb_encoder.patch_size
        elif hasattr(self.rgb_encoder, "patch_embed") and hasattr(self.rgb_encoder.patch_embed, "patch_size"):
            patch = self.rgb_encoder.patch_embed.patch_size
        else:
            patch = (14, 14)
        if isinstance(patch, tuple):
            return int(patch[0]), int(patch[1])
        return int(patch), int(patch)

    def _tokens_to_feature_map(self, x: torch.Tensor, tokens: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
        b, n, c = tokens.shape
        ph, pw = self.patch_size
        h = x.shape[-2] // ph
        w = x.shape[-1] // pw
        if h * w != n:
            h, w = out_hw
        if h * w != n:
            h = int(n**0.5)
            w = max(1, n // max(1, h))
        return tokens.transpose(1, 2).reshape(b, c, h, w).contiguous()

    def _select_patch_tokens(self, rgb: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3:
            return tokens
        ph, pw = self.patch_size
        expected = (rgb.shape[-2] // ph) * (rgb.shape[-1] // pw)
        n = tokens.shape[1]
        if n == expected:
            return tokens
        if n > expected and expected > 0:
            return tokens[:, -expected:, :]
        return tokens

    def _single_scale_pyramid(self, rgb: torch.Tensor) -> List[torch.Tensor]:
        """Fallback: construct a multi-scale pyramid from final-layer patch tokens."""
        orig_h, orig_w = rgb.shape[-2:]
        ph, pw = self.patch_size
        pad_h = (ph - (orig_h % ph)) % ph
        pad_w = (pw - (orig_w % pw)) % pw
        if pad_h > 0 or pad_w > 0:
            rgb = F.pad(rgb, (0, pad_w, 0, pad_h), mode="replicate")
        feats = self.rgb_encoder.forward_features(rgb)
        if isinstance(feats, dict):
            if "x_norm_patchtokens" in feats:
                tokens = feats["x_norm_patchtokens"]
            elif "x_prenorm" in feats:
                tokens = self._select_patch_tokens(rgb, feats["x_prenorm"])
            elif "last_hidden_state" in feats:
                tokens = self._select_patch_tokens(rgb, feats["last_hidden_state"])
            else:
                raise RuntimeError("Missing patch tokens in DINO forward_features output.")
            out_hw = feats.get("shape_hw", (int(tokens.shape[1] ** 0.5), int(tokens.shape[1] ** 0.5)))
        elif torch.is_tensor(feats):
            tokens = self._select_patch_tokens(rgb, feats)
            out_hw = (int(tokens.shape[1] ** 0.5), int(tokens.shape[1] ** 0.5))
        else:
            raise RuntimeError("Unsupported DINO backbone output format.")
        rgb_f = self._tokens_to_feature_map(rgb, tokens, out_hw=out_hw)
        rgb_f = self.rgb_proj(rgb_f)
        h, w = orig_h, orig_w
        target_sizes = [(h // 4, w // 4), (h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32)]
        pyramid = []
        for size, conv in zip(target_sizes, self.rgb_scale_convs):
            f = F.interpolate(rgb_f, size=size, mode="bilinear", align_corners=False)
            pyramid.append(conv(f))
        return pyramid

    def _hierarchical_pyramid(self, rgb: torch.Tensor) -> List[torch.Tensor]:
        """Build a 4-stage feature pyramid from intermediate DINOv3 blocks."""
        orig_h, orig_w = rgb.shape[-2:]
        ph, pw = self.patch_size
        pad_h = (ph - (orig_h % ph)) % ph
        pad_w = (pw - (orig_w % pw)) % pw
        if pad_h > 0 or pad_w > 0:
            rgb = F.pad(rgb, (0, pad_w, 0, pad_h), mode="replicate")

        if not hasattr(self.rgb_encoder, "get_intermediate_layers"):
            return self._single_scale_pyramid(rgb)

        inter_feats = self.rgb_encoder.get_intermediate_layers(
            rgb, n=self.hierarchical_layers, reshape=True, norm=True
        )
        if len(inter_feats) != len(self.hierarchical_projs):
            return self._single_scale_pyramid(rgb)

        target_sizes = [
            (orig_h // 4, orig_w // 4),
            (orig_h // 8, orig_w // 8),
            (orig_h // 16, orig_w // 16),
            (orig_h // 32, orig_w // 32),
        ]
        pyramid = []
        for feat, proj, size in zip(inter_feats, self.hierarchical_projs, target_sizes):
            f = proj(feat)
            f = F.interpolate(f, size=size, mode="bilinear", align_corners=False)
            pyramid.append(f)
        return pyramid

    def forward(self, rgb: torch.Tensor) -> List[torch.Tensor]:
        if self.use_hierarchical:
            return self._hierarchical_pyramid(rgb)
        return self._single_scale_pyramid(rgb)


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
    def __init__(
        self,
        num_classes: int,
        dino_model_name: str = "weights/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
        pretrained: bool = True,
        local_repo: str = "third_party/dinov3",
        freeze_rgb_backbone: bool = True,
        use_mock_backbone: bool = False,
        rgb_backbone_type: str = "dinov3",
        use_cross_modal_contrast: bool = False,
        contrast_dim: int = 128,
        use_hierarchical: bool = True,
        use_depth: bool = True,
        fusion_mode: str = "dgcsa",
        use_boundary_head: bool = True,
    ):
        super().__init__()
        self.use_cross_modal_contrast = bool(use_cross_modal_contrast)
        self.use_depth = bool(use_depth)
        self.fusion_mode = str(fusion_mode).lower()
        self.use_boundary_head = bool(use_boundary_head)
        if self.fusion_mode not in {"dgcsa", "naive"}:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")
        self.rgb_backbone = DINOBackbone(
            model_name=dino_model_name,
            pretrained=pretrained,
            local_repo=local_repo,
            use_mock_backbone=use_mock_backbone,
            backbone_type=rgb_backbone_type,
            use_hierarchical=use_hierarchical,
        )
        if self.use_depth:
            self.depth_backbone = DepthPyramid(in_channels=1, channels=(64, 128, 192, 256))
            if self.fusion_mode == "dgcsa":
                self.fusion = nn.ModuleList([
                    DepthGuidedCSFusion(64),
                    DepthGuidedCSFusion(128),
                    DepthGuidedCSFusion(192),
                    DepthGuidedCSFusion(256),
                ])
            else:
                self.fusion = None
            self.boundary_head = (
                BoundaryHead(in_ch=256 + 256, hid_ch=128)
                if self.use_boundary_head
                else None
            )
        else:
            self.depth_backbone = None
            self.fusion = None
            self.boundary_head = None
        self.decode_head = FPNHead(in_channels=(64, 128, 192, 256), out_channels=128, num_classes=num_classes)
        if self.use_cross_modal_contrast:
            self.rgb_contrast_proj = nn.Conv2d(256, contrast_dim, kernel_size=1, bias=False)
            self.depth_contrast_proj = nn.Conv2d(256, contrast_dim, kernel_size=1, bias=False)
        if freeze_rgb_backbone:
            for p in self.rgb_backbone.parameters():
                p.requires_grad = False

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor):
        if depth.shape[1] != 1:
            depth = depth.mean(dim=1, keepdim=True)
        rgb_feats = self.rgb_backbone(rgb)
        if not self.use_depth:
            main_logits = self.decode_head(rgb_feats, input_hw=(rgb.shape[-2], rgb.shape[-1]))
            out = {"logits": main_logits, "aux_logits": [], "boundary": None}
            if self.use_cross_modal_contrast:
                rgb_token = F.normalize(self.rgb_contrast_proj(rgb_feats[-1]), dim=1)
                depth_token = F.normalize(self.depth_contrast_proj(rgb_feats[-1]), dim=1)
                out["xmodal_rgb"] = rgb_token
                out["xmodal_depth"] = depth_token
            return out
        depth_feats = self.depth_backbone(depth)
        aligned_depth_feats = []
        for rf, df in zip(rgb_feats, depth_feats):
            if rf.shape[-2:] != df.shape[-2:]:
                df = F.interpolate(df, size=rf.shape[-2:], mode="bilinear", align_corners=False)
            aligned_depth_feats.append(df)
        if self.fusion_mode == "dgcsa":
            fused = [f(rf, df) for f, rf, df in zip(self.fusion, rgb_feats, aligned_depth_feats)]
        else:
            fused = [rf + df for rf, df in zip(rgb_feats, aligned_depth_feats)]
        main_logits = self.decode_head(fused, input_hw=(rgb.shape[-2], rgb.shape[-1]))
        boundary_pred = (
            self.boundary_head(rgb_feats[-1], aligned_depth_feats[-1])
            if self.boundary_head is not None
            else None
        )
        out = {"logits": main_logits, "aux_logits": [], "boundary": boundary_pred}
        if self.use_cross_modal_contrast:
            rgb_token = F.normalize(self.rgb_contrast_proj(rgb_feats[-1]), dim=1)
            depth_token = F.normalize(self.depth_contrast_proj(aligned_depth_feats[-1]), dim=1)
            out["xmodal_rgb"] = rgb_token
            out["xmodal_depth"] = depth_token
        return out
