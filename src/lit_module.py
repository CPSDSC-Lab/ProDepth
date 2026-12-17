import math

import lightning as L
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from src.models.advanced_fusion import BoundaryLoss, LovaszSoftmax, OhemCE
from src.models.dino_rgbd import DINORGBDSegmentor


class LitDINORGBD(L.LightningModule):
    def __init__(
        self,
        num_classes: int = 40,
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
        dino_model_name: str = "weights/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
        rgb_backbone_type: str = "dinov3",
        dino_local_repo: str = "third_party/dinov3",
        freeze_dino: bool = False,
        no_pretrained: bool = False,
        mock_backbone: bool = False,
        eval_tta: bool = True,
        eval_flip: bool = True,
        eval_scales: tuple = (0.75, 1.0, 1.25, 1.5),
        eval_tta_interval: int = 1,
        warmup_steps: int = 300,
        min_lr_ratio: float = 0.1,
        backbone_lr_mult: float = 0.2,
        use_cross_modal_contrast: bool = False,
        use_prototype_contrast: bool = False,
        use_pixel_prototype_contrast: bool = False,
        xmodal_contrast_weight: float = 0.1,
        xmodal_contrast_temp: float = 0.1,
        xmodal_samples: int = 512,
        xmodal_start_epoch: int = 20,
        xmodal_weight_min: float = 0.02,
        xmodal_weight_ramp_epochs: int = 20,
        xmodal_queue_size: int = 4096,
        xmodal_use_conf_mask: bool = True,
        xmodal_conf_thresh: float = 0.6,
        use_hierarchical: bool = True,
        loss_ohem_ratio: float = 0.25,
        loss_lovasz_weight: float = 0.5,
        loss_boundary_weight: float = 0.2,
        use_depth: bool = True,
        fusion_mode: str = "dgcsa",
        use_boundary_head: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = DINORGBDSegmentor(
            num_classes=num_classes,
            dino_model_name=dino_model_name,
            rgb_backbone_type=rgb_backbone_type,
            pretrained=not no_pretrained,
            local_repo=dino_local_repo,
            freeze_rgb_backbone=freeze_dino,
            use_mock_backbone=mock_backbone,
            use_cross_modal_contrast=use_cross_modal_contrast,
            use_hierarchical=use_hierarchical,
            use_depth=use_depth,
            fusion_mode=fusion_mode,
            use_boundary_head=use_boundary_head,
        )
        self.criterion_ce = nn.CrossEntropyLoss(ignore_index=255)
        self.criterion_ohem = OhemCE(ignore_index=255, min_kept_ratio=loss_ohem_ratio)
        self.criterion_lovasz = LovaszSoftmax(ignore_index=255)
        self.criterion_boundary = BoundaryLoss(ignore_index=255)
        self.register_buffer("_val_confmat", torch.zeros(num_classes, num_classes, dtype=torch.long), persistent=False)
        self._xmodal_rgb_queue = None
        self._xmodal_depth_queue = None
        self._xmodal_queue_ptr = 0
        self._xmodal_queue_count = 0

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor):
        return self.model(rgb, depth)

    def load_state_dict(self, state_dict, strict=True):
        missing = set(self.state_dict().keys()) - set(state_dict.keys())
        if missing:
            strict = False
        return super().load_state_dict(state_dict, strict=strict)

    def _split_outputs(self, out):
        if isinstance(out, dict):
            logits = out["logits"]
            aux_logits = out.get("aux_logits", [])
            return logits, aux_logits
        return out, []

    def _compute_miou(self, logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = 255):
        pred = logits.argmax(dim=1)
        valid = labels != ignore_index
        pred = pred[valid]
        labels = labels[valid]
        if labels.numel() == 0:
            return torch.tensor(0.0, device=logits.device)
        num_classes = self.hparams.num_classes
        hist = torch.bincount(labels * num_classes + pred, minlength=num_classes * num_classes).reshape(
            num_classes, num_classes
        )
        inter = torch.diag(hist)
        union = hist.sum(1) + hist.sum(0) - inter
        iou = inter.float() / union.clamp_min(1).float()
        return iou.mean()

    def _current_xmodal_weight(self) -> float:
        if not bool(self.hparams.use_cross_modal_contrast):
            return 0.0
        max_w = float(self.hparams.xmodal_contrast_weight)
        min_w = float(self.hparams.xmodal_weight_min)
        start = int(self.hparams.xmodal_start_epoch)
        ramp = max(1, int(self.hparams.xmodal_weight_ramp_epochs))
        epoch = int(self.current_epoch)
        if epoch < start:
            return 0.0
        progress = min(1.0, float(epoch - start) / float(ramp))
        return min_w + (max_w - min_w) * progress

    def _maybe_init_xmodal_queue(self, dim: int, device: torch.device):
        qsize = max(0, int(self.hparams.xmodal_queue_size))
        if qsize <= 0:
            return
        if (
            self._xmodal_rgb_queue is None
            or self._xmodal_depth_queue is None
            or self._xmodal_rgb_queue.shape != (qsize, dim)
            or self._xmodal_rgb_queue.device != device
        ):
            self._xmodal_rgb_queue = torch.zeros(qsize, dim, device=device)
            self._xmodal_depth_queue = torch.zeros(qsize, dim, device=device)
            self._xmodal_queue_ptr = 0
            self._xmodal_queue_count = 0

    @torch.no_grad()
    def _enqueue_xmodal_pairs(self, rgb: torch.Tensor, depth: torch.Tensor):
        qsize = max(0, int(self.hparams.xmodal_queue_size))
        if qsize <= 0:
            return
        self._maybe_init_xmodal_queue(dim=rgb.shape[1], device=rgb.device)
        rgb = rgb.detach()
        depth = depth.detach()
        n = rgb.shape[0]
        if n <= 0:
            return
        if n > qsize:
            rgb = rgb[-qsize:]
            depth = depth[-qsize:]
            n = qsize
        ptr = int(self._xmodal_queue_ptr)
        first = min(qsize - ptr, n)
        self._xmodal_rgb_queue[ptr : ptr + first] = rgb[:first]
        self._xmodal_depth_queue[ptr : ptr + first] = depth[:first]
        remain = n - first
        if remain > 0:
            self._xmodal_rgb_queue[:remain] = rgb[first:]
            self._xmodal_depth_queue[:remain] = depth[first:]
        self._xmodal_queue_ptr = (ptr + n) % qsize
        self._xmodal_queue_count = min(qsize, int(self._xmodal_queue_count) + n)

    def _cross_modal_infonce_loss(self, out: dict, label: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if ("xmodal_rgb" not in out) or ("xmodal_depth" not in out):
            return self._val_confmat.new_zeros((), dtype=torch.float32)
        rgb = out["xmodal_rgb"]
        depth = out["xmodal_depth"]
        b, c, h, w = rgb.shape
        n = h * w
        if n <= 1:
            return rgb.new_zeros(())
        label_ds = F.interpolate(label.unsqueeze(1).float(), size=(h, w), mode="nearest").squeeze(1).long()
        valid = label_ds != 255
        if bool(self.hparams.xmodal_use_conf_mask):
            logits_ds = F.interpolate(logits.detach(), size=(h, w), mode="bilinear", align_corners=False)
            conf = torch.softmax(logits_ds, dim=1).amax(dim=1)
            valid = valid & (conf >= float(self.hparams.xmodal_conf_thresh))
        rgb_flat = rgb.flatten(2).transpose(1, 2).reshape(b * n, c)
        depth_flat = depth.flatten(2).transpose(1, 2).reshape(b * n, c)
        valid_idx = valid.reshape(-1).nonzero(as_tuple=False).squeeze(1)
        if valid_idx.numel() <= 1:
            return rgb.new_zeros(())
        k = min(int(self.hparams.xmodal_samples), int(valid_idx.numel()))
        if k <= 1:
            return rgb.new_zeros(())
        pick = valid_idx[torch.randperm(valid_idx.numel(), device=rgb.device)[:k]]
        rgb_sel = F.normalize(rgb_flat[pick], dim=1)
        depth_sel = F.normalize(depth_flat[pick], dim=1)
        self._maybe_init_xmodal_queue(dim=c, device=rgb.device)
        temp = float(self.hparams.xmodal_contrast_temp)
        depth_bank = depth_sel
        rgb_bank = rgb_sel
        qcount = int(self._xmodal_queue_count)
        if qcount > 0:
            depth_bank = torch.cat([depth_sel, self._xmodal_depth_queue[:qcount]], dim=0)
            rgb_bank = torch.cat([rgb_sel, self._xmodal_rgb_queue[:qcount]], dim=0)
        logits_r2d = (rgb_sel @ depth_bank.t()) / temp
        logits_d2r = (depth_sel @ rgb_bank.t()) / temp
        targets = torch.arange(k, device=rgb.device)
        loss_rgb_to_depth = F.cross_entropy(logits_r2d, targets)
        loss_depth_to_rgb = F.cross_entropy(logits_d2r, targets)
        self._enqueue_xmodal_pairs(rgb_sel, depth_sel)
        return 0.5 * (loss_rgb_to_depth + loss_depth_to_rgb)

    def _prototype_contrast_loss(self, out: dict, label: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """
        Semantic Prototype Contrastive Learning (SPCL):
        1. Compute per-class RGB and depth prototypes over high-confidence valid pixels in the batch.
        2. Prototype-level cross-modal alignment (same-class RGB and depth prototypes attract).
        3. Pixel-to-prototype alignment (both intra-modal and cross-modal).
        """
        if ("xmodal_rgb" not in out) or ("xmodal_depth" not in out):
            return self._val_confmat.new_zeros((), dtype=torch.float32)

        rgb = out["xmodal_rgb"]      # [B, C, H, W]
        depth = out["xmodal_depth"]  # [B, C, H, W]
        b, c, h, w = rgb.shape
        num_classes = self.hparams.num_classes
        device = rgb.device

        label_ds = F.interpolate(label.unsqueeze(1).float(), size=(h, w), mode="nearest").squeeze(1).long()
        valid = label_ds != 255

        if bool(self.hparams.xmodal_use_conf_mask):
            logits_ds = F.interpolate(logits.detach(), size=(h, w), mode="bilinear", align_corners=False)
            conf = torch.softmax(logits_ds, dim=1).amax(dim=1)
            valid = valid & (conf >= float(self.hparams.xmodal_conf_thresh))

        rgb_flat = rgb.flatten(2).transpose(1, 2).reshape(b * h * w, c)
        depth_flat = depth.flatten(2).transpose(1, 2).reshape(b * h * w, c)
        label_flat = label_ds.reshape(-1)
        valid_flat = valid.reshape(-1)

        rgb_protos = []
        depth_protos = []
        valid_classes = []
        for cls in range(num_classes):
            mask = valid_flat & (label_flat == cls)
            if mask.sum() == 0:
                continue
            rgb_protos.append(rgb_flat[mask].mean(dim=0))
            depth_protos.append(depth_flat[mask].mean(dim=0))
            valid_classes.append(cls)

        K = len(valid_classes)
        if K < 2:
            return rgb.new_zeros(())

        rgb_protos = torch.stack(rgb_protos, dim=0)      # [K, C]
        depth_protos = torch.stack(depth_protos, dim=0)  # [K, C]
        rgb_protos = F.normalize(rgb_protos, dim=1)
        depth_protos = F.normalize(depth_protos, dim=1)

        temp = float(self.hparams.xmodal_contrast_temp)

        # 1. Prototype-level cross-modal alignment
        logits_r2d = (rgb_protos @ depth_protos.t()) / temp  # [K, K]
        logits_d2r = (depth_protos @ rgb_protos.t()) / temp  # [K, K]
        targets = torch.arange(K, device=device)
        loss_proto_align = 0.5 * (F.cross_entropy(logits_r2d, targets) + F.cross_entropy(logits_d2r, targets))

        # 2. Pixel-to-prototype alignment
        valid_idx = valid_flat.nonzero(as_tuple=False).squeeze(1)
        max_samples = min(int(self.hparams.xmodal_samples), valid_idx.numel())
        if max_samples <= 0:
            return loss_proto_align

        pick = valid_idx[torch.randperm(valid_idx.numel(), device=device)[:max_samples]]
        rgb_sel = F.normalize(rgb_flat[pick], dim=1)
        depth_sel = F.normalize(depth_flat[pick], dim=1)
        label_sel = label_flat[pick]

        cls_to_idx = {cls: idx for idx, cls in enumerate(valid_classes)}
        proto_idx = torch.tensor([cls_to_idx[int(l.item())] for l in label_sel], device=device)

        # 2a. Intra-modal pixel-to-prototype alignment
        sim_rgb2rgb = (rgb_sel @ rgb_protos.t()) / temp
        sim_depth2depth = (depth_sel @ depth_protos.t()) / temp
        loss_pixel_intra = 0.5 * (F.cross_entropy(sim_rgb2rgb, proto_idx) + F.cross_entropy(sim_depth2depth, proto_idx))

        # 2b. Cross-modal pixel-to-prototype alignment
        sim_rgb2depth = (rgb_sel @ depth_protos.t()) / temp
        sim_depth2rgb = (depth_sel @ rgb_protos.t()) / temp
        loss_pixel_xmodal = 0.5 * (F.cross_entropy(sim_rgb2depth, proto_idx) + F.cross_entropy(sim_depth2rgb, proto_idx))

        loss_pixel = (loss_pixel_intra + loss_pixel_xmodal) * 0.5
        return loss_proto_align + loss_pixel

    def training_step(self, batch, batch_idx):
        rgb = batch["rgb"]
        depth = batch["depth"]
        label = batch["label"]
        out = self(rgb, depth)
        logits = out["logits"]
        boundary_pred = out.get("boundary")

        # Main segmentation loss: OHEM CE + Lovasz-Softmax
        loss_ohem = self.criterion_ohem(logits, label)
        loss_lovasz = self.criterion_lovasz(logits, label)
        seg_loss = loss_ohem + float(self.hparams.loss_lovasz_weight) * loss_lovasz
        total_loss = seg_loss

        self.log("train/loss_ohem", loss_ohem, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True)
        self.log("train/loss_lovasz", loss_lovasz, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True)
        self.log("train/loss_seg", seg_loss, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True)

        # Auxiliary boundary loss
        if boundary_pred is not None:
            loss_bd = self.criterion_boundary(boundary_pred, label)
            total_loss = total_loss + float(self.hparams.loss_boundary_weight) * loss_bd
            self.log("train/loss_boundary", loss_bd, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True)

        # Cross-modal contrastive loss
        if bool(self.hparams.use_cross_modal_contrast):
            use_proto = bool(getattr(self.hparams, "use_prototype_contrast", False))
            use_both = bool(getattr(self.hparams, "use_pixel_prototype_contrast", False))
            if use_proto and use_both:
                loss_pixel = self._cross_modal_infonce_loss(out, label, logits)
                loss_proto = self._prototype_contrast_loss(out, label, logits)
                contrast_loss = 0.5 * (loss_pixel + loss_proto)
                self.log("train/loss_xmodal_pixel", loss_pixel, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True)
                self.log("train/loss_xmodal_proto", loss_proto, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True)
            elif use_proto:
                contrast_loss = self._prototype_contrast_loss(out, label, logits)
            else:
                contrast_loss = self._cross_modal_infonce_loss(out, label, logits)
            xmodal_w = self._current_xmodal_weight()
            total_loss = total_loss + xmodal_w * contrast_loss
            self.log("train/loss_xmodal", contrast_loss, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True)
            self.log("train/xmodal_weight", xmodal_w, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True)

        self.log("train/loss", total_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        return total_loss

    def validation_step(self, batch, batch_idx):
        rgb = batch["rgb"]
        depth = batch["depth"]
        label = batch["label"]
        out = self(rgb, depth)
        logits = out["logits"]
        use_tta = bool(self.hparams.eval_tta) and (int(self.current_epoch) % max(1, int(self.hparams.eval_tta_interval)) == 0)
        if use_tta:
            logits_eval = self._predict_with_tta(rgb, depth)
        else:
            logits_eval = logits
        val_loss = self.criterion_ce(logits, label)
        val_miou = self._compute_miou(logits_eval, label)
        pred = logits_eval.argmax(dim=1)
        valid = label != 255
        pred = pred[valid]
        gt = label[valid]
        if gt.numel() > 0:
            n = self.hparams.num_classes
            hist = torch.bincount(gt * n + pred, minlength=n * n).reshape(n, n).to(self._val_confmat.device)
            self._val_confmat += hist.long()
        self.log("val/loss", val_loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val/mIoU", val_miou, prog_bar=False, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val/mIoU_pct", val_miou * 100.0, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return {"val_loss": val_loss.detach(), "val_miou": val_miou.detach()}

    @torch.no_grad()
    def _predict_with_tta(self, rgb: torch.Tensor, depth: torch.Tensor):
        h, w = rgb.shape[-2:]
        prob_sum = None
        n = 0
        for scale in self.hparams.eval_scales:
            sh = max(32, int(round(h * float(scale))))
            sw = max(32, int(round(w * float(scale))))
            rgb_s = torch.nn.functional.interpolate(rgb, size=(sh, sw), mode="bilinear", align_corners=False)
            dep_s = torch.nn.functional.interpolate(depth, size=(sh, sw), mode="bilinear", align_corners=False)
            out_s = self(rgb_s, dep_s)
            logits_s, _ = self._split_outputs(out_s)
            logits_s = torch.nn.functional.interpolate(logits_s, size=(h, w), mode="bilinear", align_corners=False)
            probs = torch.softmax(logits_s, dim=1)
            prob_sum = probs if prob_sum is None else prob_sum + probs
            n += 1
            if self.hparams.eval_flip:
                rgb_f = torch.flip(rgb_s, dims=[3])
                dep_f = torch.flip(dep_s, dims=[3])
                out_f = self(rgb_f, dep_f)
                logits_f, _ = self._split_outputs(out_f)
                logits_f = torch.flip(logits_f, dims=[3])
                logits_f = torch.nn.functional.interpolate(logits_f, size=(h, w), mode="bilinear", align_corners=False)
                probs_f = torch.softmax(logits_f, dim=1)
                prob_sum = prob_sum + probs_f
                n += 1
        prob_mean = prob_sum / float(max(n, 1))
        return torch.log(prob_mean.clamp_min(1e-8))

    def on_validation_epoch_start(self):
        self._val_confmat.zero_()

    def on_validation_epoch_end(self):
        conf = self._val_confmat.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(conf, op=dist.ReduceOp.SUM)
        inter = torch.diag(conf).float()
        union = conf.sum(dim=1).float() + conf.sum(dim=0).float() - inter
        miou_global = (inter / union.clamp_min(1.0)).mean()
        self.log("val/mIoU_global", miou_global, prog_bar=False, on_step=False, on_epoch=True, sync_dist=False)
        self.log("val/mIoU_global_pct", miou_global * 100.0, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)

    def configure_optimizers(self):
        """
        AdamW with layer-wise learning rate decay (0.85 per transformer block)
        and linear warmup + cosine decay schedule.
        """
        param_groups = []
        base_lr = float(self.hparams.lr)
        wd = float(self.hparams.weight_decay)
        backbone_lr_mult = float(self.hparams.backbone_lr_mult)
        decay_rate = 0.85

        num_blocks = 0
        encoder = getattr(self.model.rgb_backbone.rgb_encoder, "blocks", None)
        if isinstance(encoder, nn.ModuleList):
            num_blocks = len(encoder)

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("model.rgb_backbone.rgb_encoder.blocks") and num_blocks > 0:
                parts = name.split(".")
                try:
                    idx = parts.index("blocks")
                    block_idx = int(parts[idx + 1])
                    mult = backbone_lr_mult * (decay_rate ** (num_blocks - 1 - block_idx))
                except (ValueError, IndexError):
                    mult = backbone_lr_mult
                param_groups.append({"params": p, "lr": base_lr * mult, "weight_decay": wd})
            elif name.startswith("model.rgb_backbone"):
                param_groups.append({"params": p, "lr": base_lr * backbone_lr_mult, "weight_decay": wd})
            else:
                param_groups.append({"params": p, "lr": base_lr, "weight_decay": wd})

        optimizer = torch.optim.AdamW(param_groups)
        total_steps = max(1, int(self.trainer.estimated_stepping_batches))
        warmup_steps = max(0, min(int(self.hparams.warmup_steps), total_steps - 1))
        min_lr_ratio = float(self.hparams.min_lr_ratio)

        def lr_lambda(step: int):
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cosine = 0.5 * (1.0 + math.cos(progress * math.pi))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
