import argparse
import json
import os
import random

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.callbacks.progress import TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

from src.data.datamodule import RGBDDataModule
from src.lit_module import LitDINORGBD


def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Config file must contain a JSON object.")
    base_config = cfg.pop("base_config", "")
    if base_config:
        base_path = base_config
        if not os.path.isabs(base_path):
            base_path = os.path.join(os.path.dirname(config_path), base_path)
        merged = load_config(os.path.normpath(base_path))
        merged.update(cfg)
        return merged
    return cfg


class RoundedTQDMProgressBar(TQDMProgressBar):
    def get_metrics(self, trainer, pl_module):
        metrics = super().get_metrics(trainer, pl_module)
        key = "val/mIoU_pct"
        if key in metrics:
            metrics[key] = f"{float(metrics[key]):.2f}"
        key_global = "val/mIoU_global_pct"
        if key_global in metrics:
            metrics[key_global] = f"{float(metrics[key_global]):.2f}"
        if "val/mIoU" in metrics:
            metrics.pop("val/mIoU")
        if "val/mIoU_global" in metrics:
            metrics.pop("val/mIoU_global")
        return metrics


def set_seed(seed: int, deterministic: bool):
    L.seed_everything(seed, workers=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--data_root", default="data/NYUDepthv2")
    parser.add_argument("--train_list", default="data/NYUDepthv2/train.txt")
    parser.add_argument("--val_list", default="data/NYUDepthv2/test.txt")
    parser.add_argument("--num_classes", type=int, default=40)
    parser.add_argument("--image_height", type=int, default=480)
    parser.add_argument("--image_width", type=int, default=640)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--val_batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--color_jitter_prob", type=float, default=0.8)
    parser.add_argument("--blur_prob", type=float, default=0.25)
    parser.add_argument("--depth_noise_prob", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--warmup_steps", type=int, default=300)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--backbone_lr_mult", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--save_dir", default="outputs")
    parser.add_argument("--dino_model_name", default="weights/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth")
    parser.add_argument("--rgb_backbone_type", default="dinov3")
    parser.add_argument("--dino_local_repo", default="third_party/dinov3")
    parser.add_argument("--freeze_dino", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--no_pretrained", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--mock_backbone", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--precision", default="16-mixed")
    parser.add_argument("--model_summary", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fast_dev_run", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ckpt_path", default="")
    parser.add_argument("--result_json", default="")
    parser.add_argument("--exp_name", default="")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--eval_tta", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval_flip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval_scales", default="0.75,1.0,1.25,1.5")
    parser.add_argument("--eval_tta_interval", type=int, default=5)
    parser.add_argument("--use_cross_modal_contrast", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use_prototype_contrast", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use_pixel_prototype_contrast", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--xmodal_contrast_weight", type=float, default=0.1)
    parser.add_argument("--xmodal_contrast_temp", type=float, default=0.1)
    parser.add_argument("--xmodal_samples", type=int, default=512)
    parser.add_argument("--xmodal_start_epoch", type=int, default=20)
    parser.add_argument("--xmodal_weight_min", type=float, default=0.02)
    parser.add_argument("--xmodal_weight_ramp_epochs", type=int, default=20)
    parser.add_argument("--xmodal_queue_size", type=int, default=4096)
    parser.add_argument("--xmodal_use_conf_mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--xmodal_conf_thresh", type=float, default=0.6)
    parser.add_argument("--use_hierarchical", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--loss_ohem_ratio", type=float, default=0.25)
    parser.add_argument("--loss_lovasz_weight", type=float, default=0.5)
    parser.add_argument("--loss_boundary_weight", type=float, default=0.2)
    parser.add_argument("--use_depth", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fusion_mode", choices=("dgcsa", "naive"), default="dgcsa")
    parser.add_argument("--use_boundary_head", action=argparse.BooleanOptionalAction, default=True)
    return parser


def parse_args():
    parser = build_parser()
    pre_args, _ = parser.parse_known_args()
    if pre_args.config:
        cfg = load_config(pre_args.config)
        parser.set_defaults(**cfg)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed, args.deterministic)
    torch.set_float32_matmul_precision("high")
    os.makedirs(args.save_dir, exist_ok=True)
    eval_scales = tuple(float(x) for x in args.eval_scales.split(",") if x.strip())
    backbone_tag = str(args.rgb_backbone_type).strip().lower() or "dinov3"
    exp_name = args.exp_name.strip() if isinstance(args.exp_name, str) else ""
    if not exp_name:
        exp_name = backbone_tag
    log_root = os.path.join(args.save_dir, exp_name)
    os.makedirs(log_root, exist_ok=True)

    dm = RGBDDataModule(
        data_root=args.data_root,
        train_list=args.train_list,
        val_list=args.val_list,
        image_height=args.image_height,
        image_width=args.image_width,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        num_workers=args.num_workers,
        color_jitter_prob=args.color_jitter_prob,
        blur_prob=args.blur_prob,
        depth_noise_prob=args.depth_noise_prob,
    )

    model = LitDINORGBD(
        num_classes=args.num_classes,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        backbone_lr_mult=args.backbone_lr_mult,
        dino_model_name=args.dino_model_name,
        rgb_backbone_type=args.rgb_backbone_type,
        dino_local_repo=args.dino_local_repo,
        freeze_dino=args.freeze_dino,
        no_pretrained=args.no_pretrained,
        mock_backbone=args.mock_backbone,
        eval_tta=args.eval_tta,
        eval_flip=args.eval_flip,
        eval_scales=eval_scales,
        eval_tta_interval=args.eval_tta_interval,
        use_cross_modal_contrast=args.use_cross_modal_contrast,
        use_prototype_contrast=args.use_prototype_contrast,
        use_pixel_prototype_contrast=args.use_pixel_prototype_contrast,
        xmodal_contrast_weight=args.xmodal_contrast_weight,
        xmodal_contrast_temp=args.xmodal_contrast_temp,
        xmodal_samples=args.xmodal_samples,
        xmodal_start_epoch=args.xmodal_start_epoch,
        xmodal_weight_min=args.xmodal_weight_min,
        xmodal_weight_ramp_epochs=args.xmodal_weight_ramp_epochs,
        xmodal_queue_size=args.xmodal_queue_size,
        xmodal_use_conf_mask=args.xmodal_use_conf_mask,
        xmodal_conf_thresh=args.xmodal_conf_thresh,
        use_hierarchical=args.use_hierarchical,
        loss_ohem_ratio=args.loss_ohem_ratio,
        loss_lovasz_weight=args.loss_lovasz_weight,
        loss_boundary_weight=args.loss_boundary_weight,
        use_depth=args.use_depth,
        fusion_mode=args.fusion_mode,
        use_boundary_head=args.use_boundary_head,
    )
    model.example_input_array = (
        torch.zeros(1, 3, args.image_height, args.image_width),
        torch.zeros(1, 1, args.image_height, args.image_width),
    )

    tb_logger = TensorBoardLogger(save_dir=log_root, name="tb")
    csv_logger = CSVLogger(save_dir=log_root, name="csv")
    checkpoint_dir = os.path.join(log_root, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_cb = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="epoch{epoch:03d}",
        monitor="val/mIoU_global",
        mode="max",
        save_top_k=3,
        save_last=True,
    )
    lr_cb = LearningRateMonitor(logging_interval="epoch")
    enable_model_summary = bool(args.model_summary)

    callbacks = [checkpoint_cb, lr_cb]
    if not bool(args.fast_dev_run):
        callbacks.append(RoundedTQDMProgressBar())

    deterministic_mode = "warn" if args.deterministic else False
    trainer = L.Trainer(
        default_root_dir=log_root,
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        callbacks=callbacks,
        logger=[tb_logger, csv_logger],
        enable_model_summary=enable_model_summary,
        deterministic=deterministic_mode,
        log_every_n_steps=10,
        fast_dev_run=args.fast_dev_run,
        enable_progress_bar=not bool(args.fast_dev_run),
    )
    ckpt_path = args.ckpt_path if args.ckpt_path else None
    trainer.fit(model, datamodule=dm, ckpt_path=ckpt_path)
    if args.result_json:
        best_score = checkpoint_cb.best_model_score
        if best_score is None and "val/mIoU_global" in trainer.callback_metrics:
            best_score = trainer.callback_metrics["val/mIoU_global"]
        result = {
            "exp_name": exp_name,
            "rgb_backbone_type": backbone_tag,
            "best_model_path": checkpoint_cb.best_model_path,
            "best_miou_global": float(best_score.item()) if best_score is not None else None,
            "tb_log_dir": tb_logger.log_dir,
            "csv_log_dir": csv_logger.log_dir,
            "checkpoint_dir": checkpoint_dir,
        }
        with open(args.result_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
