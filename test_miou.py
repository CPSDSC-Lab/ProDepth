"""Evaluate released ProDepth checkpoints on NYU Depth V2 and SUN-RGBD."""

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.rgbd_dataset import RGBDDinoDataset
from src.models import DINORGBDSegmentor


DATASETS = {40: ("NYUDepthv2", 480, 640), 37: ("SUNRGBD", 530, 730)}
BACKBONES = {384: "dinov3_vits16plus", 768: "dinov3_vitb16"}


def load_model(ckpt_path, local_repo, model_name=None):
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    num_classes = checkpoint["hyper_parameters"]["num_classes"]
    if num_classes not in DATASETS:
        raise ValueError(f"Unsupported number of classes: {num_classes}")
    weights = {k.removeprefix("model."): v for k, v in checkpoint["state_dict"].items()}
    width = weights["rgb_backbone.rgb_encoder.patch_embed.proj.weight"].shape[0]
    arch = BACKBONES[width]
    if model_name and arch not in Path(model_name).name.lower():
        raise ValueError(f"Checkpoint requires {arch}, got {model_name}")
    model = DINORGBDSegmentor(num_classes, arch, local_repo)
    model.load_state_dict(weights, strict=True)
    return model.eval(), num_classes


def predict_with_tta(model, rgb, depth, scales, flip):
    """Average class probabilities after bringing each view back to the input grid."""
    h, w = rgb.shape[-2:]
    prob_sum = None
    views = 0
    for scale in scales:
        size = (max(32, round(h * scale)), max(32, round(w * scale)))
        rgb_s = F.interpolate(rgb, size=size, mode="bilinear", align_corners=False)
        depth_s = F.interpolate(depth, size=size, mode="bilinear", align_corners=False)
        for mirrored in ([False, True] if flip else [False]):
            if mirrored:
                logits = model(rgb_s.flip(3), depth_s.flip(3))["logits"].flip(3)
            else:
                logits = model(rgb_s, depth_s)["logits"]
            logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
            probs = logits.softmax(dim=1)
            prob_sum = probs if prob_sum is None else prob_sum + probs
            views += 1
    return (prob_sum / views).clamp_min(1e-8).log()


@torch.inference_mode()
def evaluate(model, loader, num_classes, device, precision, scales, flip):
    dtype = {"16-mixed": torch.float16, "bf16-mixed": torch.bfloat16}.get(precision)
    hist = torch.zeros(num_classes, num_classes, device=device, dtype=torch.int64)
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        depth = batch["depth"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            if scales:
                logits = predict_with_tta(model, rgb, depth, scales, flip)
            else:
                logits = model(rgb, depth)["logits"]
        pred = logits.argmax(dim=1)
        valid = label != 255
        indices = label[valid] * num_classes + pred[valid]
        counts = torch.bincount(indices, minlength=num_classes**2)
        if counts.numel() != num_classes**2:
            raise ValueError("Label IDs exceed the class count. Check the dataset and checkpoint.")
        hist += counts.view_as(hist)

    if not hist.any():
        raise ValueError("No labeled pixels found.")
    intersection = hist.diag().float()
    union = hist.sum(0).float() + hist.sum(1).float() - intersection
    return (intersection / union.clamp_min(1)).mean().item() * 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, help="Path to a ProDepth v1.0.0 checkpoint")
    parser.add_argument("--data_root", type=Path, help="Dataset root (inferred from the checkpoint by default)")
    parser.add_argument("--val_list", type=Path, help="Image list (default: <data_root>/test.txt)")
    parser.add_argument("--dino_local_repo", default="third_party/dinov3")
    parser.add_argument("--dino_model_name", help="Optional check against a DINOv3 name or weight filename")
    parser.add_argument("--image_height", type=int)
    parser.add_argument("--image_width", type=int)
    parser.add_argument("--val_batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--eval_tta", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval_flip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval_scales", default="0.75,1.0,1.25,1.5")
    parser.add_argument("--accelerator", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("16-mixed", "bf16-mixed", "32-true"))
    args = parser.parse_args()

    scales = ()
    if args.eval_tta:
        try:
            scales = tuple(float(s) for s in args.eval_scales.split(","))
        except ValueError:
            parser.error("--eval_scales expects comma-separated numbers")
        if not all(math.isfinite(s) and s > 0 for s in scales):
            parser.error("--eval_scales must contain positive finite numbers")

    if args.accelerator == "gpu" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --accelerator cpu.")
    use_gpu = args.accelerator != "cpu" and torch.cuda.is_available()
    device = torch.device("cuda" if use_gpu else "cpu")
    precision = args.precision or ("16-mixed" if use_gpu else "32-true")
    torch.set_float32_matmul_precision("high")
    model, num_classes = load_model(args.ckpt, args.dino_local_repo, args.dino_model_name)
    name, height, width = DATASETS[num_classes]
    root = args.data_root or Path("data") / name
    size = (args.image_height or height, args.image_width or width)
    dataset = RGBDDinoDataset(root, args.val_list or root / "test.txt", size)
    loader = DataLoader(dataset, batch_size=args.val_batch_size, num_workers=args.num_workers, pin_memory=use_gpu)
    print(f"{name} | {len(dataset)} images | {size[0]} x {size[1]} | {device} | {precision}")
    print(f"TTA = {args.eval_tta}, Flip = {args.eval_tta and args.eval_flip}, Scales = {scales}")
    miou = evaluate(model.to(device), loader, num_classes, device, precision, scales, args.eval_flip)
    print(f"mIoU = {miou:.4f}%")


if __name__ == "__main__":
    main()
