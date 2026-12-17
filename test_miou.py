import argparse
import inspect
import os

import lightning as L
import torch

from src.data.datamodule import RGBDDataModule
from src.lit_module import LitDINORGBD


def main():
    parser = argparse.ArgumentParser(description="Evaluate a ProDepth checkpoint on NYU Depth V2 or SUN-RGBD.")
    parser.add_argument("--ckpt", required=True, help="Path to ProDepth checkpoint (.ckpt)")
    parser.add_argument("--data_root", default="data/NYUDepthv2")
    parser.add_argument("--val_list", default="data/NYUDepthv2/test.txt")
    parser.add_argument("--dino_local_repo", default="third_party/dinov3")
    parser.add_argument(
        "--dino_model_name",
        default="weights/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
    )
    parser.add_argument("--image_height", type=int, default=480)
    parser.add_argument("--image_width", type=int, default=640)
    parser.add_argument("--val_batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--eval_tta", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval_flip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval_scales", default="0.75,1.0,1.25,1.5")
    parser.add_argument("--eval_tta_interval", type=int, default=1)
    parser.add_argument(
        "--use_prototype_contrast",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override the SPCL setting for this evaluation only. This training flag has no effect on predictions.",
    )
    parser.add_argument("--accelerator", default="gpu")
    parser.add_argument("--devices", default="1")
    parser.add_argument("--precision", default="16-mixed")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    raw_hparams = dict(ckpt.get("hyper_parameters", {}))
    raw_hparams["dino_local_repo"] = args.dino_local_repo
    raw_hparams["dino_model_name"] = args.dino_model_name
    if args.use_prototype_contrast is not None:
        raw_hparams["use_prototype_contrast"] = args.use_prototype_contrast

    # Override TTA settings uniformly from CLI arguments
    raw_hparams["eval_tta"] = args.eval_tta
    raw_hparams["eval_flip"] = args.eval_flip
    raw_hparams["eval_scales"] = tuple(float(x) for x in args.eval_scales.split(",") if x.strip())
    raw_hparams["eval_tta_interval"] = args.eval_tta_interval

    valid_keys = set(inspect.signature(LitDINORGBD.__init__).parameters.keys()) - {"self"}
    hparams = {k: v for k, v in raw_hparams.items() if k in valid_keys}

    model = LitDINORGBD(**hparams)
    print(f"Evaluation config: use_prototype_contrast={model.hparams.use_prototype_contrast}")
    training_hparams = ckpt.get("training_hyper_parameters") or {}
    if "use_prototype_contrast" in training_hparams:
        print(f"Training record: use_prototype_contrast={training_hparams['use_prototype_contrast']}")
    incompatible = model.load_state_dict(ckpt["state_dict"], strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(
            f"[Warning] Missing keys: {len(incompatible.missing_keys)}, "
            f"Unexpected keys: {len(incompatible.unexpected_keys)}"
        )

    dm = RGBDDataModule(
        data_root=args.data_root,
        train_list=args.val_list,
        val_list=args.val_list,
        image_height=args.image_height,
        image_width=args.image_width,
        batch_size=args.val_batch_size,
        val_batch_size=args.val_batch_size,
        num_workers=args.num_workers,
    )

    trainer = L.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        enable_progress_bar=False,
        logger=False,
    )
    results = trainer.validate(model, datamodule=dm)
    miou = results[0].get("val/mIoU_global_pct", results[0].get("val/mIoU_pct", 0.0))
    print(f"\n=== Result for {os.path.basename(args.ckpt)} ===")
    print(f"mIoU = {miou:.4f}%")
    print(f"TTA = {args.eval_tta}, Flip = {args.eval_flip}, Scales = {hparams['eval_scales']}")


if __name__ == "__main__":
    main()
