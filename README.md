# ProDepth: Semantic Prototype Contrastive Learning with Conditional Depth Guidance for RGB-D Segmentation (AAAI 2027)

Official PyTorch / Lightning implementation for reproducing the main **Table 1** results of **ProDepth** on NYU Depth V2 and SUN-RGBD.

**Authors:** Cheng Qian, Ying Mao, Jiwu Cao, Siqi Lin, Jinhao Zhu, Jun Sang\*

## Main Results (Table 1)

| Model | Backbone | Params | NYU MACs | NYU mIoU | SUN MACs | SUN mIoU | Checkpoints (`v1.0.0`) |
|---|---|---:|---:|---:|---:|---:|---|
| ProDepth (no TTA) | DINOv3-S | 34.1M | 69.0G | 59.93% | 94.1G | 53.94% | [NYU](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3s_nyu.ckpt) / [SUN](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3s_sunrgbd.ckpt) |
| ProDepth (8-view TTA) | DINOv3-S | 34.1M | 835.4G | 60.65% | 1143.5G | 54.24% | [NYU](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3s_nyu.ckpt) / [SUN](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3s_sunrgbd.ckpt) |
| ProDepth (no TTA) | DINOv3-B | 91.3M | 151.1G | 63.96% | 206.3G | 56.54% | [NYU](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3b_nyu.ckpt) / [SUN](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3b_sunrgbd.ckpt) |
| ProDepth (8-view TTA) | DINOv3-B | 91.3M | 1817.1G | **64.42%** | 2478.5G | **56.77%** | [NYU](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3b_nyu.ckpt) / [SUN](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3b_sunrgbd.ckpt) |

*Single-scale RTX 4090 FP16 latency (`batch=1`, `480×640`): 13.74 ms (72.76 FPS) for DINOv3-S and 12.56 ms (79.65 FPS) for DINOv3-B.*

## Repository Structure

```text
.
├── configs/
│   ├── common.json
│   ├── nyu_prodepth_dinov3s.json
│   ├── sun_prodepth_dinov3s.json
│   ├── nyu_prodepth_dinov3b.json
│   └── sun_prodepth_dinov3b.json
├── src/
│   ├── data/
│   │   ├── datamodule.py
│   │   └── rgbd_dataset.py
│   ├── models/
│   │   ├── advanced_fusion.py
│   │   └── dino_rgbd.py
│   └── lit_module.py
├── train.py
├── test_miou.py
└── requirements.txt
```

## 1. Environment Setup

Tested with Python 3.12, PyTorch 2.6.0 (CUDA 12.4), and Lightning 2.6.5 on a single NVIDIA RTX 4090 (24 GB):

```bash
git clone https://github.com/CPSDSC-Lab/ProDepth.git
cd ProDepth
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Clone Meta's official DINOv3 repository and download the pretrained weights per Meta's license terms:

```bash
git clone https://github.com/facebookresearch/dinov3 third_party/dinov3
```

Place the official DINOv3 checkpoints under `weights/`:

```text
weights/
├── dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth
└── dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
```

## 2. Dataset Preparation

Organize NYU Depth V2 (`795/654`, 40 classes) and SUN-RGBD (`5,285/5,050`, 37 classes) as:

```text
data/
├── NYUDepthv2/
│   ├── RGB/
│   ├── Depth/
│   ├── Label/
│   ├── train.txt
│   └── test.txt
└── SUNRGBD/
    ├── RGB/
    ├── Depth/
    ├── Label/
    ├── train.txt
    └── test.txt
```

Each line in `train.txt` / `test.txt` lists either `RGB/<id>.png Label/<id>.png` or `RGB/<id>.png` (matching `Depth/<id>.png` and `Label/<id>.png` by stem). Ground-truth labels are 1-indexed with `0` mapped to ignore index `255`.

## 3. Evaluation with Released Checkpoints

Download the 4 Table 1 checkpoints and [`SHA256SUMS.txt`](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/SHA256SUMS.txt) from [Release v1.0.0](https://github.com/CPSDSC-Lab/ProDepth/releases/tag/v1.0.0) into `release_weights/` (optional integrity check: `cd release_weights && sha256sum -c SHA256SUMS.txt`):

```bash
# NYU Depth V2 — ProDepth (DINOv3-S): 59.93% (no TTA) / 60.65% (8-view TTA)
python test_miou.py --ckpt release_weights/prodepth_dinov3s_nyu.ckpt \
  --data_root data/NYUDepthv2 --val_list data/NYUDepthv2/test.txt \
  --dino_local_repo third_party/dinov3 \
  --dino_model_name weights/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth \
  --image_height 480 --image_width 640 --no-eval_tta

python test_miou.py --ckpt release_weights/prodepth_dinov3s_nyu.ckpt \
  --data_root data/NYUDepthv2 --val_list data/NYUDepthv2/test.txt \
  --dino_local_repo third_party/dinov3 \
  --dino_model_name weights/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth \
  --image_height 480 --image_width 640 --eval_tta --eval_flip --eval_scales 0.75,1.0,1.25,1.5

# SUN-RGBD — ProDepth (DINOv3-S)
python test_miou.py --ckpt release_weights/prodepth_dinov3s_sunrgbd.ckpt \
  --data_root data/SUNRGBD --val_list data/SUNRGBD/test.txt \
  --dino_local_repo third_party/dinov3 \
  --dino_model_name weights/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth \
  --image_height 530 --image_width 730 --no-eval_tta

# NYU Depth V2 — ProDepth (DINOv3-B): 63.96% (no TTA) / 64.42% (8-view TTA)
python test_miou.py --ckpt release_weights/prodepth_dinov3b_nyu.ckpt \
  --data_root data/NYUDepthv2 --val_list data/NYUDepthv2/test.txt \
  --dino_local_repo third_party/dinov3 \
  --dino_model_name weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
  --image_height 480 --image_width 640 --no-eval_tta

python test_miou.py --ckpt release_weights/prodepth_dinov3b_nyu.ckpt \
  --data_root data/NYUDepthv2 --val_list data/NYUDepthv2/test.txt \
  --dino_local_repo third_party/dinov3 \
  --dino_model_name weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
  --image_height 480 --image_width 640 --eval_tta --eval_flip --eval_scales 0.75,1.0,1.25,1.5

# SUN-RGBD — ProDepth (DINOv3-B): 56.54% (no TTA) / 56.77% (8-view TTA)
python test_miou.py --ckpt release_weights/prodepth_dinov3b_sunrgbd.ckpt \
  --data_root data/SUNRGBD --val_list data/SUNRGBD/test.txt \
  --dino_local_repo third_party/dinov3 \
  --dino_model_name weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
  --image_height 530 --image_width 730 --no-eval_tta

python test_miou.py --ckpt release_weights/prodepth_dinov3b_sunrgbd.ckpt \
  --data_root data/SUNRGBD --val_list data/SUNRGBD/test.txt \
  --dino_local_repo third_party/dinov3 \
  --dino_model_name weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
  --image_height 530 --image_width 730 --eval_tta --eval_flip --eval_scales 0.75,1.0,1.25,1.5
```

## 4. Training from Scratch

```bash
# NYU Depth V2 (DINOv3-S / DINOv3-B)
python train.py --config configs/nyu_prodepth_dinov3s.json
python train.py --config configs/nyu_prodepth_dinov3b.json

# SUN-RGBD (DINOv3-S / DINOv3-B)
python train.py --config configs/sun_prodepth_dinov3s.json
python train.py --config configs/sun_prodepth_dinov3b.json
```

All paths (`--data_root`, `--train_list`, `--val_list`, `--dino_local_repo`, `--dino_model_name`, `--save_dir`) can be overridden via CLI flags.

## Citation

```bibtex
@inproceedings{qian2027prodepth,
  title={{ProDepth}: Semantic prototype contrastive learning with conditional depth guidance for {RGB-D} segmentation},
  author={Qian, Cheng and Mao, Ying and Cao, Jiwu and Lin, Siqi and Zhu, Jinhao and Sang, Jun},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```
