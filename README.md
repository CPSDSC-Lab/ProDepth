# ProDepth: Semantic Prototype Contrastive Learning with Conditional Depth Guidance for RGB-D Segmentation (AAAI 2027)

Official PyTorch inference and mIoU evaluation code for **ProDepth** on NYU Depth V2 and SUN-RGBD. The repository includes the segmentation model, four inference checkpoints and the [Boundary Head and SPCL architecture](#auxiliary-architecture).

**Authors:** Cheng Qian, Ying Mao, Jiwu Cao, Siqi Lin, Jinhao Zhu, Jun Sang\*

## Results reported in Table 1

| Model | Backbone | Params | NYU MACs | NYU mIoU | SUN MACs | SUN mIoU | Checkpoints (`v1.0.0`) |
|---|---|---:|---:|---:|---:|---:|---|
| ProDepth (no TTA) | DINOv3-S | 34.1M | 69.0G | 59.93% | 94.1G | 53.94% | [NYU](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3s_nyu.ckpt) / [SUN](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3s_sunrgbd.ckpt) |
| ProDepth (8-view TTA) | DINOv3-S | 34.1M | 835.4G | 60.65% | 1143.5G | 54.24% | [NYU](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3s_nyu.ckpt) / [SUN](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3s_sunrgbd.ckpt) |
| ProDepth (no TTA) | DINOv3-B | 91.3M | 151.1G | 63.96% | 206.3G | 56.54% | [NYU](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3b_nyu.ckpt) / [SUN](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3b_sunrgbd.ckpt) |
| ProDepth (8-view TTA) | DINOv3-B | 91.3M | 1817.1G | **64.42%** | 2478.5G | **56.77%** | [NYU](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3b_nyu.ckpt) / [SUN](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/prodepth_dinov3b_sunrgbd.ckpt) |

*Single-scale RTX 4090 FP16 latency (`batch=1`, `480×640`): 13.74 ms (72.76 FPS) for DINOv3-S and 12.56 ms (79.65 FPS) for DINOv3-B.*

## Auxiliary architecture

The [segmentation model](src/models/dino_rgbd.py) aligns four levels of RGB and depth features, fuses each pair with DGCSA and decodes the fused pyramid with an FPN. Both [auxiliary heads](src/models/auxiliary.py) take the **coarsest aligned RGB and depth features before fusion**. Each input has shape `[B, 256, h, w]`, with a `15 × 20` grid for a `480 × 640` image.

| Branch | Operations | Output |
| --- | --- | --- |
| `BoundaryHead` | Concatenate RGB and depth (512 channels) → 3×3 convolution (128 channels) → batch normalization → GELU → 1×1 convolution | Boundary logits `[B, 1, h, w]` |
| `SPCLHead` | Apply a separate bias-free 1×1 convolution to each modality, then L2-normalize each spatial location across channels | RGB and depth embeddings, each `[B, 128, h, w]` |

In Semantic Prototype Contrastive Learning (SPCL), a class prototype summarizes the pixel embeddings of one semantic class across a batch, separately for RGB and depth. SPCL aligns corresponding prototypes across modalities and relates pixels to class prototypes within and across modalities. The public `SPCLHead` returns the two embedding maps.

**The auxiliary heads are provided for architecture inspection only.** They are independent PyTorch modules with randomly initialized weights. The segmentation forward pass skips both heads, and the v1.0.0 checkpoints contain only inference weights. The training pipeline and loss functions are outside the scope of this release.

### Check the auxiliary output shapes

Run this example from the repository root after installing the dependencies. It uses synthetic features and requires no checkpoint.

```python
import torch
from src.models import BoundaryHead, SPCLHead

rgb = torch.randn(1, 256, 15, 20)
depth = torch.randn_like(rgb)
boundary = BoundaryHead().eval()
spcl = SPCLHead().eval()

with torch.inference_mode():
    edges = boundary(rgb, depth)
    rgb_emb, depth_emb = spcl(rgb, depth)

assert edges.shape == (1, 1, 15, 20)
assert rgb_emb.shape == depth_emb.shape == (1, 128, 15, 20)
```

To inspect real features from a loaded segmentor, call `rgb_levels, depth_levels = model.extract_pyramids(rgb_image, depth_map)`. Pass `rgb_levels[-1]` and `depth_levels[-1]` to the two heads on the same device.

## Setup

We tested the evaluation code with Python 3.12, PyTorch 2.6.0 (CUDA 12.4) and an NVIDIA RTX 4090. The evaluator also supports CPU inference.

```bash
git clone https://github.com/CPSDSC-Lab/ProDepth.git
cd ProDepth
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
git clone https://github.com/facebookresearch/dinov3 third_party/dinov3
```

ProDepth uses the [official DINOv3 implementation](https://github.com/facebookresearch/dinov3). Follow Meta’s DINOv3 license terms. Each ProDepth checkpoint contains the RGB encoder weights, so no separate backbone download is needed.

## Evaluation data

Prepare the test split of the dataset you want to evaluate. The examples below show one RGB image, its aligned depth map and its semantic label map for each dataset.

```text
data/
├── NYUDepthv2/
│   ├── RGB/0.jpg
│   ├── Depth/0.png
│   ├── Label/0.png
│   └── test.txt
└── SUNRGBD/
    ├── RGB/test_0.jpg
    ├── Depth/test_0.png
    ├── labels/test_0.png
    └── test.txt
```

Each line in `test.txt` contains an RGB path and a label path relative to the dataset root, separated by whitespace. For example, use `RGB/0.jpg Label/0.png` for NYU Depth V2 or `RGB/test_0.jpg labels/test_0.png` for SUN-RGBD. If the label path is omitted, the evaluator uses `Label/<stem>.png`. It reads depth from `Depth/<stem>.png` as 8-bit grayscale.

Labels start at 1. The evaluator ignores pixels labeled 0 and computes mIoU from the confusion matrix accumulated over the entire split.

## Evaluate a checkpoint

Download the checkpoint for your model and dataset from [Release v1.0.0](https://github.com/CPSDSC-Lab/ProDepth/releases/tag/v1.0.0) into `release_weights/`. To verify all four downloads, save [SHA256SUMS.txt](https://github.com/CPSDSC-Lab/ProDepth/releases/download/v1.0.0/SHA256SUMS.txt) in the same directory and run `sha256sum -c SHA256SUMS.txt` there.

Run the matching command from the repository root for single-scale evaluation.

```bash
# NYU Depth V2, 40 classes, 480 × 640
python test_miou.py --ckpt release_weights/prodepth_dinov3s_nyu.ckpt --no-eval_tta
python test_miou.py --ckpt release_weights/prodepth_dinov3b_nyu.ckpt --no-eval_tta

# SUN-RGBD, 37 classes, 530 × 730
python test_miou.py --ckpt release_weights/prodepth_dinov3s_sunrgbd.ckpt --no-eval_tta
python test_miou.py --ckpt release_weights/prodepth_dinov3b_sunrgbd.ckpt --no-eval_tta
```

Omit `--no-eval_tta` for eight-view test-time augmentation (TTA). The evaluator averages the class probabilities at four scales (0.75, 1.0, 1.25 and 1.5) with and without a horizontal flip.

```bash
python test_miou.py --ckpt release_weights/prodepth_dinov3s_nyu.ckpt --eval_tta
```

The checkpoint determines the backbone, default dataset root and image size. Use `--data_root`, `--val_list` or `--dino_local_repo` for custom paths. The default precision is mixed FP16 on CUDA and FP32 on CPU. Use `--val_batch_size 1` to reduce GPU memory use. Run `python test_miou.py --help` for all options.

## Citation

```bibtex
@inproceedings{qian2027prodepth,
  title={{ProDepth}: Semantic prototype contrastive learning with conditional depth guidance for {RGB-D} segmentation},
  author={Qian, Cheng and Mao, Ying and Cao, Jiwu and Lin, Siqi and Zhu, Jinhao and Sang, Jun},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```
