import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class RGBDDatasetConfig:
    data_root: str
    train_list: str
    val_list: str
    rgb_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    rgb_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    image_size: Tuple[int, int] = (480, 640)
    train_scales: Tuple[float, ...] = (0.75, 1.0, 1.25, 1.5)
    color_jitter_prob: float = 0.8
    blur_prob: float = 0.25
    depth_noise_prob: float = 0.5


def _read_split_file(file_path: str) -> List[Tuple[str, str]]:
    pairs = []
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    for line in lines:
        parts = line.split()
        if len(parts) >= 2:
            rgb_rel, gt_rel = parts[0], parts[1]
        else:
            rgb_rel = parts[0]
            stem = os.path.splitext(os.path.basename(rgb_rel))[0]
            gt_rel = f"Label/{stem}.png"
        pairs.append((rgb_rel, gt_rel))
    return pairs


def _normalize_rgb(x: np.ndarray, mean: Tuple[float, float, float], std: Tuple[float, float, float]) -> np.ndarray:
    x = x.astype(np.float32) / 255.0
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    return (x - mean_arr) / std_arr


class RGBDDinoDataset(Dataset):
    def __init__(self, cfg: RGBDDatasetConfig, split: str = "train"):
        self.cfg = cfg
        self.split = split
        split_file = cfg.train_list if split == "train" else cfg.val_list
        self.samples = _read_split_file(split_file)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_train(self, rgb: np.ndarray, depth: np.ndarray, gt: np.ndarray):
        if random.random() < self.cfg.color_jitter_prob:
            rgb = self._color_jitter(rgb)
        if random.random() < self.cfg.blur_prob:
            k = random.choice([3, 5])
            rgb = cv2.GaussianBlur(rgb, (k, k), 0)
        if random.random() < self.cfg.depth_noise_prob:
            depth = self._depth_augment(depth)
        if random.random() > 0.5:
            rgb = cv2.flip(rgb, 1)
            depth = cv2.flip(depth, 1)
            gt = cv2.flip(gt, 1)
        scale = random.choice(self.cfg.train_scales)
        new_h = max(32, int(rgb.shape[0] * scale))
        new_w = max(32, int(rgb.shape[1] * scale))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        depth = cv2.resize(depth, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        gt = cv2.resize(gt, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        crop_h, crop_w = self.cfg.image_size
        pad_h = max(crop_h - new_h, 0)
        pad_w = max(crop_w - new_w, 0)
        if pad_h > 0 or pad_w > 0:
            rgb = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            depth = cv2.copyMakeBorder(depth, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
            gt = cv2.copyMakeBorder(gt, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
            new_h, new_w = rgb.shape[:2]
        top = random.randint(0, new_h - crop_h)
        left = random.randint(0, new_w - crop_w)
        rgb = rgb[top : top + crop_h, left : left + crop_w]
        depth = depth[top : top + crop_h, left : left + crop_w]
        gt = gt[top : top + crop_h, left : left + crop_w]
        return rgb, depth, gt

    def _color_jitter(self, rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hue_shift = random.uniform(-8.0, 8.0)
        sat_scale = random.uniform(0.85, 1.15)
        val_scale = random.uniform(0.85, 1.15)
        hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180.0
        hsv[..., 1] = np.clip(hsv[..., 1] * sat_scale, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * val_scale, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
        contrast = random.uniform(0.85, 1.15)
        brightness = random.uniform(-12.0, 12.0)
        out = np.clip(out * contrast + brightness, 0, 255)
        return out.astype(np.uint8)

    def _depth_augment(self, depth: np.ndarray) -> np.ndarray:
        d = depth.astype(np.float32)
        mul = random.uniform(0.9, 1.1)
        add = random.uniform(-8.0, 8.0)
        noise = np.random.normal(0.0, random.uniform(1.0, 4.0), size=d.shape).astype(np.float32)
        d = d * mul + add + noise
        return np.clip(d, 0, 255).astype(np.uint8)

    def _resize_eval(self, rgb: np.ndarray, depth: np.ndarray, gt: np.ndarray):
        h, w = self.cfg.image_size
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
        return rgb, depth, gt

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rgb_rel, gt_rel = self.samples[idx]
        stem = os.path.splitext(os.path.basename(rgb_rel))[0]
        rgb_path = os.path.join(self.cfg.data_root, rgb_rel)
        gt_path = os.path.join(self.cfg.data_root, gt_rel)
        depth_path = os.path.join(self.cfg.data_root, "Depth", f"{stem}.png")

        rgb = cv2.cvtColor(cv2.imread(rgb_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        if depth is None:
            depth = np.zeros_like(rgb[:, :, 0], dtype=np.uint8)
        if gt is None:
            gt = np.zeros_like(rgb[:, :, 0], dtype=np.uint8)
            gt[:] = 255

        if self.split == "train":
            rgb, depth, gt = self._augment_train(rgb, depth, gt)
        else:
            rgb, depth, gt = self._resize_eval(rgb, depth, gt)

        rgb = _normalize_rgb(rgb, self.cfg.rgb_mean, self.cfg.rgb_std)
        depth = depth.astype(np.float32) / 255.0
        gt = gt.astype(np.int64) - 1
        gt[gt < 0] = 255

        rgb = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()
        depth = torch.from_numpy(np.ascontiguousarray(depth[None, ...])).float()
        label = torch.from_numpy(np.ascontiguousarray(gt)).long()
        return {"rgb": rgb, "depth": depth, "label": label}
