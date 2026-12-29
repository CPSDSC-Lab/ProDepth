from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def read_image(path, flags):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise OSError(f"Cannot read image: {path}")
    return image


class RGBDDinoDataset(Dataset):
    """Aligned RGB, depth, and semantic labels for one evaluation split."""

    def __init__(self, data_root, val_list, image_size):
        self.root = Path(data_root)
        self.height, self.width = image_size
        self.samples = []
        with open(val_list, encoding="utf-8") as f:
            for line in f:
                paths = line.split()
                if not paths:
                    continue
                rgb = Path(paths[0])
                label = paths[1] if len(paths) > 1 else f"Label/{rgb.stem}.png"
                self.samples.append((self.root / rgb, self.root / "Depth" / f"{rgb.stem}.png", self.root / label))
        if not self.samples:
            raise ValueError(f"No samples found in {val_list}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rgb_path, depth_path, label_path = self.samples[idx]
        rgb = cv2.cvtColor(read_image(rgb_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        depth = read_image(depth_path, cv2.IMREAD_GRAYSCALE)
        label = read_image(label_path, cv2.IMREAD_GRAYSCALE)

        size = (self.width, self.height)
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        depth = cv2.resize(depth, size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        label = cv2.resize(label, size, interpolation=cv2.INTER_NEAREST).astype(np.int64) - 1
        label[label < 0] = 255

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        rgb = (rgb - mean) / std
        return {
            "rgb": torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))),
            "depth": torch.from_numpy(depth[None]),
            "label": torch.from_numpy(label),
        }
