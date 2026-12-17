import lightning as L
from torch.utils.data import DataLoader

from src.data.rgbd_dataset import RGBDDatasetConfig, RGBDDinoDataset


class RGBDDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_root: str,
        train_list: str,
        val_list: str,
        image_height: int = 480,
        image_width: int = 640,
        batch_size: int = 4,
        val_batch_size: int = 2,
        num_workers: int = 4,
        color_jitter_prob: float = 0.8,
        blur_prob: float = 0.25,
        depth_noise_prob: float = 0.5,
    ):
        super().__init__()
        self.data_cfg = RGBDDatasetConfig(
            data_root=data_root,
            train_list=train_list,
            val_list=val_list,
            image_size=(image_height, image_width),
            color_jitter_prob=color_jitter_prob,
            blur_prob=blur_prob,
            depth_noise_prob=depth_noise_prob,
        )
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.num_workers = num_workers
        self.train_set = None
        self.val_set = None

    def setup(self, stage: str = None):
        if stage in (None, "fit"):
            self.train_set = RGBDDinoDataset(self.data_cfg, split="train")
            self.val_set = RGBDDinoDataset(self.data_cfg, split="val")
        elif stage == "validate":
            self.val_set = RGBDDinoDataset(self.data_cfg, split="val")

    def _persistent_workers(self):
        return self.num_workers > 0

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            pin_memory=True,
            drop_last=True,
            persistent_workers=self._persistent_workers(),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.val_batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            drop_last=False,
            persistent_workers=self._persistent_workers(),
        )
