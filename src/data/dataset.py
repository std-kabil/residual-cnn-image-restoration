from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .degradation import SyntheticDegradation


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _image_paths(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {root}")
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


class RestorationDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        patch_size: int,
        degradation: SyntheticDegradation,
        training: bool,
    ) -> None:
        self.paths = paths
        self.patch_size = patch_size
        self.degradation = degradation
        self.training = training

    def __len__(self) -> int:
        return len(self.paths)

    def _crop(self, image: torch.Tensor) -> torch.Tensor:
        _, height, width = image.shape
        size = self.patch_size
        if height < size or width < size:
            scale = max(size / height, size / width, 1.0)
            new_height = max(size, math.ceil(height * scale))
            new_width = max(size, math.ceil(width * scale))
            image = F.interpolate(
                image.unsqueeze(0),
                size=(new_height, new_width),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).squeeze(0)
            _, height, width = image.shape

        if self.training:
            top = random.randint(0, height - size)
            left = random.randint(0, width - size)
        else:
            top = (height - size) // 2
            left = (width - size) // 2
        image = image[:, top : top + size, left : left + size]

        if self.training:
            if random.random() < 0.5:
                image = image.flip(-1)
            if random.random() < 0.5:
                image = image.flip(-2)
            if random.random() < 0.5:
                image = torch.rot90(image, 1, (-2, -1))
        return image.contiguous()

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with Image.open(self.paths[index]) as opened:
            image = np.asarray(opened.convert("RGB"), dtype=np.float32) / 255.0
        target = torch.from_numpy(image).permute(2, 0, 1)
        target = self._crop(target)
        degraded, residual = self.degradation(target)
        return degraded, target, residual


def create_dataloaders(config: dict) -> tuple[DataLoader, DataLoader]:
    data_config = config["data"]
    paths = _image_paths(Path(data_config["dataset_path"]).expanduser())
    if len(paths) < 2:
        raise ValueError("Provide at least two clean images for an image-level train/validation split")

    split_ratio = float(data_config.get("train_val_split", 0.95))
    if not 0 < split_ratio < 1:
        raise ValueError("data.train_val_split must be between 0 and 1")
    generator = torch.Generator().manual_seed(int(config.get("seed", 42)))
    order = torch.randperm(len(paths), generator=generator).tolist()
    train_count = min(max(int(len(paths) * split_ratio), 1), len(paths) - 1)
    train_paths = [paths[index] for index in order[:train_count]]
    val_paths = [paths[index] for index in order[train_count:]]

    degradation_config = config["degradation"]
    degradation = SyntheticDegradation(
        scale_factor=int(data_config["scale_factor"]),
        blur_kernel_size=int(degradation_config["blur_kernel_size"]),
        blur_sigma=float(degradation_config["blur_sigma"]),
        add_noise=bool(degradation_config.get("add_noise", False)),
        noise_sigma=float(degradation_config.get("noise_sigma", 0.0)),
    )
    patch_size = int(data_config["patch_size"])
    train_dataset = RestorationDataset(train_paths, patch_size, degradation, training=True)
    val_dataset = RestorationDataset(val_paths, patch_size, degradation, training=False)

    workers = int(data_config.get("num_workers", 0))
    loader_args = {
        "batch_size": int(data_config["batch_size"]),
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=False, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, drop_last=False, **loader_args)
    return train_loader, val_loader
