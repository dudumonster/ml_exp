from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class PennFudanDataset(Dataset):
    def __init__(self, root: str | Path, train: bool = True, augment: bool = True) -> None:
        self.root = Path(root)
        self.train = train
        self.augment = augment
        self.images = sorted((self.root / "PNGImages").glob("*.png"))
        self.masks = sorted((self.root / "PedMasks").glob("*.png"))

        if not self.images or not self.masks:
            raise FileNotFoundError(
                f"Penn-Fudan dataset not found under {self.root}. "
                "Expected PNGImages/ and PedMasks/ subdirectories."
            )

        if len(self.images) != len(self.masks):
            raise ValueError("Image count and mask count do not match.")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        img_path = self.images[idx]
        mask_path = self.masks[idx]

        image = Image.open(img_path).convert("RGB")
        mask = np.array(Image.open(mask_path))

        obj_ids = np.unique(mask)
        obj_ids = obj_ids[obj_ids != 0]

        masks = mask == obj_ids[:, None, None]
        boxes = []
        for object_mask in masks:
            pos = np.where(object_mask)
            xmin = np.min(pos[1])
            xmax = np.max(pos[1])
            ymin = np.min(pos[0])
            ymax = np.max(pos[0])
            boxes.append([xmin, ymin, xmax, ymax])

        boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.ones((len(boxes),), dtype=torch.int64)
        area = (boxes_tensor[:, 3] - boxes_tensor[:, 1]) * (boxes_tensor[:, 2] - boxes_tensor[:, 0])
        iscrowd = torch.zeros((len(boxes),), dtype=torch.int64)
        image_id = torch.tensor([idx])

        image_tensor = torch.as_tensor(np.array(image), dtype=torch.float32).permute(2, 0, 1) / 255.0

        if self.train and self.augment and random.random() < 0.5:
            _, _, width = image_tensor.shape
            image_tensor = torch.flip(image_tensor, dims=[2])
            boxes_tensor = boxes_tensor.clone()
            boxes_tensor[:, [0, 2]] = width - boxes_tensor[:, [2, 0]]

        target = {
            "boxes": boxes_tensor,
            "labels": labels,
            "image_id": image_id,
            "area": area,
            "iscrowd": iscrowd,
        }
        return image_tensor, target


def collate_fn(batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]]):
    return tuple(zip(*batch))
