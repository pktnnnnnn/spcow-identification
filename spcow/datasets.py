from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from PIL import Image
import torch
from torch.utils.data import Dataset


def pil_loader(path: str | Path) -> Image.Image:
    path = str(path)
    with Image.open(path) as img:
        return img.convert("RGB")


def read_csv_rows(csv_path: str | Path) -> List[Dict[str, str]]:
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@dataclass
class TrainSample:
    image_path: str
    cow_id_str: str
    cow_label: int


@dataclass
class PairSample:
    img1: str
    img2: str
    label: int
    cow_id_1: str
    cow_id_2: str
    camera_1: str
    camera_2: str
    view_1: str
    view_2: str
    camera_pair: str
    view_pair: str
    same_camera: int


class CowTripletDataset(Dataset):
    """
    Image-level dataset for metric learning training.

    Expected CSV columns:
      image_path,cow_id,view,camera,...,split

    Returns:
      image, cow_label, meta_dict
    """

    def __init__(
        self,
        csv_path: str | Path,
        transform: Optional[Callable] = None,
        root_dir: Optional[str | Path] = None,
        min_images_per_identity: int = 2,
        loader: Callable[[str | Path], Image.Image] = pil_loader,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.transform = transform
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.loader = loader
        self.min_images_per_identity = min_images_per_identity

        rows = read_csv_rows(self.csv_path)
        if not rows:
            raise ValueError(f"No rows found in CSV: {self.csv_path}")

        grouped = defaultdict(list)
        for row in rows:
            cow_id = row["cow_id"]
            image_path = self._resolve_path(row["image_path"])
            grouped[cow_id].append(image_path)

        grouped = {
            cow_id: paths
            for cow_id, paths in grouped.items()
            if len(paths) >= self.min_images_per_identity
        }

        if not grouped:
            raise ValueError(
                "No identities remain after filtering. "
                f"min_images_per_identity={self.min_images_per_identity}"
            )

        self.cow_ids: List[str] = sorted(grouped.keys())
        self.cow_id_to_label: Dict[str, int] = {
            cow_id: idx for idx, cow_id in enumerate(self.cow_ids)
        }
        self.label_to_cow_id: Dict[int, str] = {
            idx: cow_id for cow_id, idx in self.cow_id_to_label.items()
        }

        self.samples: List[TrainSample] = []
        self.label_to_indices: Dict[int, List[int]] = defaultdict(list)

        for cow_id in self.cow_ids:
            label = self.cow_id_to_label[cow_id]
            for image_path in grouped[cow_id]:
                sample = TrainSample(
                    image_path=str(image_path),
                    cow_id_str=cow_id,
                    cow_label=label,
                )
                idx = len(self.samples)
                self.samples.append(sample)
                self.label_to_indices[label].append(idx)

        self.num_classes = len(self.cow_ids)

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str)
        if p.is_absolute():
            return p
        if self.root_dir is not None:
            return self.root_dir / p
        return p

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = self.loader(sample.image_path)

        if self.transform is not None:
            image = self.transform(image)

        meta = {
            "image_path": sample.image_path,
            "cow_id": sample.cow_id_str,
            "cow_label": sample.cow_label,
            "index": index,
        }
        return image, sample.cow_label, meta

    def get_indices_by_label(self, label: int) -> List[int]:
        return self.label_to_indices[label]

    def get_all_labels(self) -> List[int]:
        return list(self.label_to_indices.keys())

    def get_identity_sizes(self) -> Dict[str, int]:
        return {
            self.label_to_cow_id[label]: len(indices)
            for label, indices in self.label_to_indices.items()
        }


class CowPairDataset(Dataset):
    """
    Pair dataset for validation/test verification.

    Expected CSV columns:
      img1,img2,label,cow_id_1,cow_id_2,camera_1,camera_2,...

    Returns:
      image1, image2, label_tensor, meta_dict
    """

    def __init__(
        self,
        csv_path: str | Path,
        transform: Optional[Callable] = None,
        root_dir: Optional[str | Path] = None,
        loader: Callable[[str | Path], Image.Image] = pil_loader,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.transform = transform
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.loader = loader

        rows = read_csv_rows(self.csv_path)
        if not rows:
            raise ValueError(f"No rows found in CSV: {self.csv_path}")

        self.samples: List[PairSample] = []
        for row in rows:
            self.samples.append(
                PairSample(
                    img1=str(self._resolve_path(row["img1"])),
                    img2=str(self._resolve_path(row["img2"])),
                    label=int(row["label"]),
                    cow_id_1=row["cow_id_1"],
                    cow_id_2=row["cow_id_2"],
                    camera_1=row["camera_1"],
                    camera_2=row["camera_2"],
                    view_1=row["view_1"],
                    view_2=row["view_2"],
                    camera_pair=row["camera_pair"],
                    view_pair=row["view_pair"],
                    same_camera=int(row["same_camera"]),
                )
            )

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str)
        if p.is_absolute():
            return p
        if self.root_dir is not None:
            return self.root_dir / p
        return p

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]

        image1 = self.loader(sample.img1)
        image2 = self.loader(sample.img2)

        if self.transform is not None:
            image1 = self.transform(image1)
            image2 = self.transform(image2)

        label = torch.tensor(sample.label, dtype=torch.float32)

        meta = {
            "img1": sample.img1,
            "img2": sample.img2,
            "cow_id_1": sample.cow_id_1,
            "cow_id_2": sample.cow_id_2,
            "camera_1": sample.camera_1,
            "camera_2": sample.camera_2,
            "view_1": sample.view_1,
            "view_2": sample.view_2,
            "camera_pair": sample.camera_pair,
            "view_pair": sample.view_pair,
            "same_camera": sample.same_camera,
        }
        return image1, image2, label, meta