from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class MVTecDataset(Dataset):
    """MVTec AD dataset loader supporting k-shot normal sampling and pixel masks."""

    def __init__(
        self,
        root: str | Path,
        category: str,
        split: str = "train",
        img_size: int = 448,
        k_shot: int | None = None,
        seed: int = 42,
    ):
        self.root = Path(root) / category
        self.split = split
        self.img_size = img_size

        if not self.root.exists():
            raise FileNotFoundError(f"Category folder not found: {self.root}")

        self.img_transform = transforms.Compose([
            transforms.Resize(
                (img_size, img_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        self.mask_transform = transforms.Resize(
            (img_size, img_size),
            interpolation=transforms.InterpolationMode.NEAREST,
        )

        self.samples = self._load_samples(k_shot=k_shot, seed=seed)

    def _load_samples(self, k_shot: int | None, seed: int) -> list[dict]:
        samples = []

        if self.split == "train":
            good_dir = self.root / "train" / "good"
            img_paths = sorted(good_dir.glob("*.png"))
            if k_shot is not None and k_shot < len(img_paths):
                rng = random.Random(seed)
                img_paths = sorted(rng.sample(img_paths, k_shot))

            for p in img_paths:
                samples.append({
                    "image_path": p,
                    "mask_path": None,
                    "label": 0,
                    "defect_type": "good",
                })
        elif self.split == "test":
            test_dir = self.root / "test"
            gt_dir = self.root / "ground_truth"

            for defect_dir in sorted(test_dir.iterdir()):
                if not defect_dir.is_dir():
                    continue
                defect_type = defect_dir.name
                is_anomaly = 0 if defect_type == "good" else 1

                for img_path in sorted(defect_dir.glob("*.png")):
                    mask_path = None
                    if is_anomaly:
                        mask_path = gt_dir / defect_type / f"{img_path.stem}_mask.png"
                        if not mask_path.exists():
                            raise FileNotFoundError(f"Missing mask: {mask_path}")

                    samples.append({
                        "image_path": img_path,
                        "mask_path": mask_path,
                        "label": is_anomaly,
                        "defect_type": defect_type,
                    })
        else:
            raise ValueError(f"split must be 'train' or 'test', got '{self.split}'")

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        item = self.samples[idx]
        image = Image.open(item["image_path"]).convert("RGB")
        img_tensor = self.img_transform(image)

        if item["mask_path"] is not None:
            mask = Image.open(item["mask_path"]).convert("L")
            mask = self.mask_transform(mask)
            mask_tensor = torch.from_numpy((np.array(mask) > 0).astype(np.uint8))
        else:
            mask_tensor = torch.zeros((self.img_size, self.img_size), dtype=torch.uint8)

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "label": item["label"],
            "defect_type": item["defect_type"],
            "path": str(item["image_path"]),
        }
