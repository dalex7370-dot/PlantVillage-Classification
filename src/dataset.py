"""PyTorch Dataset, preprocessing, and augmentation."""

import io
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

class PlantVillageDataset(Dataset):
    def __init__(self, csv_path, data_root, transform=None):
        self.df = pd.read_csv(csv_path)
        self.root = Path(data_root)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(self.root / row["path"]) as img:
            image = img.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, int(row["label_idx"]), idx

# ----- "field-like" corruptions used only in the robustness evaluation ------

class GaussianBlurPIL:
    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, img):
        return img.filter(ImageFilter.GaussianBlur(radius=self.sigma))

class Brightness:
    def __init__(self, factor):
        self.factor = factor

    def __call__(self, img):
        return ImageEnhance.Brightness(img).enhance(self.factor)

class JPEGCompression:
    def __init__(self, quality):
        self.quality = quality

    def __call__(self, img):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.quality)
        buf.seek(0)
        with Image.open(buf) as out:
            return out.convert("RGB")

class GaussianNoise:
    """Adds noise to a [0, 1] tensor (applied before normalization)."""

    def __init__(self, std, seed=0):
        self.std = std
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(self, tensor):
        noise = torch.randn(tensor.shape, generator=self.generator) * self.std
        return (tensor + noise).clamp(0.0, 1.0)

def corruption_names():
    return ["clean", "blur", "noise", "dark", "jpeg"]

# ------- transforms ---------

def build_transforms(cfg, train, corruption="clean"):
    p, a = cfg["preprocessing"], cfg["augmentation"]
    size = p["image_size"]
    normalize = transforms.Normalize(mean=p["mean"], std=p["std"])

    if train:
        steps = [transforms.RandomResizedCrop(size, scale=tuple(a["random_resized_crop_scale"]))]
        if a["horizontal_flip"]:
            steps.append(transforms.RandomHorizontalFlip())
        if a["vertical_flip"]:
            steps.append(transforms.RandomVerticalFlip())
        if a["rotation_degrees"]:
            steps.append(transforms.RandomRotation(a["rotation_degrees"]))
        if a["color_jitter"]:
            steps.append(transforms.ColorJitter(*a["color_jitter"]))
        steps += [transforms.ToTensor(), normalize]
        return transforms.Compose(steps)

    r = cfg["evaluation"]["robustness"]
    steps = [transforms.Resize((size, size))]
    if corruption == "blur":
        steps.append(GaussianBlurPIL(r["gaussian_blur_sigma"]))
    elif corruption == "dark":
        steps.append(Brightness(r["brightness_factor"]))
    elif corruption == "jpeg":
        steps.append(JPEGCompression(r["jpeg_quality"]))
    steps.append(transforms.ToTensor())
    if corruption == "noise":
        steps.append(GaussianNoise(r["gaussian_noise_std"], seed=cfg["seed"]))
    elif corruption not in ("clean", "blur", "dark", "jpeg"):
        raise ValueError(f"Unknown corruption '{corruption}'")
    steps.append(normalize)
    return transforms.Compose(steps)

def make_loader(cfg, split, train, corruption="clean", shuffle=None):
    csv_path = Path(cfg["data"]["splits_dir"]) / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found. Run: python src/prepare_data.py")
    dataset = PlantVillageDataset(csv_path, cfg["data"]["root"], build_transforms(cfg, train, corruption))
    t = cfg["training"]
    generator = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(
        dataset,
        batch_size=t["batch_size"],
        shuffle=train if shuffle is None else shuffle,
        num_workers=t["num_workers"],
        persistent_workers=t["num_workers"] > 0,
        generator=generator,
    )