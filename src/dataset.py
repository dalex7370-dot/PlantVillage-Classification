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