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