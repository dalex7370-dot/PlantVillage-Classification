"""Shared helpers: config loading, seeding, device selection, I/O."""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_config(path="configs/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    """Make runs as repeatable as the hardware allows."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    """Use NVIDIA GPU (CUDA), then Apple Silicon GPU (MPS), then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def is_image(path):
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def save_json(obj, path):
    ensure_dir(Path(path).parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def short_class_name(name):
    """'Tomato___Leaf_Mold' -> 'Leaf Mold' (for plot labels)."""
    name = name.split("___")[-1]
    name = name.replace("Tomato_", "").replace("_", " ")
    name = name.replace("Spider mites Two-spotted spider mite", "Spider mites")
    name = name.strip()
    return name[:1].upper() + name[1:]