"""Model definitions.

resnet18   - main model: ResNet-18 pretrained on ImageNet (He et al., 2016),
             final layer replaced for 10 classes, all layers fine-tuned.
simple_cnn - comparison baseline: a 4-block CNN trained from scratch.
"""

import torch.nn as nn
from torchvision import models

MODEL_NAMES = ["resnet18", "simple_cnn"]

def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )

class SimpleCNN(nn.Module):
    def __init__(self, num_classes, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),     # 224 -> 112
            conv_block(32, 64),    # 112 -> 56
            conv_block(64, 128),   # 56 -> 28
            conv_block(128, 256),  # 28 -> 14
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

def build_model(name, num_classes, cfg):
    mcfg = cfg["models"][name]
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if mcfg.get("pretrained", True) else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "simple_cnn":
        return SimpleCNN(num_classes, dropout=mcfg.get("dropout", 0.3))
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)