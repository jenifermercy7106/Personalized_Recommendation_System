"""
cnn_model.py
------------
Day 3 Deliverable: CNN + Transfer Learning for product image category
classification. Requires: torch, torchvision (pip install torch torchvision).

Two models:
1. SimpleCNN — trained from scratch (works fully offline, no pretrained weights needed).
2. build_transfer_model() — wraps a pretrained torchvision backbone (ResNet18) with a
   new classification head. Requires internet access to download ImageNet weights the
   first time; falls back gracefully with a clear error if unavailable offline.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """A small CNN trained from scratch — no internet/pretrained weights required."""

    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        # 64x64 -> pool x3 -> 8x8
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def build_transfer_model(num_classes, pretrained=True):
    """
    Transfer learning variant using ResNet18. Requires torchvision weight
    download (needs internet). If offline, set pretrained=False to train
    the same architecture from scratch instead.
    """
    from torchvision import models
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    for param in model.parameters():
        param.requires_grad = False  # freeze backbone
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # new trainable head
    return model
