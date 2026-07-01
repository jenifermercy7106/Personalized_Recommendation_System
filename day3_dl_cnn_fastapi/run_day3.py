"""
run_day3.py — Day 3: Deep Learning (CNN + Transfer Learning) + FastAPI deployment
Requires: torch, torchvision, fastapi, uvicorn (pip install torch torchvision fastapi uvicorn)

1. Generates synthetic product images (if not already present)
2. Trains SimpleCNN from scratch (always works offline)
3. Attempts transfer-learning model (ResNet18) if pretrained weights are reachable
4. Saves the best model + training curves
5. FastAPI app (app/main.py) serves predictions from the saved model
"""
import os
import sys
import json
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets
import matplotlib.pyplot as plt

from src.cnn_model import SimpleCNN, build_transfer_model
from src.generate_product_images import generate_dataset, CATEGORIES

BASE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE, "data", "product_images")
MODEL_DIR = os.path.join(BASE, "models")
PLOT_DIR = os.path.join(BASE, "images")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_dataloaders(batch_size=16):
    if not os.path.exists(IMG_DIR):
        generate_dataset(IMG_DIR)
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    full_dataset = datasets.ImageFolder(IMG_DIR, transform=transform)
    n_val = int(0.2 * len(full_dataset))
    n_train = len(full_dataset) - n_val
    train_ds, val_ds = random_split(full_dataset, [n_train, n_val])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, full_dataset.classes


def train_model(model, train_loader, val_loader, epochs=8, lr=1e-3):
    model.to(DEVICE)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss, correct = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                loss = criterion(out, y)
                val_loss += loss.item() * x.size(0)
                correct += (out.argmax(1) == y).sum().item()
        val_loss /= len(val_loader.dataset)
        val_acc = correct / len(val_loader.dataset)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch+1}/{epochs} - train_loss: {train_loss:.4f} - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}")

    return history


def plot_curves(history, name="10_dl_loss_accuracy_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["train_loss"], label="train_loss")
    axes[0].plot(history["val_loss"], label="val_loss")
    axes[0].set_title("Loss Curves")
    axes[0].legend()
    axes[1].plot(history["val_acc"], label="val_acc", color="green")
    axes[1].set_title("Validation Accuracy")
    axes[1].legend()
    fig.savefig(os.path.join(PLOT_DIR, name), dpi=150, bbox_inches="tight")
    print(f"Saved figure: {os.path.join(PLOT_DIR, name)}")


def main():
    train_loader, val_loader, classes = get_dataloaders()
    print(f"Classes: {classes}")

    print("\n--- Training SimpleCNN (from scratch) ---")
    cnn = SimpleCNN(num_classes=len(classes))
    cnn_history = train_model(cnn, train_loader, val_loader, epochs=8)
    torch.save({"state_dict": cnn.state_dict(), "classes": classes}, os.path.join(MODEL_DIR, "simple_cnn.pt"))
    plot_curves(cnn_history, "10_cnn_loss_accuracy_curves.png")

    best_model_name = "SimpleCNN"
    best_val_acc = cnn_history["val_acc"][-1]

    print("\n--- Attempting Transfer Learning (ResNet18) ---")
    try:
        transfer_model = build_transfer_model(num_classes=len(classes), pretrained=True)
        transfer_history = train_model(transfer_model, train_loader, val_loader, epochs=5)
        torch.save({"state_dict": transfer_model.state_dict(), "classes": classes}, os.path.join(MODEL_DIR, "transfer_resnet18.pt"))
        plot_curves(transfer_history, "11_transfer_loss_accuracy_curves.png")
        if transfer_history["val_acc"][-1] > best_val_acc:
            best_model_name = "ResNet18 (transfer)"
            best_val_acc = transfer_history["val_acc"][-1]
    except Exception as e:
        print(f"Transfer learning skipped (likely no internet access for pretrained weights): {e}")
        print("This is expected in offline environments — SimpleCNN result stands as the Day 3 deliverable.")

    with open(os.path.join(BASE, "metrics_summary.json"), "w") as f:
        json.dump({"best_model": best_model_name, "val_accuracy": best_val_acc, "classes": classes}, f, indent=2)

    print(f"\nDay 3 complete. Best model: {best_model_name} (val_acc={best_val_acc:.4f})")


if __name__ == "__main__":
    main()
