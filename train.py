import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from pathlib import Path

from dataset import get_data_loaders
from augmentation import add_gaussian_noise
from model import CNN


def train_one_epoch(model, train_loader, criterion, optimizer,
                    augment=False, sigma=0.3, probability=0.5):
    """Train the CNN for one epoch with optional Gaussian noise augmentation."""
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        if augment:
            mask = torch.rand(images.size(0), 1, 1, 1) < probability
            images = torch.where(
                mask, add_gaussian_noise(images, sigma), images
            )

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total * 100


def validate(model, val_loader, criterion):
    """Calculate validation loss and accuracy without updating model parameters."""
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total * 100


def train_model(model_name, augment=False, epochs=10):
    """Train a CNN and save its model weights and training history."""
    torch.manual_seed(16)

    train_loader, val_loader, _ = get_data_loaders(
        batch_size=64, seed=16
    )

    model = CNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    history = []

    for epoch in range(1, epochs + 1):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer,
            augment=augment
        )

        val_loss, val_acc = validate(
            model, val_loader, criterion
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%"
        )

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    torch.save(
        model.state_dict(),
        f"models/{model_name}_cnn.pth"
    )

    pd.DataFrame(history).to_csv(
        f"results/{model_name}_history.csv",
        index=False
    )

    return model


if __name__ == "__main__":
    train_model("baseline", augment=False, epochs=10)
    train_model("augmented", augment=True, epochs=10)