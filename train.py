import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from pathlib import Path

from dataset import get_data_loaders
from augmentation import (
    add_gaussian_noise,
    add_random_gaussian_noise,
    add_salt_pepper_noise
)
from model import CNN, DeeperCNN


def train_one_epoch(model, train_loader, criterion, optimizer,
                    augment=False, sigma=0.3, probability=0.5,
                    random_sigma=False, noise_type="gaussian",
                    amount=0.3):
    """Train the CNN for one epoch with optional noise augmentation."""
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        if augment:
            mask = torch.rand(images.size(0), 1, 1, 1) < probability

            # Select the noise augmentation strategy
            if noise_type == "salt_pepper":
                noisy_images = add_salt_pepper_noise(images, amount)
            elif noise_type == "gaussian":
                if random_sigma:
                    noisy_images = add_random_gaussian_noise(images)
                else:
                    noisy_images = add_gaussian_noise(images, sigma)
            else:
                raise ValueError("Unsupported noise type")

            # Apply noise only to selected images
            images = torch.where(mask, noisy_images, images)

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
    """Calculate validation loss and accuracy on clean images."""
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


def train_model(model_name, augment=False, epochs=10,
                random_sigma=False, noise_type="gaussian",
                amount=0.3, model_class=CNN):
    """Train a selected CNN architecture and save its experimental results."""
    torch.manual_seed(16)

    train_loader, val_loader, _ = get_data_loaders(
        batch_size=64, seed=16
    )

    # Initialize the selected CNN architecture
    model = model_class()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    history = []

    print(f"\nTraining model: {model_name}")
    print(f"Architecture: {model_class.__name__}")

    for epoch in range(1, epochs + 1):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer,
            augment=augment,
            random_sigma=random_sigma,
            noise_type=noise_type,
            amount=amount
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

    # Save the model weights after the final epoch
    torch.save(
        model.state_dict(),
        f"models/{model_name}_cnn.pth"
    )

    # Save training and validation history
    pd.DataFrame(history).to_csv(
        f"results/{model_name}_history.csv",
        index=False
    )

    return model


if __name__ == "__main__":

    # Original experiments (already completed)
    # train_model("baseline", augment=False, epochs=10)
    # train_model("augmented", augment=True, epochs=10)

    # Random Gaussian noise experiment (already completed)
    # train_model("random_augmented", augment=True,
    #             epochs=10, random_sigma=True)

    # Salt-and-Pepper noise experiment (already completed)
    # train_model(
    #     "salt_pepper_augmented",
    #     augment=True,
    #     epochs=10,
    #     noise_type="salt_pepper",
    #     amount=0.3
    # )

    # Deeper CNN trained on clean images only
    train_model(
        "deeper_baseline",
        augment=False,
        epochs=10,
        model_class=DeeperCNN
    )

    # Deeper CNN trained with fixed Gaussian noise augmentation
    # Each image has a 50% probability of receiving noise with sigma = 0.3
    train_model(
        "deeper_augmented",
        augment=True,
        epochs=10,
        random_sigma=False,
        noise_type="gaussian",
        model_class=DeeperCNN
    )