import torch
from torchvision import datasets, transforms
from torch.utils.data import random_split, DataLoader


def get_data_loaders(batch_size=64, seed=42):
    """Load MNIST and return training, validation, and test data loaders."""
    transform = transforms.ToTensor()

    full_train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [50000, 10000],
        generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_data_loaders()

    images, labels = next(iter(train_loader))

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Test samples:", len(test_loader.dataset))
    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)
