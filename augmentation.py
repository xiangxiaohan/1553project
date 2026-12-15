import torch
import matplotlib.pyplot as plt
from pathlib import Path
from dataset import get_data_loaders


def add_gaussian_noise(images, sigma=0.3):
    """Add Gaussian noise and keep pixel values within [0, 1]."""
    noise = torch.randn_like(images) * sigma
    noisy_images = images + noise
    return torch.clamp(noisy_images, 0.0, 1.0)


if __name__ == "__main__":
    torch.manual_seed(16)

    train_loader, _, _ = get_data_loaders()

    images, labels = next(iter(train_loader))
    image = images[0]

    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    fig, axes = plt.subplots(1, len(noise_levels), figsize=(12, 3))

    for ax, sigma in zip(axes, noise_levels):
        noisy_image = add_gaussian_noise(image, sigma)

        ax.imshow(noisy_image.squeeze(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Sigma = {sigma}")
        ax.axis("off")

    plt.suptitle(f"Gaussian Noise - Label: {labels[0].item()}")
    plt.tight_layout()

    # Sanity Check
    noisy_images = add_gaussian_noise(images, sigma=0.3)

    assert noisy_images.shape == images.shape
    assert noisy_images.min().item() >= 0
    assert noisy_images.max().item() <= 1
    assert torch.equal(add_gaussian_noise(images, 0), images)

    print("All noise validation checks passed.")

    # Save Figure
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/noise_examples.png", dpi=300, bbox_inches="tight")

    plt.show()