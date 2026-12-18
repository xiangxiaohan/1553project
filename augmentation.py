import torch
import matplotlib.pyplot as plt
from pathlib import Path
from dataset import get_data_loaders


def add_gaussian_noise(images, sigma=0.3):
    """Add Gaussian noise and keep pixel values within [0, 1]."""
    noise = torch.randn_like(images) * sigma
    noisy_images = images + noise
    return torch.clamp(noisy_images, 0.0, 1.0)


def add_random_gaussian_noise(images):
    """Add Gaussian noise with a randomly selected sigma for each image."""
    noise_levels = torch.tensor(
        [0.1, 0.2, 0.3, 0.4, 0.5],
        device=images.device,
        dtype=images.dtype
    )

    # Randomly select one noise level for each image
    indices = torch.randint(
        0, len(noise_levels), (images.size(0),),
        device=images.device
    )

    # Reshape sigma values for broadcasting
    sigma = noise_levels[indices].view(-1, 1, 1, 1)

    return add_gaussian_noise(images, sigma)


def add_salt_pepper_noise(images, amount=0.3):
    """Randomly replace pixels with black or white values."""
    random_values = torch.rand_like(images)

    # Pepper noise: replace selected pixels with 0
    pepper_mask = random_values < amount / 2

    # Salt noise: replace selected pixels with 1
    salt_mask = random_values > 1 - amount / 2

    noisy_images = images.clone()
    noisy_images[pepper_mask] = 0.0
    noisy_images[salt_mask] = 1.0

    return noisy_images


if __name__ == "__main__":
    torch.manual_seed(16)

    train_loader, _, _ = get_data_loaders()

    images, labels = next(iter(train_loader))
    image = images[0]

    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    Path("results").mkdir(exist_ok=True)

    # Gaussian Noise Visualization
    fig, axes = plt.subplots(1, len(noise_levels), figsize=(12, 3))

    for ax, sigma in zip(axes, noise_levels):
        noisy_image = add_gaussian_noise(image, sigma)

        ax.imshow(noisy_image.squeeze(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Sigma = {sigma}")
        ax.axis("off")

    plt.suptitle(f"Gaussian Noise - Label: {labels[0].item()}")
    plt.tight_layout()

    figure_path = Path("results/noise_examples.png")

    if not figure_path.exists():
        plt.savefig(figure_path, dpi=300, bbox_inches="tight")

    # Sanity Check: Fixed Gaussian Noise
    noisy_images = add_gaussian_noise(images, sigma=0.3)

    assert noisy_images.shape == images.shape
    assert noisy_images.min().item() >= 0
    assert noisy_images.max().item() <= 1
    assert torch.equal(add_gaussian_noise(images, 0), images)

    # Sanity Check: Random Gaussian Noise
    random_noisy_images = add_random_gaussian_noise(images)

    assert random_noisy_images.shape == images.shape
    assert random_noisy_images.min().item() >= 0
    assert random_noisy_images.max().item() <= 1

    # Salt-and-Pepper Noise Visualization
    fig, axes = plt.subplots(1, len(noise_levels), figsize=(12, 3))

    for ax, amount in zip(axes, noise_levels):
        noisy_image = add_salt_pepper_noise(image, amount)

        ax.imshow(noisy_image.squeeze(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Amount = {amount}")
        ax.axis("off")

    plt.suptitle(f"Salt-and-Pepper Noise - Label: {labels[0].item()}")
    plt.tight_layout()

    plt.savefig(
        "results/salt_pepper_examples.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Sanity Check: Salt-and-Pepper Noise
    salt_pepper_images = add_salt_pepper_noise(images, amount=0.3)

    assert salt_pepper_images.shape == images.shape
    assert salt_pepper_images.min().item() >= 0
    assert salt_pepper_images.max().item() <= 1

    assert torch.equal(
        add_salt_pepper_noise(images, amount=0), images
    )

    fully_corrupted = add_salt_pepper_noise(images, amount=1)

    assert torch.all(
        (fully_corrupted == 0) | (fully_corrupted == 1)
    )

    print("All noise validation checks passed.")

    plt.show()