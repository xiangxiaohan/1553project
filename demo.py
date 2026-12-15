import torch
import matplotlib.pyplot as plt

from dataset import get_data_loaders
from augmentation import add_gaussian_noise
from evaluate import load_model


def demo(image_index=0, sigma=0.5):
    """Compare both trained CNNs on a selected noisy MNIST image."""
    torch.manual_seed(16)

    _, _, test_loader = get_data_loaders(seed=16)

    image, label = test_loader.dataset[image_index]

    baseline = load_model("models/baseline_cnn.pth")
    augmented = load_model("models/augmented_cnn.pth")

    noisy_image = add_gaussian_noise(image, sigma)

    with torch.no_grad():
        baseline_output = baseline(noisy_image.unsqueeze(0))
        augmented_output = augmented(noisy_image.unsqueeze(0))

    baseline_prediction = baseline_output.argmax(dim=1).item()
    augmented_prediction = augmented_output.argmax(dim=1).item()

    print("True Label:", label)
    print("Noise Level:", sigma)
    print("Baseline Prediction:", baseline_prediction)
    print("Augmented Prediction:", augmented_prediction)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(image.squeeze(), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"Original Image\nTrue Label: {label}")
    axes[0].axis("off")

    axes[1].imshow(noisy_image.squeeze(), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(
        f"Noisy Image (Sigma = {sigma})\n"
        f"Baseline: {baseline_prediction} | "
        f"Augmented: {augmented_prediction}"
    )
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    demo(image_index=0, sigma=0.5)