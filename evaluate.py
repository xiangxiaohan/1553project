import torch
import pandas as pd
from pathlib import Path

from dataset import get_data_loaders
from augmentation import add_gaussian_noise
from model import CNN


def load_model(model_path):
    """Load trained CNN weights and set the model to evaluation mode."""
    model = CNN()
    model.load_state_dict(
        torch.load(model_path, map_location="cpu", weights_only=True)
    )
    model.eval()

    return model


def evaluate_models(baseline, augmented, test_loader, sigma):
    """Evaluate both CNNs using identical test images and Gaussian noise."""
    torch.manual_seed(16)

    baseline_correct = 0
    augmented_correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:

            noisy_images = add_gaussian_noise(images, sigma)

            baseline_outputs = baseline(noisy_images)
            augmented_outputs = augmented(noisy_images)

            baseline_predictions = baseline_outputs.argmax(dim=1)
            augmented_predictions = augmented_outputs.argmax(dim=1)

            baseline_correct += (
                baseline_predictions == labels
            ).sum().item()

            augmented_correct += (
                augmented_predictions == labels
            ).sum().item()

            total += labels.size(0)

    baseline_accuracy = baseline_correct / total * 100
    augmented_accuracy = augmented_correct / total * 100

    return baseline_accuracy, augmented_accuracy


if __name__ == "__main__":

    _, _, test_loader = get_data_loaders(
        batch_size=64, seed=16
    )

    baseline = load_model("models/baseline_cnn.pth")
    augmented = load_model("models/augmented_cnn.pth")

    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    results = []

    for sigma in noise_levels:

        baseline_acc, augmented_acc = evaluate_models(
            baseline, augmented, test_loader, sigma
        )

        difference = augmented_acc - baseline_acc

        results.append({
            "sigma": sigma,
            "baseline_accuracy": baseline_acc,
            "augmented_accuracy": augmented_acc,
            "difference": difference
        })

        print(
            f"Sigma: {sigma:.1f} | "
            f"Baseline: {baseline_acc:.2f}% | "
            f"Augmented: {augmented_acc:.2f}% | "
            f"Difference: {difference:+.2f} pp"
        )

    Path("results").mkdir(exist_ok=True)

    pd.DataFrame(results).to_csv(
        "results/noise_accuracy.csv",
        index=False
    )