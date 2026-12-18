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


def evaluate_models(baseline, augmented, test_loader, sigma,
                    random_augmented=None):
    """Evaluate CNNs using identical test images and Gaussian noise."""
    torch.manual_seed(16)

    baseline_correct = 0
    augmented_correct = 0
    random_correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:

            # Generate identical noisy images for all models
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

            # Evaluate the random augmented model
            if random_augmented is not None:
                random_outputs = random_augmented(noisy_images)
                random_predictions = random_outputs.argmax(dim=1)

                random_correct += (
                    random_predictions == labels
                ).sum().item()

            total += labels.size(0)

    # Calculate classification accuracy
    baseline_accuracy = baseline_correct / total * 100
    augmented_accuracy = augmented_correct / total * 100

    if random_augmented is not None:
        random_accuracy = random_correct / total * 100

        return baseline_accuracy, augmented_accuracy, random_accuracy

    return baseline_accuracy, augmented_accuracy


if __name__ == "__main__":

    _, _, test_loader = get_data_loaders(
        batch_size=64, seed=16
    )

    # Load all three trained models
    baseline = load_model("models/baseline_cnn.pth")
    augmented = load_model("models/augmented_cnn.pth")
    random_augmented = load_model("models/random_augmented_cnn.pth")

    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    results = []

    for sigma in noise_levels:

        baseline_acc, augmented_acc, random_acc = evaluate_models(
            baseline, augmented, test_loader, sigma,
            random_augmented=random_augmented
        )

        # Calculate improvements in percentage points
        fixed_gain = augmented_acc - baseline_acc
        random_gain = random_acc - baseline_acc
        random_vs_fixed = random_acc - augmented_acc

        results.append({
            "sigma": sigma,
            "baseline_accuracy": baseline_acc,
            "augmented_accuracy": augmented_acc,
            "random_augmented_accuracy": random_acc,
            "fixed_gain": fixed_gain,
            "random_gain": random_gain,
            "random_vs_fixed": random_vs_fixed
        })

        print(
            f"Sigma: {sigma:.1f} | "
            f"Baseline: {baseline_acc:.2f}% | "
            f"Fixed: {augmented_acc:.2f}% | "
            f"Random: {random_acc:.2f}% | "
            f"Random vs Fixed: {random_vs_fixed:+.2f} pp"
        )

    Path("results").mkdir(exist_ok=True)

    # Save the new comparison without overwriting previous results
    pd.DataFrame(results).to_csv(
        "results/random_noise_accuracy.csv",
        index=False
    )