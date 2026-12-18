import torch
import pandas as pd
from pathlib import Path

from dataset import get_data_loaders
from augmentation import add_gaussian_noise, add_salt_pepper_noise
from model import CNN, DeeperCNN


def load_model(model_path, model_class=CNN):
    """Load trained model weights using the specified CNN architecture."""
    model = model_class()

    model.load_state_dict(
        torch.load(model_path, map_location="cpu", weights_only=True)
    )
    model.eval()

    return model


def evaluate_models(models, test_loader, noise_level,
                    noise_type="gaussian"):
    """Evaluate all CNNs using identical test images and noise."""
    torch.manual_seed(16)

    correct = {name: 0 for name in models}
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:

            # Generate identical noisy images for all models
            if noise_type == "gaussian":
                noisy_images = add_gaussian_noise(
                    images, sigma=noise_level
                )

            elif noise_type == "salt_pepper":
                noisy_images = add_salt_pepper_noise(
                    images, amount=noise_level
                )

            else:
                raise ValueError("Unsupported noise type.")

            # Evaluate each model on the same noisy images
            for name, model in models.items():

                outputs = model(noisy_images)
                predictions = outputs.argmax(dim=1)

                correct[name] += (
                    predictions == labels
                ).sum().item()

            total += labels.size(0)

    # Calculate classification accuracy for each model
    accuracies = {
        name: count / total * 100
        for name, count in correct.items()
    }

    return accuracies


def evaluate_noise_comparison(test_loader):
    """Compare different noise augmentation strategies."""

    # Load the four models from previous experiments
    models = {
        "baseline": load_model(
            "models/baseline_cnn.pth"
        ),
        "augmented": load_model(
            "models/augmented_cnn.pth"
        ),
        "random_augmented": load_model(
            "models/random_augmented_cnn.pth"
        ),
        "salt_pepper_augmented": load_model(
            "models/salt_pepper_augmented_cnn.pth"
        )
    }

    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    # Evaluate all models under both noise types
    for noise_type in ["gaussian", "salt_pepper"]:

        results = []

        print(f"\nNoise Type: {noise_type}")

        for noise_level in noise_levels:

            accuracies = evaluate_models(
                models,
                test_loader,
                noise_level,
                noise_type=noise_type
            )

            baseline_acc = accuracies["baseline"]
            fixed_acc = accuracies["augmented"]
            random_acc = accuracies["random_augmented"]
            salt_pepper_acc = accuracies["salt_pepper_augmented"]

            # Record the appropriate noise parameter
            level_name = (
                "sigma" if noise_type == "gaussian"
                else "amount"
            )

            results.append({
                level_name: noise_level,
                "baseline_accuracy": baseline_acc,
                "augmented_accuracy": fixed_acc,
                "random_augmented_accuracy": random_acc,
                "salt_pepper_augmented_accuracy": salt_pepper_acc
            })

            print(
                f"{level_name}: {noise_level:.1f} | "
                f"Baseline: {baseline_acc:.2f}% | "
                f"Fixed Gaussian: {fixed_acc:.2f}% | "
                f"Random Gaussian: {random_acc:.2f}% | "
                f"Salt-and-Pepper: {salt_pepper_acc:.2f}%"
            )

        # Save noise comparison results
        pd.DataFrame(results).to_csv(
            f"results/{noise_type}_comparison_accuracy.csv",
            index=False
        )


def evaluate_architecture_comparison(test_loader):
    """Compare the robustness of original and deeper CNN architectures."""

    # Load original and deeper CNNs using their corresponding architectures
    models = {
        "baseline": load_model(
            "models/baseline_cnn.pth",
            model_class=CNN
        ),
        "augmented": load_model(
            "models/augmented_cnn.pth",
            model_class=CNN
        ),
        "deeper_baseline": load_model(
            "models/deeper_baseline_cnn.pth",
            model_class=DeeperCNN
        ),
        "deeper_augmented": load_model(
            "models/deeper_augmented_cnn.pth",
            model_class=DeeperCNN
        )
    }

    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    results = []

    print("\nCNN Architecture Comparison")

    for sigma in noise_levels:

        # Evaluate all four models using identical Gaussian noise
        accuracies = evaluate_models(
            models,
            test_loader,
            sigma,
            noise_type="gaussian"
        )

        baseline_acc = accuracies["baseline"]
        augmented_acc = accuracies["augmented"]
        deeper_baseline_acc = accuracies["deeper_baseline"]
        deeper_augmented_acc = accuracies["deeper_augmented"]

        # Calculate augmentation gains for both architectures
        original_gain = augmented_acc - baseline_acc
        deeper_gain = deeper_augmented_acc - deeper_baseline_acc

        # Calculate architecture differences under the same training strategy
        baseline_architecture_gain = deeper_baseline_acc - baseline_acc
        augmented_architecture_gain = deeper_augmented_acc - augmented_acc

        results.append({
            "sigma": sigma,
            "baseline_accuracy": baseline_acc,
            "augmented_accuracy": augmented_acc,
            "deeper_baseline_accuracy": deeper_baseline_acc,
            "deeper_augmented_accuracy": deeper_augmented_acc,
            "original_gain": original_gain,
            "deeper_gain": deeper_gain,
            "baseline_architecture_gain": baseline_architecture_gain,
            "augmented_architecture_gain": augmented_architecture_gain
        })

        print(
            f"Sigma: {sigma:.1f} | "
            f"Original Baseline: {baseline_acc:.2f}% | "
            f"Original Augmented: {augmented_acc:.2f}% | "
            f"Deeper Baseline: {deeper_baseline_acc:.2f}% | "
            f"Deeper Augmented: {deeper_augmented_acc:.2f}%"
        )

    # Save architecture comparison without overwriting previous results
    pd.DataFrame(results).to_csv(
        "results/architecture_comparison_accuracy.csv",
        index=False
    )


if __name__ == "__main__":

    _, _, test_loader = get_data_loaders(
        batch_size=64, seed=16
    )

    Path("results").mkdir(exist_ok=True)

    # Previous noise comparison experiments (already completed)
    # evaluate_noise_comparison(test_loader)

    # Compare original and deeper CNN architectures
    evaluate_architecture_comparison(test_loader)