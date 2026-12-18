import torch
import pandas as pd
from pathlib import Path

from dataset import get_data_loaders
from augmentation import add_gaussian_noise, add_salt_pepper_noise
from model import CNN


def load_model(model_path):
    """Load trained CNN weights and set the model to evaluation mode."""
    model = CNN()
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


if __name__ == "__main__":

    _, _, test_loader = get_data_loaders(
        batch_size=64, seed=16
    )

    # Load all four trained models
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

    Path("results").mkdir(exist_ok=True)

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

        # Save new results without overwriting previous experiments
        pd.DataFrame(results).to_csv(
            f"results/{noise_type}_comparison_accuracy.csv",
            index=False
        )