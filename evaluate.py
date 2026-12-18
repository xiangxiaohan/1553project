import argparse
import torch
import pandas as pd
from pathlib import Path

from dataset import get_data_loaders
from augmentation import add_gaussian_noise, add_salt_pepper_noise
from model import CNN, DeeperCNN


# Common noise levels used in all experiments
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


# Define the architecture of each trained model
MODEL_CLASSES = {
    "baseline": CNN,
    "augmented": CNN,
    "random_augmented": CNN,
    "salt_pepper_augmented": CNN,
    "deeper_baseline": DeeperCNN,
    "deeper_augmented": DeeperCNN
}


def load_model(model_path, model_class=CNN):
    """Load trained model weights using the specified architecture."""

    model = model_class()

    model.load_state_dict(
        torch.load(model_path, map_location="cpu", weights_only=True)
    )

    model.eval()

    return model


def load_models(model_names):
    """Load the selected trained models."""

    return {
        name: load_model(
            f"models/{name}_cnn.pth",
            model_class=MODEL_CLASSES[name]
        )
        for name in model_names
    }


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


def evaluate_noise_levels(models, test_loader, noise_type):
    """Evaluate selected models across all predefined noise levels."""

    level_name = (
        "sigma" if noise_type == "gaussian"
        else "amount"
    )

    results = []

    print(f"\nNoise Type: {noise_type}")

    for noise_level in NOISE_LEVELS:

        accuracies = evaluate_models(
            models,
            test_loader,
            noise_level,
            noise_type=noise_type
        )

        # Record the noise level and accuracy of each model
        row = {level_name: noise_level}

        for name, accuracy in accuracies.items():
            row[f"{name}_accuracy"] = accuracy

        results.append(row)

        # Print the evaluation results
        accuracy_text = " | ".join(
            f"{name}: {accuracy:.2f}%"
            for name, accuracy in accuracies.items()
        )

        print(
            f"{level_name}: {noise_level:.1f} | "
            f"{accuracy_text}"
        )

    return pd.DataFrame(results)


def save_original_results(results):
    """Save results using the original experiment's CSV format."""

    original = results[
        [
            "sigma",
            "baseline_accuracy",
            "augmented_accuracy"
        ]
    ].copy()

    # Calculate accuracy improvement in percentage points
    original["difference"] = (
        original["augmented_accuracy"]
        - original["baseline_accuracy"]
    )

    original.to_csv(
        "results/noise_accuracy.csv",
        index=False
    )


def save_random_results(results):
    """Save fixed and random Gaussian noise comparison results."""

    random_results = results[
        [
            "sigma",
            "baseline_accuracy",
            "augmented_accuracy",
            "random_augmented_accuracy"
        ]
    ].copy()

    # Calculate accuracy improvements in percentage points
    random_results["fixed_gain"] = (
        random_results["augmented_accuracy"]
        - random_results["baseline_accuracy"]
    )

    random_results["random_gain"] = (
        random_results["random_augmented_accuracy"]
        - random_results["baseline_accuracy"]
    )

    random_results["random_vs_fixed"] = (
        random_results["random_augmented_accuracy"]
        - random_results["augmented_accuracy"]
    )

    random_results.to_csv(
        "results/random_noise_accuracy.csv",
        index=False
    )


def evaluate_original_experiment(test_loader):
    """Evaluate the original baseline and augmented CNNs."""

    models = load_models([
        "baseline",
        "augmented"
    ])

    results = evaluate_noise_levels(
        models,
        test_loader,
        noise_type="gaussian"
    )

    save_original_results(results)


def evaluate_random_experiment(test_loader):
    """Compare fixed and random Gaussian noise augmentation."""

    models = load_models([
        "baseline",
        "augmented",
        "random_augmented"
    ])

    results = evaluate_noise_levels(
        models,
        test_loader,
        noise_type="gaussian"
    )

    save_random_results(results)


def evaluate_noise_comparison(test_loader):
    """Compare different noise augmentation strategies."""

    models = load_models([
        "baseline",
        "augmented",
        "random_augmented",
        "salt_pepper_augmented"
    ])

    # Evaluate all four models under Gaussian noise
    gaussian_results = evaluate_noise_levels(
        models,
        test_loader,
        noise_type="gaussian"
    )

    gaussian_results.to_csv(
        "results/gaussian_comparison_accuracy.csv",
        index=False
    )

    # Evaluate all four models under salt-and-pepper noise
    salt_pepper_results = evaluate_noise_levels(
        models,
        test_loader,
        noise_type="salt_pepper"
    )

    salt_pepper_results.to_csv(
        "results/salt_pepper_comparison_accuracy.csv",
        index=False
    )

    return gaussian_results


def evaluate_architecture_comparison(test_loader):
    """Compare the robustness of original and deeper CNN architectures."""

    models = load_models([
        "baseline",
        "augmented",
        "deeper_baseline",
        "deeper_augmented"
    ])

    results = evaluate_noise_levels(
        models,
        test_loader,
        noise_type="gaussian"
    )

    # Calculate augmentation gains for both architectures
    results["original_gain"] = (
        results["augmented_accuracy"]
        - results["baseline_accuracy"]
    )

    results["deeper_gain"] = (
        results["deeper_augmented_accuracy"]
        - results["deeper_baseline_accuracy"]
    )

    # Calculate architecture differences under identical training strategies
    results["baseline_architecture_gain"] = (
        results["deeper_baseline_accuracy"]
        - results["baseline_accuracy"]
    )

    results["augmented_architecture_gain"] = (
        results["deeper_augmented_accuracy"]
        - results["augmented_accuracy"]
    )

    results.to_csv(
        "results/architecture_comparison_accuracy.csv",
        index=False
    )


if __name__ == "__main__":

    # Allow users to select an evaluation experiment
    parser = argparse.ArgumentParser(
        description="Evaluate CNN noise robustness experiments."
    )

    parser.add_argument(
        "--experiment",
        choices=[
            "all",
            "original",
            "random",
            "noise",
            "architecture"
        ],
        required=True,
        help="Select an evaluation experiment, or 'all' to run all experiments."
    )

    args = parser.parse_args()

    _, _, test_loader = get_data_loaders(
        batch_size=64, seed=16
    )

    Path("results").mkdir(exist_ok=True)

    if args.experiment == "original":

        evaluate_original_experiment(test_loader)

    elif args.experiment == "random":

        evaluate_random_experiment(test_loader)

    elif args.experiment == "noise":

        evaluate_noise_comparison(test_loader)

    elif args.experiment == "architecture":

        evaluate_architecture_comparison(test_loader)

    elif args.experiment == "all":

        # Reuse Gaussian test results to avoid redundant evaluations
        gaussian_results = evaluate_noise_comparison(test_loader)

        save_original_results(gaussian_results)
        save_random_results(gaussian_results)

        evaluate_architecture_comparison(test_loader)

    print("\nSelected evaluation completed successfully.")