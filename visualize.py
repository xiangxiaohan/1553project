"""Generate robustness and training curves from experimental results."""

import argparse
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# Define consistent colors and markers for all models
MODEL_STYLES = {
    "baseline": ("tab:blue", "o"),
    "augmented": ("tab:orange", "s"),
    "random_augmented": ("tab:green", "^"),
    "salt_pepper_augmented": ("tab:red", "D"),
    "deeper_baseline": ("tab:purple", "^"),
    "deeper_augmented": ("tab:brown", "D")
}


def plot_robustness(results, models, noise_column, xlabel,
                    title, filename, ylim=(50, 100)):
    """Compare model robustness under a given noise type."""

    plt.figure(figsize=(8, 5))

    # Plot the accuracy curve for each selected model
    for model_name, label in models.items():

        color, marker = MODEL_STYLES[model_name]

        plt.plot(
            results[noise_column],
            results[f"{model_name}_accuracy"],
            marker=marker,
            color=color,
            label=label
        )

    plt.xlabel(xlabel)
    plt.ylabel("Classification Accuracy (%)")
    plt.title(title)
    plt.xticks(results[noise_column])
    plt.ylim(*ylim)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_training_curves(models, filename):
    """Compare training and validation histories of selected models."""

    # Load training histories for the selected models
    histories = {
        model_name: pd.read_csv(
            f"results/{model_name}_history.csv"
        )
        for model_name in models
    }

    metrics = [
        ("train_loss", "Training Loss"),
        ("train_accuracy", "Training Accuracy (%)"),
        ("val_loss", "Validation Loss"),
        ("val_accuracy", "Validation Accuracy (%)")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for ax, (column, title) in zip(axes.flatten(), metrics):

        # Plot each model using its consistent color and marker
        for model_name, label in models.items():

            history = histories[model_name]
            color, marker = MODEL_STYLES[model_name]

            ax.plot(
                history["epoch"],
                history[column],
                marker=marker,
                color=color,
                label=label
            )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.set_xticks(range(1, 11))
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )


def visualize_original_experiment():
    """Generate figures for the original Gaussian noise experiment."""

    results = pd.read_csv(
        "results/noise_accuracy.csv"
    )

    models = {
        "baseline": "Baseline CNN",
        "augmented": "Augmented CNN"
    }

    plot_robustness(
        results,
        models,
        noise_column="sigma",
        xlabel="Gaussian Noise Level (Sigma)",
        title="CNN Robustness to Gaussian Noise",
        filename="results/noise_accuracy.png"
    )

    plot_training_curves(
        models,
        filename="results/training_curves.png"
    )


def visualize_random_noise_experiment():
    """Generate figures for fixed and random Gaussian noise augmentation."""

    results = pd.read_csv(
        "results/random_noise_accuracy.csv"
    )

    models = {
        "baseline": "Baseline CNN",
        "augmented": "Fixed Augmented CNN",
        "random_augmented": "Random Augmented CNN"
    }

    plot_robustness(
        results,
        models,
        noise_column="sigma",
        xlabel="Gaussian Noise Level (Sigma)",
        title="CNN Robustness: Fixed vs. Random Noise Augmentation",
        filename="results/random_noise_accuracy.png"
    )

    plot_training_curves(
        models,
        filename="results/random_training_curves.png"
    )


def visualize_noise_comparison():
    """Compare robustness across different noise augmentation strategies."""

    gaussian_results = pd.read_csv(
        "results/gaussian_comparison_accuracy.csv"
    )

    salt_pepper_results = pd.read_csv(
        "results/salt_pepper_comparison_accuracy.csv"
    )

    models = {
        "baseline": "Baseline CNN",
        "augmented": "Fixed Gaussian CNN",
        "random_augmented": "Random Gaussian CNN",
        "salt_pepper_augmented": "Salt-and-Pepper CNN"
    }

    # Gaussian noise robustness comparison
    plot_robustness(
        gaussian_results,
        models,
        noise_column="sigma",
        xlabel="Gaussian Noise Level (Sigma)",
        title="CNN Robustness to Gaussian Noise",
        filename="results/gaussian_comparison_accuracy.png",
        ylim=(20, 100)
    )

    # Salt-and-pepper noise robustness comparison
    plot_robustness(
        salt_pepper_results,
        models,
        noise_column="amount",
        xlabel="Salt-and-Pepper Noise Level (Amount)",
        title="CNN Robustness to Salt-and-Pepper Noise",
        filename="results/salt_pepper_comparison_accuracy.png",
        ylim=(20, 100)
    )

    # Training and validation curves for all four models
    plot_training_curves(
        models,
        filename="results/salt_pepper_training_curves.png"
    )


def visualize_architecture_comparison():
    """Compare the robustness of original and deeper CNN architectures."""

    results = pd.read_csv(
        "results/architecture_comparison_accuracy.csv"
    )

    models = {
        "baseline": "Original Baseline CNN",
        "augmented": "Original Augmented CNN",
        "deeper_baseline": "Deeper Baseline CNN",
        "deeper_augmented": "Deeper Augmented CNN"
    }

    # Compare robustness under different Gaussian noise levels
    plot_robustness(
        results,
        models,
        noise_column="sigma",
        xlabel="Gaussian Noise Level (Sigma)",
        title="CNN Robustness: Original vs. Deeper Architectures",
        filename="results/architecture_comparison_accuracy.png",
        ylim=(50, 100)
    )

    # Compare training and validation performance
    plot_training_curves(
        models,
        filename="results/architecture_training_curves.png"
    )


# Map experiment names to their visualization functions
EXPERIMENTS = {
    "original": visualize_original_experiment,
    "random": visualize_random_noise_experiment,
    "noise": visualize_noise_comparison,
    "architecture": visualize_architecture_comparison
}


if __name__ == "__main__":

    # Allow users to select which figures to generate
    parser = argparse.ArgumentParser(
        description="Generate CNN noise robustness figures."
    )

    parser.add_argument(
        "--experiment",
        choices=["all"] + list(EXPERIMENTS.keys()),
        required=True,
        help="Select an experiment, or 'all' to generate all figures."
    )

    # Optionally save figures without opening plot windows
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save figures without displaying them."
    )

    args = parser.parse_args()

    Path("results").mkdir(exist_ok=True)

    if args.experiment == "all":

        for name, visualize_function in EXPERIMENTS.items():

            print(f"Generating figures: {name}")
            visualize_function()

    else:

        print(f"Generating figures: {args.experiment}")
        EXPERIMENTS[args.experiment]()

    print("\nSelected figures generated successfully.")

    if args.no_show:
        plt.close("all")
    else:
        plt.show()