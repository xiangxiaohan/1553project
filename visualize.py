"""Generate robustness and training curves from experimental results."""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


Path("results").mkdir(exist_ok=True)

# Load test results for both noise types
gaussian_results = pd.read_csv(
    "results/gaussian_comparison_accuracy.csv"
)

salt_pepper_results = pd.read_csv(
    "results/salt_pepper_comparison_accuracy.csv"
)

# Load training histories for all four models
baseline = pd.read_csv("results/baseline_history.csv")
augmented = pd.read_csv("results/augmented_history.csv")
random_augmented = pd.read_csv(
    "results/random_augmented_history.csv"
)
salt_pepper_augmented = pd.read_csv(
    "results/salt_pepper_augmented_history.csv"
)


def plot_robustness(results, noise_column, xlabel,
                    title, filename):
    """Compare the robustness of four CNNs under a given noise type."""

    plt.figure(figsize=(8, 5))

    plt.plot(
        results[noise_column],
        results["baseline_accuracy"],
        marker="o",
        color="tab:blue",
        label="Baseline CNN"
    )

    plt.plot(
        results[noise_column],
        results["augmented_accuracy"],
        marker="s",
        color="tab:orange",
        label="Fixed Gaussian CNN"
    )

    plt.plot(
        results[noise_column],
        results["random_augmented_accuracy"],
        marker="^",
        color="tab:green",
        label="Random Gaussian CNN"
    )

    plt.plot(
        results[noise_column],
        results["salt_pepper_augmented_accuracy"],
        marker="D",
        color="tab:red",
        label="Salt-and-Pepper CNN"
    )

    plt.xlabel(xlabel)
    plt.ylabel("Classification Accuracy (%)")
    plt.title(title)
    plt.xticks(results[noise_column])

    # Use the same y-axis range for both noise types
    plt.ylim(20, 100)

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )


# Gaussian noise robustness comparison
plot_robustness(
    gaussian_results,
    noise_column="sigma",
    xlabel="Gaussian Noise Level (Sigma)",
    title="CNN Robustness to Gaussian Noise",
    filename="results/gaussian_comparison_accuracy.png"
)


# Salt-and-pepper noise robustness comparison
plot_robustness(
    salt_pepper_results,
    noise_column="amount",
    xlabel="Salt-and-Pepper Noise Level (Amount)",
    title="CNN Robustness to Salt-and-Pepper Noise",
    filename="results/salt_pepper_comparison_accuracy.png"
)


# Training and validation curves
metrics = [
    ("train_loss", "Training Loss"),
    ("train_accuracy", "Training Accuracy (%)"),
    ("val_loss", "Validation Loss"),
    ("val_accuracy", "Validation Accuracy (%)")
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, (column, title) in zip(axes.flatten(), metrics):

    ax.plot(
        baseline["epoch"],
        baseline[column],
        marker="o",
        color="tab:blue",
        label="Baseline CNN"
    )

    ax.plot(
        augmented["epoch"],
        augmented[column],
        marker="s",
        color="tab:orange",
        label="Fixed Gaussian CNN"
    )

    ax.plot(
        random_augmented["epoch"],
        random_augmented[column],
        marker="^",
        color="tab:green",
        label="Random Gaussian CNN"
    )

    ax.plot(
        salt_pepper_augmented["epoch"],
        salt_pepper_augmented[column],
        marker="D",
        color="tab:red",
        label="Salt-and-Pepper CNN"
    )

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(title)
    ax.set_xticks(range(1, 11))
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()

# Save the four-model comparison without overwriting old figures
plt.savefig(
    "results/salt_pepper_training_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()