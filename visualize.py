"""Generate robustness and training curves from experimental results."""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


Path("results").mkdir(exist_ok=True)

# Load test results and training histories
results = pd.read_csv("results/random_noise_accuracy.csv")
baseline = pd.read_csv("results/baseline_history.csv")
augmented = pd.read_csv("results/augmented_history.csv")
random_augmented = pd.read_csv("results/random_augmented_history.csv")


# Gaussian noise robustness comparison
plt.figure(figsize=(8, 5))

plt.plot(
    results["sigma"],
    results["baseline_accuracy"],
    marker="o",
    color="tab:blue",
    label="Baseline CNN"
)

plt.plot(
    results["sigma"],
    results["augmented_accuracy"],
    marker="s",
    color="tab:orange",
    label="Fixed Augmented CNN"
)

plt.plot(
    results["sigma"],
    results["random_augmented_accuracy"],
    marker="^",
    color="tab:green",
    label="Random Augmented CNN"
)

plt.xlabel("Gaussian Noise Level (Sigma)")
plt.ylabel("Classification Accuracy (%)")
plt.title("CNN Robustness: Fixed vs. Random Noise Augmentation")
plt.xticks(results["sigma"])
plt.ylim(50, 100)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/random_noise_accuracy.png",
    dpi=300,
    bbox_inches="tight"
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
        label="Fixed Augmented CNN"
    )

    ax.plot(
        random_augmented["epoch"],
        random_augmented[column],
        marker="^",
        color="tab:green",
        label="Random Augmented CNN"
    )

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(title)
    ax.set_xticks(range(1, 11))
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/random_training_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()