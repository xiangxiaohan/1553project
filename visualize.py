import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
"""Generate robustness and training curves from experimental results."""
Path("results").mkdir(exist_ok=True)

results = pd.read_csv("results/noise_accuracy.csv")
baseline = pd.read_csv("results/baseline_history.csv")
augmented = pd.read_csv("results/augmented_history.csv")

plt.figure(figsize=(8, 5))

plt.plot(
    results["sigma"],
    results["baseline_accuracy"],
    marker="o",
    label="Baseline CNN"
)

plt.plot(
    results["sigma"],
    results["augmented_accuracy"],
    marker="s",
    label="Augmented CNN"
)

plt.xlabel("Gaussian Noise Level (Sigma)")
plt.ylabel("Classification Accuracy (%)")
plt.title("CNN Robustness to Gaussian Noise")
plt.xticks(results["sigma"])
plt.ylim(50, 100)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/noise_accuracy.png", dpi=300)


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
        label="Baseline CNN"
    )

    ax.plot(
        augmented["epoch"],
        augmented[column],
        marker="s",
        label="Augmented CNN"
    )

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(title)
    ax.set_xticks(range(1, 11))
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("results/training_curves.png", dpi=300)

plt.show()