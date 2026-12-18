"""Analyze classification accuracy degradation under increasing noise."""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# Keep consistent colors, markers, and labels across experiments
MODEL_STYLES = {
    "baseline": ("tab:blue", "o", "Baseline CNN"),
    "augmented": ("tab:orange", "s", "Fixed Gaussian CNN"),
    "random_augmented": ("tab:green", "^", "Random Gaussian CNN"),
    "salt_pepper_augmented": ("tab:red", "D", "Salt-and-Pepper CNN"),
    "deeper_baseline": ("tab:purple", "^", "Deeper Baseline CNN"),
    "deeper_augmented": ("tab:brown", "D", "Deeper Augmented CNN")
}


def calculate_degradation(results, noise_column, models):
    """Calculate accuracy degradation relative to clean image accuracy."""

    degradation = pd.DataFrame({
        noise_column: results[noise_column]
    })

    # Identify the clean-image test results
    clean_results = results.loc[results[noise_column] == 0.0]

    if len(clean_results) != 1:
        raise ValueError("Expected exactly one clean-image result.")

    for model_name in models:

        accuracy_column = f"{model_name}_accuracy"

        # Obtain the clean-image accuracy of the current model
        clean_accuracy = clean_results[accuracy_column].iloc[0]

        # Calculate accuracy loss in percentage points
        degradation[f"{model_name}_degradation"] = (
            clean_accuracy - results[accuracy_column]
        )

    return degradation


def plot_degradation(results, noise_column, models,
                     xlabel, title, filename):
    """Plot accuracy degradation as noise severity increases."""

    plt.figure(figsize=(9, 5))

    for model_name in models:

        color, marker, label = MODEL_STYLES[model_name]

        plt.plot(
            results[noise_column],
            results[f"{model_name}_degradation"],
            color=color,
            marker=marker,
            label=label
        )

    plt.xlabel(xlabel)
    plt.ylabel("Accuracy Degradation (Percentage Points)")
    plt.title(title)
    plt.xticks(results[noise_column])

    # Zero represents no accuracy degradation
    plt.axhline(
        y=0,
        color="gray",
        linestyle="--",
        alpha=0.5
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )


if __name__ == "__main__":

    Path("results").mkdir(exist_ok=True)

    # Load existing experimental results
    gaussian_results = pd.read_csv(
        "results/gaussian_comparison_accuracy.csv"
    )

    salt_pepper_results = pd.read_csv(
        "results/salt_pepper_comparison_accuracy.csv"
    )

    architecture_results = pd.read_csv(
        "results/architecture_comparison_accuracy.csv"
    )

    # Merge deeper CNN results with existing Gaussian noise results
    gaussian_results = gaussian_results.merge(
        architecture_results[
            [
                "sigma",
                "deeper_baseline_accuracy",
                "deeper_augmented_accuracy"
            ]
        ],
        on="sigma",
        how="left",
        validate="one_to_one"
    )

    # Check that all required architecture results were matched
    if gaussian_results[
        [
            "deeper_baseline_accuracy",
            "deeper_augmented_accuracy"
        ]
    ].isna().any().any():
        raise ValueError("Missing deeper CNN test results.")

    # All six models have been evaluated under Gaussian noise
    gaussian_models = [
        "baseline",
        "augmented",
        "random_augmented",
        "salt_pepper_augmented",
        "deeper_baseline",
        "deeper_augmented"
    ]

    # Only four models have been evaluated under salt-and-pepper noise
    salt_pepper_models = [
        "baseline",
        "augmented",
        "random_augmented",
        "salt_pepper_augmented"
    ]

    # Calculate Gaussian noise degradation
    gaussian_degradation = calculate_degradation(
        gaussian_results,
        noise_column="sigma",
        models=gaussian_models
    )

    # Calculate salt-and-pepper noise degradation
    salt_pepper_degradation = calculate_degradation(
        salt_pepper_results,
        noise_column="amount",
        models=salt_pepper_models
    )

    # Save degradation results as CSV files
    gaussian_degradation.to_csv(
        "results/gaussian_degradation.csv",
        index=False
    )

    salt_pepper_degradation.to_csv(
        "results/salt_pepper_degradation.csv",
        index=False
    )

    # Generate Gaussian degradation curve
    plot_degradation(
        gaussian_degradation,
        noise_column="sigma",
        models=gaussian_models,
        xlabel="Gaussian Noise Level (Sigma)",
        title="Accuracy Degradation under Gaussian Noise",
        filename="results/gaussian_degradation.png"
    )

    # Generate salt-and-pepper degradation curve
    plot_degradation(
        salt_pepper_degradation,
        noise_column="amount",
        models=salt_pepper_models,
        xlabel="Salt-and-Pepper Noise Level (Amount)",
        title="Accuracy Degradation under Salt-and-Pepper Noise",
        filename="results/salt_pepper_degradation.png"
    )

    # Print degradation results for verification
    print("\nGaussian Noise Degradation (Percentage Points)")
    print(gaussian_degradation.round(2).to_string(index=False))

    print("\nSalt-and-Pepper Noise Degradation (Percentage Points)")
    print(salt_pepper_degradation.round(2).to_string(index=False))

    plt.show()