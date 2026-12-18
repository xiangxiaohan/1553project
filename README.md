# Improving CNN Robustness to Noisy Images Using Data Augmentation

## Project Overview

This project investigates how image noise affects CNN classification
accuracy and whether noise-based data augmentation can improve model
robustness using the MNIST dataset.

The original experiment compares a CNN trained on clean images with
a CNN trained using Gaussian noise augmentation.

The project is further extended to investigate different noise
augmentation strategies, different noise types, different CNN
architectures, and performance degradation under increasing noise levels.

## Methodology

### Dataset

The MNIST dataset is divided into 50,000 training images,
10,000 validation images, and 10,000 test images.

Noise augmentation is applied only to selected training images.
The validation set contains clean images, while the test set is
evaluated under both clean and noisy conditions.

### CNN Architectures

Two CNN architectures are investigated.

| Layer | Original CNN | Deeper CNN |
|---|---|---|
| Input | 1 × 28 × 28 | 1 × 28 × 28 |
| Conv1 + ReLU | 32 channels | 32 channels |
| Max Pooling | 2 × 2 | 2 × 2 |
| Conv2 + ReLU | 64 channels | 64 channels |
| Max Pooling | 2 × 2 | 2 × 2 |
| Conv3 + ReLU | N/A | 64 channels |
| Flatten | 3136 | 3136 |
| FC1 + ReLU | 128 | 128 |
| Output | 10 | 10 |
| Trainable parameters | 421,642 | 458,570 |

The deeper CNN introduces one additional convolutional layer while
keeping the remaining architecture unchanged.

### Noise Augmentation Strategies

Three noise augmentation strategies are investigated:

- Fixed Gaussian noise: Gaussian noise with a standard deviation
  of 0.3.
- Random Gaussian noise: the standard deviation is randomly selected
  from {0.1, 0.2, 0.3, 0.4, 0.5} for each image.
- Salt-and-pepper noise: pixels are randomly selected for replacement
  with black or white values, using an amount of 0.3.

For all augmented models, each training image has a 50% probability
of receiving noise augmentation.

Gaussian noise changes pixel intensities, while salt-and-pepper
noise replaces selected pixel values with 0 or 1. The standard
deviation and amount are different noise parameters and should
not be interpreted as equivalent noise severity.

### Trained Models

Six CNN models are trained in total.

| Model | Architecture | Training Noise | Augmentation Probability |
|---|---|---|---:|
| Baseline CNN | Original CNN | None | 0% |
| Fixed Gaussian CNN | Original CNN | Gaussian, sigma = 0.3 | 50% |
| Random Gaussian CNN | Original CNN | Gaussian, random sigma from 0.1 to 0.5 | 50% |
| Salt-and-Pepper CNN | Original CNN | Salt-and-pepper, amount = 0.3 | 50% |
| Deeper Baseline CNN | Deeper CNN | None | 0% |
| Deeper Augmented CNN | Deeper CNN | Gaussian, sigma = 0.3 | 50% |

### Experimental Settings

| Setting | Value |
|---|---|
| Dataset | MNIST |
| Training samples | 50,000 |
| Validation samples | 10,000 |
| Test samples | 10,000 |
| Batch size | 64 |
| Epochs | 10 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | Cross Entropy |
| Random seed | 16 |
| Model checkpoint | Final epoch |
| Gaussian test levels | 0.0, 0.1, 0.2, 0.3, 0.4, 0.5 |
| Salt-and-pepper test levels | 0.0, 0.1, 0.2, 0.3, 0.4, 0.5 |

All models are trained for 10 epochs using the same training settings,
except for the architecture and noise augmentation strategy being
investigated.

The model weights are saved after the final epoch.

During evaluation, models being compared receive the same test images
and noise realizations.

## Project Structure

- `dataset.py`: MNIST loading and dataset splitting.
- `augmentation.py`: Gaussian and salt-and-pepper noise generation,
  visualization, and verification.
- `model.py`: Original and deeper CNN architectures.
- `train.py`: Model training and validation.
- `evaluate.py`: Evaluation of trained models under different noise
  types and noise levels.
- `visualize.py`: Visualization of experimental results and training
  histories.
- `degradation.py`: Performance degradation analysis.
- `demo.py`: Sample image classification.
- `models/`: Trained model weights.
- `results/`: Experimental data and figures.
- `requirements.txt`: Python dependencies.
- `.gitignore`: Files and directories excluded from Git.
- `README.md`: Project documentation.

## Installation

The project was developed using Python 3.14.2 and PyTorch on CPU
in a Windows environment.

Clone the repository:

```bash
git clone https://github.com/xiangxiaohan/1553project.git
cd 1553project
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
python -m pip install -r requirements.txt
```

The MNIST dataset is downloaded automatically when the data loader
is called.

## Usage and Reproduction

Pretrained weights for all six models are included in the
`models/` directory. Retraining is not required to reproduce
the test results.

### 1. Load and verify the dataset

```bash
python dataset.py
```

### 2. Generate and verify noise examples

```bash
python augmentation.py
```

This script generates Gaussian and salt-and-pepper noise example
figures and performs sanity checks on the noise functions.

### 3. Verify the CNN architectures

```bash
python model.py
```

This script checks the input and output dimensions and parameter
counts of both CNN architectures.

### 4. Train the CNN models (Optional)

Train all six models:

```bash
python train.py --model all
```

Alternatively, train individual models:

```bash
python train.py --model baseline
python train.py --model augmented
python train.py --model random_augmented
python train.py --model salt_pepper_augmented
python train.py --model deeper_baseline
python train.py --model deeper_augmented
```

Model weights and training histories are saved in the `models/`
and `results/` directories, respectively.

Running training again will overwrite the existing weights and
training histories of the selected models.

### 5. Evaluate the trained models

Run all evaluation experiments:

```bash
python evaluate.py --experiment all
```

Alternatively, run an individual experiment:

```bash
python evaluate.py --experiment original
python evaluate.py --experiment random
python evaluate.py --experiment noise
python evaluate.py --experiment architecture
```

Evaluation results are saved as CSV files in the `results/` directory.

### 6. Generate experimental figures

Generate all nine robustness and training figures:

```bash
python visualize.py --experiment all --no-show
```

Alternatively, generate figures for individual experiments:

```bash
python visualize.py --experiment original
python visualize.py --experiment random
python visualize.py --experiment noise
python visualize.py --experiment architecture
```

The `--no-show` option saves figures without displaying them.

### 7. Perform degradation analysis

```bash
python degradation.py
```

This script calculates accuracy degradation relative to each
model's clean-image accuracy and generates CSV files and figures.

### 8. Run the prediction demo

```bash
python demo.py
```

### Reproduce All Results Using Pretrained Models

The main evaluation results and experimental figures can be
reproduced without retraining:

```bash
python evaluate.py --experiment all
python visualize.py --experiment all --no-show
python degradation.py
```

To reproduce the noise example figures, also run:

```bash
python augmentation.py
```

Close the displayed figure windows when finished.

Evaluation and visualization scripts regenerate their corresponding
output files.

A fixed random seed of 16 is used throughout the experiments.
However, exact numerical reproducibility across different hardware,
operating systems, and software versions is not guaranteed.

## Experimental Results

### 1. Original Experiment: Fixed Gaussian Noise Augmentation

| Noise Level (Sigma) | Baseline CNN | Augmented CNN | Improvement (pp) |
|---:|---:|---:|---:|
| 0.0 | 98.79% | 99.09% | +0.30 |
| 0.1 | 98.76% | 99.05% | +0.29 |
| 0.2 | 98.20% | 98.93% | +0.73 |
| 0.3 | 94.93% | 98.64% | +3.71 |
| 0.4 | 81.92% | 97.82% | +15.90 |
| 0.5 | 60.52% | 95.23% | +34.71 |

The results show that Gaussian noise augmentation improves CNN
robustness while maintaining clean-image accuracy in the original
experiment.

At sigma = 0.5, the augmented CNN improves classification accuracy
by 34.71 percentage points compared with the baseline CNN.

![Original Noise Robustness](results/noise_accuracy.png)

![Original Training and Validation Curves](results/training_curves.png)

### 2. Fixed vs. Random Gaussian Noise Augmentation

| Sigma | Baseline CNN | Fixed Gaussian CNN | Random Gaussian CNN |
|---:|---:|---:|---:|
| 0.0 | 98.79% | 99.09% | 98.98% |
| 0.1 | 98.76% | 99.05% | 98.96% |
| 0.2 | 98.20% | 98.93% | 98.76% |
| 0.3 | 94.93% | 98.64% | 98.44% |
| 0.4 | 81.92% | 97.82% | 97.62% |
| 0.5 | 60.52% | 95.23% | 96.35% |

Random Gaussian noise augmentation achieves slightly lower accuracy
than fixed Gaussian noise augmentation at lower noise levels.
However, it performs better at the highest tested noise level,
achieving 96.35% accuracy compared with 95.23%.

![Fixed vs. Random Noise Augmentation](results/random_noise_accuracy.png)

![Random Noise Training Curves](results/random_training_curves.png)

### 3. Different Noise Types and Cross-Noise Generalization

Four models with the original CNN architecture are evaluated under
both Gaussian and salt-and-pepper noise.

#### Gaussian Noise Examples

![Gaussian Noise Examples](results/noise_examples.png)

#### Salt-and-Pepper Noise Examples

![Salt-and-Pepper Noise Examples](results/salt_pepper_examples.png)

#### Gaussian Noise Test

| Sigma | Baseline | Fixed Gaussian | Random Gaussian | Salt-and-Pepper |
|---:|---:|---:|---:|---:|
| 0.0 | 98.79% | 99.09% | 98.98% | 98.99% |
| 0.1 | 98.76% | 99.05% | 98.96% | 98.98% |
| 0.2 | 98.20% | 98.93% | 98.76% | 98.68% |
| 0.3 | 94.93% | 98.64% | 98.44% | 98.14% |
| 0.4 | 81.92% | 97.82% | 97.62% | 96.81% |
| 0.5 | 60.52% | 95.23% | 96.35% | 93.70% |

![Gaussian Noise Comparison](results/gaussian_comparison_accuracy.png)

#### Salt-and-Pepper Noise Test

| Amount | Baseline | Fixed Gaussian | Random Gaussian | Salt-and-Pepper |
|---:|---:|---:|---:|---:|
| 0.0 | 98.79% | 99.09% | 98.98% | 98.99% |
| 0.1 | 93.03% | 98.68% | 98.49% | 98.77% |
| 0.2 | 77.33% | 97.30% | 97.67% | 98.40% |
| 0.3 | 55.52% | 92.63% | 95.75% | 97.43% |
| 0.4 | 36.06% | 81.36% | 90.90% | 94.34% |
| 0.5 | 24.01% | 61.94% | 79.23% | 86.15% |

![Salt-and-Pepper Noise Comparison](results/salt_pepper_comparison_accuracy.png)

The results demonstrate that noise augmentation can improve
robustness even when the training and testing noise types differ.

The salt-and-pepper augmented CNN achieves the highest accuracy
at all nonzero salt-and-pepper noise levels tested.

Random Gaussian augmentation also provides better cross-noise
generalization than fixed Gaussian augmentation at higher
salt-and-pepper noise levels.

![Different Noise Training Curves](results/salt_pepper_training_curves.png)

### 4. Different CNN Architectures

The original and deeper CNN architectures are compared using
clean-image training and fixed Gaussian noise augmentation.

| Sigma | Original Baseline | Original Augmented | Deeper Baseline | Deeper Augmented |
|---:|---:|---:|---:|---:|
| 0.0 | 98.79% | 99.09% | 98.88% | 98.69% |
| 0.1 | 98.76% | 99.05% | 98.87% | 98.65% |
| 0.2 | 98.20% | 98.93% | 98.47% | 98.47% |
| 0.3 | 94.93% | 98.64% | 96.69% | 98.09% |
| 0.4 | 81.92% | 97.82% | 88.78% | 96.92% |
| 0.5 | 60.52% | 95.23% | 72.10% | 93.44% |

Without noise augmentation, the deeper CNN achieves better
robustness than the original CNN in the tested conditions.

However, the original augmented CNN outperforms the deeper
augmented CNN in this experiment.

These results indicate that increasing CNN depth does not
necessarily improve robustness after noise augmentation.

Noise augmentation remains effective at higher noise levels
for both CNN architectures.

![Architecture Robustness Comparison](results/architecture_comparison_accuracy.png)

![Architecture Training Curves](results/architecture_training_curves.png)

### 5. Performance Degradation Analysis

Performance degradation is defined as the difference between
clean-image accuracy and noisy-image accuracy for each model:

```text
Degradation = Clean Accuracy - Noisy Accuracy
```

Degradation is measured in percentage points (pp).
A smaller degradation indicates better preservation of the
model's original classification performance.

#### Degradation at the Highest Tested Noise Level

| Model | Gaussian (Sigma = 0.5) | Salt-and-Pepper (Amount = 0.5) |
|---|---:|---:|
| Baseline CNN | 38.27 pp | 74.78 pp |
| Fixed Gaussian CNN | 3.86 pp | 37.15 pp |
| Random Gaussian CNN | 2.63 pp | 19.75 pp |
| Salt-and-Pepper CNN | 5.29 pp | 12.84 pp |
| Deeper Baseline CNN | 26.78 pp | N/A |
| Deeper Augmented CNN | 5.25 pp | N/A |

The deeper CNN models were evaluated only under Gaussian noise.

![Gaussian Noise Degradation](results/gaussian_degradation.png)

![Salt-and-Pepper Noise Degradation](results/salt_pepper_degradation.png)

Random Gaussian augmentation achieves the smallest accuracy
degradation at the highest tested Gaussian noise level, while
salt-and-pepper augmentation achieves the smallest degradation
at the highest tested salt-and-pepper noise level.

## Conclusion

Noise-based data augmentation substantially improves CNN
robustness to noisy images in the conducted experiments.

Random Gaussian noise augmentation improves performance at the
highest tested Gaussian noise level and provides better
generalization to stronger salt-and-pepper noise than fixed
Gaussian augmentation.

The architecture comparison also demonstrates that noise augmentation
is effective across both investigated CNN architectures, although
increasing network depth does not necessarily provide additional
robustness.

Overall, the results suggest that both the training augmentation
strategy and CNN architecture influence robustness. Performance
degradation analysis further demonstrates how effectively each
model preserves its classification accuracy as noise increases.

## Limitations

- Only the MNIST dataset was used.
- Only Gaussian and salt-and-pepper noise were investigated.
- Experiments were conducted using one random seed.
- Only two CNN architectures were investigated.
- The augmentation probability was fixed at 50%.
- The additional convolutional layer also increased the number
  of trainable parameters, making it difficult to isolate the
  effect of network depth alone.
- The deeper CNN models were evaluated only under Gaussian noise.
- Artificial noise may not fully represent real-world image
  corruption.
- Statistical significance was not evaluated through repeated
  training runs.

## Future Work

- Evaluate the approach on more complex image datasets.
- Investigate additional noise types and image corruptions.
- Compare additional CNN architectures.
- Investigate different augmentation probabilities and noise levels.
- Conduct experiments using multiple random seeds.
- Evaluate robustness under real-world image degradation.

## References

- MNIST Dataset: https://yann.lecun.com/exdb/mnist/
- PyTorch: https://pytorch.org/
- Torchvision: https://docs.pytorch.org/vision/
- Matplotlib: https://matplotlib.org/
- Pandas: https://pandas.pydata.org/
- NumPy: https://numpy.org/


