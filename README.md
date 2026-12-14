# Improving CNN Robustness to Noisy Images Using Data Augmentation

## Project Overview

This project investigates how Gaussian noise affects CNN classification accuracy and whether noise-based data augmentation can improve model robustness using the MNIST dataset.

## Methodology

Two CNN models are trained using the same architecture and training settings:

- Baseline CNN: trained on clean images.
- Augmented CNN: trained on clean and noisy images.

For the augmented model, each training image has a 50% probability of receiving Gaussian noise with a standard deviation of 0.3.

Both models are evaluated using the same test images and noise realizations under different noise levels.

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
| Trainable parameters | 421,642 |
| Training noise sigma | 0.3 |
| Augmentation probability | 50% |
| Test noise levels | 0.0–0.5 |

## Project Structure

- `dataset.py`: MNIST loading and dataset splitting.
- `augmentation.py`: Gaussian noise generation and verification.
- `model.py`: CNN architecture.
- `train.py`: Model training and validation.
- `evaluate.py`: Model evaluation under different noise levels.
- `visualize.py`: Experimental result visualization.
- `demo.py`: Sample image classification.
- `models/`: Trained model weights.
- `results/`: Experimental data and figures.
- `requirements.txt`: Python dependencies.
- `.gitignore`: Files and directories excluded from Git.
- `README.md`: Project documentation.

## Installation

The project was developed using Python 3.14.2 and PyTorch on CPU.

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

The MNIST dataset is downloaded automatically when the data loader is called.

## Usage

### 1. Load and verify the dataset

```bash
python dataset.py
```

### 2. Generate and verify Gaussian noise

```bash
python augmentation.py
```

### 3. Verify the CNN architecture

```bash
python model.py
```

### 4. Train both CNN models

```bash
python train.py
```

### 5. Evaluate the trained models

```bash
python evaluate.py
```

### 6. Generate experimental figures

```bash
python visualize.py
```

### 7. Run the prediction demo

```bash
python demo.py
```

Pretrained model weights are included in the `models/` directory. Retraining is not required for evaluation or demonstration.

Running the training script again will overwrite the existing model weights and training histories.

## Experimental Results

| Noise Level (Sigma) | Baseline CNN | Augmented CNN | Improvement (pp) |
|---:|---:|---:|---:|
| 0.0 | 98.79% | 99.09% | +0.30 |
| 0.1 | 98.76% | 99.05% | +0.29 |
| 0.2 | 98.20% | 98.93% | +0.73 |
| 0.3 | 94.93% | 98.64% | +3.71 |
| 0.4 | 81.92% | 97.82% | +15.90 |
| 0.5 | 60.52% | 95.23% | +34.71 |

The improvement is measured in percentage points (pp).

### Noise Examples

![Gaussian Noise Examples](results/noise_examples.png)

### Classification Accuracy

![Noise Robustness](results/noise_accuracy.png)

### Training and Validation Curves

![Training Curves](results/training_curves.png)

## Limitations

- Only the MNIST dataset was used.
- Only Gaussian noise was investigated.
- Experiments were conducted using one random seed.
- Only one training noise level and augmentation probability were evaluated.
- Statistical significance was not evaluated through repeated training runs.

## References

- MNIST Dataset: https://yann.lecun.com/exdb/mnist/
- PyTorch: https://pytorch.org/
- Torchvision: https://docs.pytorch.org/vision/
- Matplotlib: https://matplotlib.org/
- Pandas: https://pandas.pydata.org/
- NumPy: https://numpy.org/


