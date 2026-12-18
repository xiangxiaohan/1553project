import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    """A convolutional neural network for MNIST digit classification."""

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        """Extract image features and return ten classification logits."""

        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))

        x = torch.flatten(x, 1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x


class DeeperCNN(nn.Module):
    """A deeper CNN with three convolutional layers."""

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        # Additional convolutional layer for deeper feature extraction
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Keep the fully connected layers identical to the original CNN
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        """Extract features using three convolutional layers."""

        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))

        # Preserve the 64 x 7 x 7 feature map dimensions
        x = F.relu(self.conv3(x))

        x = torch.flatten(x, 1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x


if __name__ == "__main__":

    torch.manual_seed(16)

    # Create a batch of sample MNIST images
    images = torch.rand(64, 1, 28, 28)

    # Check both CNN architectures
    for model_class in [CNN, DeeperCNN]:

        model = model_class()
        outputs = model(images)

        # Verify that both models return ten logits per image
        assert outputs.shape == (64, 10)

        print(f"\nModel: {model_class.__name__}")
        print(model)
        print("Input shape:", images.shape)
        print("Output shape:", outputs.shape)
        print(
            "Total parameters:",
            sum(p.numel() for p in model.parameters())
        )

    print("\nAll model validation checks passed.")