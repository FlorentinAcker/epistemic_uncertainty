import torch 
import torch.nn as nn
import torch.nn.functional as F


class LogisticRegression(nn.Module):
    """
    Multinomial logistic regression baseline for MNIST.

    This model applies a single linear layer to flattened 28×28 grayscale images
    to produce unnormalized class scores (logits) over 10 classes. It is used as
    a simple linear baseline to assess the added value of deeper architectures
    and Bayesian approximations.
    """

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(28 * 28, 10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, 1, 28, 28).

        Returns
        -------
        torch.Tensor
            Logits of shape (B, 10) for the 10 MNIST classes.
        """
        x = x.flatten(1)
        x = self.linear(x)
        return x


class ShallowMLP(nn.Module):
    """
    Shallow fully connected MLP baseline for MNIST.

    The network operates on flattened 28×28 images, passes them through
    `depth` hidden layers of width `width` with ReLU activations, and outputs
    logits over 10 classes. This serves as a minimal non-linear baseline between
    logistic regression and convolutional networks.
    """

    def __init__(self, width: int = 128, depth: int = 2):
        super().__init__()
        sizes = [28 * 28] + [width] * depth + [10]
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.sequence = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, 1, 28, 28).

        Returns
        -------
        torch.Tensor
            Logits of shape (B, 10).
        """
        x = x.flatten(1)
        x = self.sequence(x)
        return x


class DeterministicCNN(nn.Module):
    """
    Deterministic CNN baseline for MNIST without dropout.

    This architecture applies a single convolutional block (Conv-BN-ReLU-MaxPool)
    followed by a linear classifier. It is used as a standard deterministic
    convolutional baseline for accuracy and calibration, without explicit
    Bayesian approximation.
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Linear(14 * 14 * 32, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, 1, 28, 28).

        Returns
        -------
        torch.Tensor
            Logits of shape (B, 10).
        """
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class CNN(nn.Module):
    """
    CNN with dropout for uncertainty-aware experiments on MNIST.

    The network consists of two Conv-BN-ReLU-MaxPool blocks followed by a
    fully connected layer with dropout and a final linear classifier. The
    dropout layer is used both for regularization during training and for
    Monte Carlo Dropout at test time to approximate epistemic uncertainty.
    """

    def __init__(self):
        super().__init__()
        # Convolutional feature extractor
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)

        # Fully connected classifier with dropout
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, 1, 28, 28).

        Returns
        -------
        torch.Tensor
            Logits of shape (B, 10).
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)

        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x
