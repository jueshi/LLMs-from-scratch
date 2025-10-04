# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

import torch
from torch.utils.data import Dataset


class NeuralNetwork(torch.nn.Module):
    """
    A simple feed-forward neural network with two hidden layers.

    This network consists of two hidden layers with ReLU activation functions and
    a final linear output layer.

    Attributes:
        layers (torch.nn.Sequential): The sequential container for the layers of the network.
    """
    def __init__(self, num_inputs, num_outputs):
        """
        Initializes the NeuralNetwork.

        Args:
            num_inputs (int): The number of input features.
            num_outputs (int): The number of output units.
        """
        super().__init__()

        self.layers = torch.nn.Sequential(

            # 1st hidden layer
            torch.nn.Linear(num_inputs, 30),
            torch.nn.ReLU(),

            # 2nd hidden layer
            torch.nn.Linear(30, 20),
            torch.nn.ReLU(),

            # output layer
            torch.nn.Linear(20, num_outputs),
        )

    def forward(self, x):
        """
        Performs the forward pass of the neural network.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output logits from the network.
        """
        logits = self.layers(x)
        return logits


class ToyDataset(Dataset):
    """
    A simple PyTorch Dataset for a toy dataset.

    This class wraps feature and label tensors into a PyTorch Dataset.

    Attributes:
        features (torch.Tensor): The input features.
        labels (torch.Tensor): The corresponding labels.
    """
    def __init__(self, X, y):
        """
        Initializes the ToyDataset.

        Args:
            X (torch.Tensor): A tensor of input features.
            y (torch.Tensor): A tensor of corresponding labels.
        """
        self.features = X
        self.labels = y

    def __getitem__(self, index):
        """
        Retrieves a sample from the dataset at the specified index.

        Args:
            index (int): The index of the sample to retrieve.

        Returns:
            (torch.Tensor, torch.Tensor): A tuple containing a single feature
            and its corresponding label.
        """
        one_x = self.features[index]
        one_y = self.labels[index]
        return one_x, one_y

    def __len__(self):
        """
        Returns the total number of samples in the dataset.

        Returns:
            int: The number of samples.
        """
        return self.labels.shape[0]
