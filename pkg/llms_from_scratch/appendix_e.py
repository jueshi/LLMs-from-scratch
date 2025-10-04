# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

import torch
import math


class LoRALayer(torch.nn.Module):
    """
    A Low-Rank Adaptation (LoRA) layer.

    This layer implements the LoRA technique by adding a low-rank adaptation
    to a linear layer. It consists of two low-rank matrices, A and B, whose
    product is scaled and added to the output of the original layer.

    Attributes:
        A (torch.nn.Parameter): The first low-rank matrix.
        B (torch.nn.Parameter): The second low-rank matrix.
        alpha (float): The scaling factor for the LoRA output.
        rank (int): The rank of the low-rank matrices.
    """
    def __init__(self, in_dim, out_dim, rank, alpha):
        """
        Initializes the LoRALayer.

        Args:
            in_dim (int): The input dimension.
            out_dim (int): The output dimension.
            rank (int): The rank for the low-rank decomposition.
            alpha (float): The scaling factor.
        """
        super().__init__()
        self.A = torch.nn.Parameter(torch.empty(in_dim, rank))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # similar to standard weight initialization
        self.B = torch.nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha
        self.rank = rank

    def forward(self, x):
        """
        Performs the forward pass of the LoRA layer.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor after applying the LoRA transformation.
        """

        x = (self.alpha / self.rank) * (x @ self.A @ self.B)
        return x


class LinearWithLoRA(torch.nn.Module):
    """
    A wrapper class that combines a standard linear layer with a LoRA layer.

    This module allows for the application of Low-Rank Adaptation to a pre-existing
    linear layer without modifying its original weights.

    Attributes:
        linear (torch.nn.Linear): The original linear layer.
        lora (LoRALayer): The LoRA layer that adapts the linear layer.
    """
    def __init__(self, linear, rank, alpha):
        """
        Initializes the LinearWithLoRA module.

        Args:
            linear (torch.nn.Linear): The linear layer to be adapted.
            rank (int): The rank for the LoRA layer.
            alpha (float): The scaling factor for the LoRA layer.
        """
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )

    def forward(self, x):
        """
        Performs the forward pass of the combined linear and LoRA layers.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor, which is the sum of the original
            linear layer's output and the LoRA layer's output.
        """
        return self.linear(x) + self.lora(x)


def replace_linear_with_lora(model, rank, alpha):
    """
    Recursively replaces all `torch.nn.Linear` layers in a model with `LinearWithLoRA` layers.

    This function traverses the model's module hierarchy and wraps each `nn.Linear`
    layer with a `LinearWithLoRA` layer.

    Args:
        model (torch.nn.Module): The model in which to replace the linear layers.
        rank (int): The rank to be used for the LoRA layers.
        alpha (float): The scaling factor to be used for the LoRA layers.
    """
    for name, module in model.named_children():
        if isinstance(module, torch.nn.Linear):
            # Replace the Linear layer with LinearWithLoRA
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            # Recursively apply the same function to child modules
            replace_linear_with_lora(module, rank, alpha)
