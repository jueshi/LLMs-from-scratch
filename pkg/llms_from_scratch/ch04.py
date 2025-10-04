# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

from .ch03 import MultiHeadAttention, PyTorchMultiHeadAttention
import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """
    A custom Layer Normalization module.

    This module normalizes the features of an input tensor and applies a learnable
    affine transformation.

    Attributes:
        eps (float): A small value added to the denominator for numerical stability.
        scale (nn.Parameter): The learnable scale parameter.
        shift (nn.Parameter): The learnable shift parameter.
    """
    def __init__(self, emb_dim):
        """
        Initializes the LayerNorm module.

        Args:
            emb_dim (int): The dimensionality of the embedding.
        """
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        """
        Performs the forward pass of the Layer Normalization.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The normalized and transformed tensor.
        """
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """
    An implementation of the GELU (Gaussian Error Linear Unit) activation function.

    This class provides a custom implementation of the GELU activation function,
    which is commonly used in Transformer models.
    """
    def __init__(self):
        """Initializes the GELU module."""
        super().__init__()

    def forward(self, x):
        """
        Performs the forward pass of the GELU activation.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The tensor after applying the GELU activation.
        """
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    """
    A standard feed-forward network for Transformer blocks.

    This module consists of two linear layers with a GELU activation in between,
    as is typical in Transformer architectures.

    Attributes:
        layers (nn.Sequential): The sequential container for the feed-forward layers.
    """
    def __init__(self, cfg):
        """
        Initializes the FeedForward module.

        Args:
            cfg (dict): A configuration dictionary containing model parameters such as
                `emb_dim`.
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        """
        Performs the forward pass of the feed-forward network.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        return self.layers(x)


class TransformerBlock(nn.Module):
    """
    A single Transformer block.

    This block consists of a multi-head self-attention layer followed by a
    feed-forward network. Layer normalization and residual connections are
    applied around each of these two sub-layers.

    Attributes:
        att (MultiHeadAttention): The multi-head attention module.
        ff (FeedForward): The feed-forward network module.
        norm1 (LayerNorm): The first layer normalization module.
        norm2 (LayerNorm): The second layer normalization module.
        drop_resid (nn.Dropout): The dropout layer for the residual connections.
    """
    def __init__(self, cfg):
        """
        Initializes the TransformerBlock module.

        Args:
            cfg (dict): A configuration dictionary containing model parameters.
        """
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_resid = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        """
        Performs the forward pass of the Transformer block.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)   # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_resid(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_resid(x)
        x = x + shortcut  # Add the original input back

        return x


class GPTModel(nn.Module):
    """
    A GPT (Generative Pre-trained Transformer) model.

    This model consists of an embedding layer, a stack of Transformer blocks,
    and a final output layer.

    Attributes:
        tok_emb (nn.Embedding): The token embedding layer.
        pos_emb (nn.Embedding): The positional embedding layer.
        drop_emb (nn.Dropout): The dropout layer for embeddings.
        trf_blocks (nn.Sequential): The sequential container for the Transformer blocks.
        final_norm (LayerNorm): The final layer normalization module.
        out_head (nn.Linear): The output linear layer.
    """
    def __init__(self, cfg):
        """
        Initializes the GPTModel module.

        Args:
            cfg (dict): A configuration dictionary containing model parameters.
        """
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        """
        Performs the forward pass of the GPT model.

        Args:
            in_idx (torch.Tensor): The input tensor of token indices.

        Returns:
            torch.Tensor: The output logits over the vocabulary.
        """
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


def generate_text_simple(model, idx, max_new_tokens, context_size):
    """
    Generates text using a trained GPT model.

    This function generates `max_new_tokens` tokens of text by iteratively
    predicting the next token based on the current context.

    Args:
        model (GPTModel): The trained GPT model.
        idx (torch.Tensor): The initial context, as a tensor of token indices.
        max_new_tokens (int): The maximum number of new tokens to generate.
        context_size (int): The size of the context window for the model.

    Returns:
        torch.Tensor: The generated sequence of token indices, including the
            initial context.
    """
    # idx is (B, T) array of indices in the current context
    for _ in range(max_new_tokens):

        # Crop current context if it exceeds the supported context size
        # E.g., if LLM supports only 5 tokens, and the context size is 10
        # then only the last 5 tokens are used as context
        idx_cond = idx[:, -context_size:]

        # Get the predictions
        with torch.no_grad():
            logits = model(idx_cond)

        # Focus only on the last time step
        # (batch, n_token, vocab_size) becomes (batch, vocab_size)
        logits = logits[:, -1, :]

        # Get the idx of the vocab entry with the highest logits value
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)

        # Append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, n_tokens+1)

    return idx

######################
# Bonus
######################


class FeedForwardFast(nn.Module):
    """
    A faster version of the feed-forward network using PyTorch's optimized GELU.

    This module is similar to `FeedForward` but uses `nn.GELU(approximate="tanh")`
    for potentially better performance.

    Attributes:
        layers (nn.Sequential): The sequential container for the feed-forward layers.
    """
    def __init__(self, cfg):
        """
        Initializes the FeedForwardFast module.

        Args:
            cfg (dict): A configuration dictionary containing model parameters such as
                `emb_dim`.
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        """
        Performs the forward pass of the fast feed-forward network.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        return self.layers(x)


class TransformerBlockFast(nn.Module):
    """
    A faster version of the Transformer block using optimized components.

    This block uses `PyTorchMultiHeadAttention` and `FeedForwardFast` for
    improved performance.

    Attributes:
        att (PyTorchMultiHeadAttention): The optimized multi-head attention module.
        ff (FeedForwardFast): The fast feed-forward network module.
        norm1 (nn.LayerNorm): The first layer normalization module.
        norm2 (nn.LayerNorm): The second layer normalization module.
        drop_shortcut (nn.Dropout): The dropout layer for the residual connections.
    """
    def __init__(self, cfg):
        """
        Initializes the TransformerBlockFast module.

        Args:
            cfg (dict): A configuration dictionary containing model parameters.
        """
        super().__init__()
        self.att = PyTorchMultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForwardFast(cfg)
        self.norm1 = nn.LayerNorm(cfg["emb_dim"])
        self.norm2 = nn.LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        """
        Performs the forward pass of the fast Transformer block.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)   # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        return x


class GPTModelFast(nn.Module):
    """
    A faster variant of GPTModel optimized for training speed.

    This version is only marginally faster on CPU (~1.02x) but significantly
    faster on GPU (~2.05x) during training, thanks to optimized CUDA kernels
    and FlashAttention support.

    Key differences from the original GPTModel:
    1. Uses PyTorch's built-in LayerNorm instead of a custom implementation.
    2. Uses PyTorch's built-in GELU instead of a custom implementation.
    3. Uses PyTorch's scaled_dot_product_attention instead of a custom MultiHeadAttention.
    4. Automatically enables FlashAttention on compatible GPUs.

    Attributes:
        tok_emb (nn.Embedding): The token embedding layer.
        pos_emb (nn.Embedding): The positional embedding layer.
        drop_emb (nn.Dropout): The dropout layer for embeddings.
        trf_blocks (nn.Sequential): The sequential container for the Transformer blocks.
        final_norm (nn.LayerNorm): The final layer normalization module.
        out_head (nn.Linear): The output linear layer.
    """
    def __init__(self, cfg):
        """
        Initializes the GPTModelFast module.

        Args:
            cfg (dict): A configuration dictionary containing model parameters.
        """
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlockFast(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = nn.LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        """
        Performs the forward pass of the fast GPT model.

        Args:
            in_idx (torch.Tensor): The input tensor of token indices.

        Returns:
            torch.Tensor: The output logits over the vocabulary.
        """
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits
