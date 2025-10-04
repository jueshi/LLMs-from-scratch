# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

from .utils import KVCache   # noqa: F401

import torch
import torch.nn as nn


#####################################
# Chapter 3
#####################################
class MultiHeadAttention(nn.Module):
    """
    A multi-head attention module with optional Key-Value (KV) caching.

    This implementation is a modified version of the MultiHeadAttention from Chapter 3,
    adapted to support KV caching for more efficient text generation.

    Attributes:
        d_out (int): The total dimensionality of the output.
        num_heads (int): The number of attention heads.
        head_dim (int): The dimensionality of each attention head.
        W_query (nn.Linear): The linear layer for generating queries.
        W_key (nn.Linear): The linear layer for generating keys.
        W_value (nn.Linear): The linear layer for generating values.
        out_proj (nn.Linear): The output projection layer.
        dropout (nn.Dropout): The dropout layer.
    """
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        """
        Initializes the MultiHeadAttention module.

        Args:
            d_in (int): The dimensionality of the input.
            d_out (int): The total dimensionality of the output.
            context_length (int): The length of the context window.
            dropout (float): The dropout probability.
            num_heads (int): The number of attention heads.
            qkv_bias (bool, optional): If True, adds a learnable bias to the
                query, key, and value linear layers. Defaults to False.
        """
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # Reduce the projection dim to match desired output dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, use_cache=False, start_pos=0, cache=None):
        """
        Performs the forward pass of the multi-head attention mechanism.

        Args:
            x (torch.Tensor): The input tensor of shape (b, num_tokens, d_in).
            use_cache (bool, optional): If True, enables KV caching. Defaults to False.
            start_pos (int, optional): The starting position for caching. Unused in this
                specific implementation but kept for API consistency. Defaults to 0.
            cache (tuple, optional): A tuple containing the cached keys and values.
                Defaults to None.

        Returns:
            (torch.Tensor, tuple or None): A tuple containing the output context vector
            and the updated KV cache if `use_cache` is True, otherwise None.
        """
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)  # Shape: (b, num_tokens, d_out)
        values = self.W_value(x)
        queries = self.W_query(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        if use_cache:
            if cache is not None:
                keys = torch.cat([cache[0], keys], dim=2)
                values = torch.cat([cache[1], values], dim=2)
            next_cache = (keys, values)
        else:
            next_cache = None

        seq_len = keys.size(2)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), diagonal=1)
        causal_mask = causal_mask[-num_tokens:, :][None, None, :, :]

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(causal_mask, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)  # optional projection

        return context_vec, next_cache


#####################################
# Chapter 4
#####################################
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

    This class provides a custom implementation of the GELU activation function.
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

    This module consists of two linear layers with a GELU activation in between.

    Attributes:
        layers (nn.Sequential): The sequential container for the feed-forward layers.
    """
    def __init__(self, cfg):
        """
        Initializes the FeedForward module.

        Args:
            cfg (dict): A configuration dictionary containing model parameters.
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
    A single Transformer block with optional KV caching.

    This block consists of a multi-head self-attention layer followed by a
    feed-forward network. It's adapted to support KV caching.

    Attributes:
        att (MultiHeadAttention): The multi-head attention module.
        ff (FeedForward): The feed-forward network module.
        norm1 (LayerNorm): The first layer normalization module.
        norm2 (LayerNorm): The second layer normalization module.
        drop_shortcut (nn.Dropout): The dropout layer for the residual connections.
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
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, use_cache=False, start_pos=0, cache=None):
        """
        Performs the forward pass of the Transformer block.

        Args:
            x (torch.Tensor): The input tensor.
            use_cache (bool, optional): If True, enables KV caching. Defaults to False.
            start_pos (int, optional): The starting position for caching. Defaults to 0.
            cache (tuple, optional): A tuple containing the cached keys and values
                for the attention layer. Defaults to None.

        Returns:
            (torch.Tensor, tuple or None): A tuple containing the output tensor and
            the updated KV cache for the attention layer.
        """
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x, next_cache = self.att(x, use_cache=use_cache, start_pos=start_pos, cache=cache) # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        return x, next_cache


class GPTModel(nn.Module):
    """
    A GPT-2 model with KV caching support.

    This model is an adaptation of the GPTModel from Chapter 4, modified to include
    a Key-Value (KV) cache for efficient, sequential text generation.

    Attributes:
        tok_emb (nn.Embedding): The token embedding layer.
        pos_emb (nn.Embedding): The positional embedding layer.
        drop_emb (nn.Dropout): The dropout layer for embeddings.
        trf_blocks (nn.Sequential): The sequential container for the Transformer blocks.
        final_norm (LayerNorm): The final layer normalization module.
        out_head (nn.Linear): The output linear layer.
        current_pos (int): The current position in the sequence, used for positional embeddings
            with KV caching.
        cfg (dict): The configuration dictionary for the model.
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
        self.current_pos = 0
        self.cfg = cfg

    def forward(self, in_idx, use_cache=False, cache=None):
        """
        Performs the forward pass of the GPT model.

        Args:
            in_idx (torch.Tensor): The input tensor of token indices.
            use_cache (bool, optional): If True, enables KV caching. When using the cache,
                the model expects `in_idx` to contain only the new token. Defaults to False.
            cache (KVCache, optional): An object to store and retrieve the KV cache for
                each layer. Defaults to None.

        Returns:
            torch.Tensor: The output logits over the vocabulary.
        """
        batch_size, seq_len = in_idx.shape
        pos = torch.arange(self.current_pos, self.current_pos + seq_len, device=in_idx.device)
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(pos)
        x = self.drop_emb(tok_embeds + pos_embeds)

        if use_cache:
            start_pos = self.current_pos
            self.current_pos += seq_len
        else:
            start_pos = 0

        for i, block in enumerate(self.trf_blocks):
            blk_cache = cache.get(i) if cache else None
            x, new_cache = block(x, use_cache=use_cache, start_pos=start_pos, cache=blk_cache)
            if cache:
                cache.update(i, new_cache)

        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

    def reset_kv_cache(self):
        """Resets the key-value cache by resetting the current position."""
        self.current_pos = 0
