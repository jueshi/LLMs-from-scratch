# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

from .utils import KVCache   # noqa: F401
from ..qwen3 import (   # noqa: F401
    QWEN_CONFIG_06_B, QWEN3_CONFIG_1_7B, QWEN3_CONFIG_4B,
    QWEN3_CONFIG_8B, QWEN3_CONFIG_14B, QWEN3_CONFIG_32B,
    Qwen3Tokenizer, load_weights_into_qwen,
    download_from_huggingface,
    download_from_huggingface_from_snapshots
)

import torch
import torch.nn as nn


class Qwen3Model(nn.Module):
    """
    A Qwen-3-like model with Key-Value (KV) caching support.

    This model is an adaptation of the Qwen3Model, modified to include a KV
    cache for efficient, sequential text generation.

    Attributes:
        tok_emb (nn.Embedding): The token embedding layer.
        trf_blocks (nn.ModuleList): A list of transformer blocks.
        final_norm (RMSNorm): The final root mean square normalization layer.
        out_head (nn.Linear): The output linear layer.
        cos (torch.Tensor): The precomputed cosine values for RoPE.
        sin (torch.Tensor): The precomputed sine values for RoPE.
        cfg (dict): The model configuration dictionary.
        current_pos (int): The current position in the sequence for KV caching.
    """
    def __init__(self, cfg):
        """
        Initializes the Qwen3Model with KV caching support.

        Args:
            cfg (dict): A configuration dictionary containing model parameters.
        """
        super().__init__()

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])
        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])

        if cfg["head_dim"] is None:
            head_dim = cfg["emb_dim"] // cfg["n_heads"]
        else:
            head_dim = cfg["head_dim"]
        cos, sin = compute_rope_params(
            head_dim=head_dim,
            theta_base=cfg["rope_base"],
            context_length=cfg["context_length"]
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.cfg = cfg
        self.current_pos = 0

    def forward(self, in_idx, cache=None):
        """
        Performs the forward pass of the Qwen-3 model with KV caching.

        Args:
            in_idx (torch.Tensor): The input tensor of token indices.
            cache (KVCache, optional): An object to store and retrieve the KV
                cache for each layer. Defaults to None.

        Returns:
            torch.Tensor: The output logits over the vocabulary.
        """
        tok_embeds = self.tok_emb(in_idx)
        x = tok_embeds

        num_tokens = x.shape[1]
        if cache is not None:
            pos_start = self.current_pos
            pos_end = pos_start + num_tokens
            self.current_pos = pos_end
            mask = torch.triu(
                torch.ones(pos_end, pos_end, device=x.device, dtype=torch.bool), diagonal=1
            )[pos_start:pos_end, :pos_end]
        else:
            pos_start = 0
            mask = torch.triu(
                torch.ones(num_tokens, num_tokens, device=x.device, dtype=torch.bool), diagonal=1
            )
        mask = mask[None, None, :, :]

        for i, block in enumerate(self.trf_blocks):
            blk_cache = cache.get(i) if cache else None
            x, new_blk_cache = block(x, mask, self.cos, self.sin,
                                     start_pos=pos_start,
                                     cache=blk_cache)
            if cache is not None:
                cache.update(i, new_blk_cache)

        x = self.final_norm(x)
        logits = self.out_head(x.to(self.cfg["dtype"]))
        return logits

    def reset_kv_cache(self):
        """Resets the Key-Value cache by resetting the current position."""
        self.current_pos = 0


class TransformerBlock(nn.Module):
    """
    A Transformer block for the Qwen-3 model, adapted for KV caching.

    Attributes:
        att (GroupedQueryAttention): The grouped-query attention module.
        ff (nn.Module): The feed-forward network (either FeedForward or MoEFeedForward).
        norm1 (RMSNorm): The first RMS normalization layer.
        norm2 (RMSNorm): The second RMS normalization layer.
    """
    def __init__(self, cfg):
        """
        Initializes the TransformerBlock.

        Args:
            cfg (dict): A configuration dictionary containing model parameters.
        """
        super().__init__()
        self.att = GroupedQueryAttention(
            d_in=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            head_dim=cfg["head_dim"],
            num_kv_groups=cfg["n_kv_groups"],
            qk_norm=cfg["qk_norm"],
            dtype=cfg["dtype"]
        )
        if "num_experts" in cfg and cfg["num_experts"] > 0:
            self.ff = MoEFeedForward(cfg)
        else:
            self.ff = FeedForward(cfg)
        self.norm1 = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.norm2 = RMSNorm(cfg["emb_dim"], eps=1e-6)

    def forward(self, x, mask, cos, sin, start_pos=0, cache=None):
        """
        Performs the forward pass of the transformer block with KV caching.

        Args:
            x (torch.Tensor): The input tensor.
            mask (torch.Tensor): The causal attention mask.
            cos (torch.Tensor): The cosine values for RoPE.
            sin (torch.Tensor): The sine values for RoPE.
            start_pos (int, optional): The starting position for caching.
            cache (tuple, optional): The KV cache from the previous step.

        Returns:
            (torch.Tensor, tuple): A tuple containing the output tensor and the
            updated KV cache.
        """
        shortcut = x
        x = self.norm1(x)
        x, next_cache = self.att(x, mask, cos, sin, start_pos=start_pos, cache=cache)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = x + shortcut

        return x, next_cache


class FeedForward(nn.Module):
    """
    The feed-forward network for the Qwen-3 transformer block.

    This module uses SwiGLU activation.

    Attributes:
        fc1 (nn.Linear): The first linear layer.
        fc2 (nn.Linear): The second linear layer (for the gate).
        fc3 (nn.Linear): The third linear layer (the output projection).
    """
    def __init__(self, cfg):
        """
        Initializes the FeedForward network.

        Args:
            cfg (dict): A configuration dictionary containing model parameters.
        """
        super().__init__()
        self.fc1 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc2 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc3 = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], dtype=cfg["dtype"], bias=False)

    def forward(self, x):
        """
        Performs the forward pass of the feed-forward network.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        x_fc1 = self.fc1(x)
        x_fc2 = self.fc2(x)
        x = nn.functional.silu(x_fc1) * x_fc2
        return self.fc3(x)


class MoEFeedForward(nn.Module):
    """
    A Mixture of Experts (MoE) feed-forward network with KV caching support.

    Attributes:
        num_experts_per_tok (int): The number of experts to use for each token.
        num_experts (int): The total number of experts.
        emb_dim (int): The embedding dimension.
        gate (nn.Linear): The gating network that determines expert weights.
        fc1 (nn.ModuleList): List of the first linear layers for each expert.
        fc2 (nn.ModuleList): List of the second linear layers for each expert.
        fc3 (nn.ModuleList): List of the third linear layers for each expert.
    """
    def __init__(self, cfg):
        """
        Initializes the MoEFeedForward network.

        Args:
            cfg (dict): A configuration dictionary containing MoE parameters.
        """
        super().__init__()
        self.num_experts_per_tok = cfg["num_experts_per_tok"]
        self.num_experts = cfg["num_experts"]
        self.emb_dim = cfg["emb_dim"]
        self.gate = nn.Linear(cfg["emb_dim"], cfg["num_experts"], bias=False, dtype=cfg["dtype"])

        self.fc1 = nn.ModuleList([nn.Linear(cfg["emb_dim"], cfg["moe_intermediate_size"], bias=False, dtype=cfg["dtype"])
                                  for _ in range(cfg["num_experts"])])
        self.fc2 = nn.ModuleList([nn.Linear(cfg["emb_dim"], cfg["moe_intermediate_size"], bias=False, dtype=cfg["dtype"])
                                  for _ in range(cfg["num_experts"])])
        self.fc3 = nn.ModuleList([nn.Linear(cfg["moe_intermediate_size"], cfg["emb_dim"], bias=False, dtype=cfg["dtype"])
                                  for _ in range(cfg["num_experts"])])

    def forward(self, x):
        """
        Performs the forward pass of the MoE feed-forward network.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        scores = self.gate(x)
        topk_scores, topk_indices = torch.topk(scores, self.num_experts_per_tok, dim=-1)
        topk_probs = torch.softmax(topk_scores, dim=-1)

        batch, seq_len, _ = x.shape
        x_flat = x.reshape(batch * seq_len, -1)
        out_flat = torch.zeros(batch * seq_len, self.emb_dim, device=x.device, dtype=x.dtype)

        topk_indices_flat = topk_indices.reshape(-1, self.num_experts_per_tok)
        topk_probs_flat = topk_probs.reshape(-1, self.num_experts_per_tok)

        unique_experts = torch.unique(topk_indices_flat)

        for expert_id_tensor in unique_experts:
            expert_id = int(expert_id_tensor.item())
            mask = topk_indices_flat == expert_id
            if not mask.any():
                continue

            token_mask = mask.any(dim=-1)
            selected_idx = token_mask.nonzero(as_tuple=False).squeeze(-1)
            if selected_idx.numel() == 0:
                continue

            expert_input = x_flat.index_select(0, selected_idx)
            hidden = torch.nn.functional.silu(self.fc1[expert_id](expert_input)) * self.fc2[expert_id](expert_input)
            expert_out = self.fc3[expert_id](hidden)

            mask_selected = mask[selected_idx]
            slot_indices = mask_selected.int().argmax(dim=-1, keepdim=True)
            selected_probs = torch.gather(topk_probs_flat.index_select(0, selected_idx), dim=-1, index=slot_indices).squeeze(-1)

            out_flat.index_add_(0, selected_idx, expert_out * selected_probs.unsqueeze(-1))

        return out_flat.reshape(batch, seq_len, self.emb_dim)


class GroupedQueryAttention(nn.Module):
    """
    A grouped-query attention module for Qwen-3 with KV caching.

    Attributes:
        num_heads (int): The number of query heads.
        num_kv_groups (int): The number of key-value head groups.
        group_size (int): The number of query heads per key-value group.
        head_dim (int): The dimension of each head.
        d_out (int): The output dimension.
        W_query (nn.Linear): The weight matrix for queries.
        W_key (nn.Linear): The weight matrix for keys.
        W_value (nn.Linear): The weight matrix for values.
        out_proj (nn.Linear): The output projection layer.
        q_norm (RMSNorm, optional): Normalization for queries.
        k_norm (RMSNorm, optional): Normalization for keys.
    """
    def __init__(
        self, d_in, num_heads, num_kv_groups, head_dim=None, qk_norm=False, dtype=None
    ):
        """
        Initializes the GroupedQueryAttention module.

        Args:
            d_in (int): The input dimension.
            num_heads (int): The number of query heads.
            num_kv_groups (int): The number of key-value head groups.
            head_dim (int, optional): The dimension of each head.
            qk_norm (bool, optional): Whether to apply normalization to queries and keys.
            dtype (torch.dtype, optional): The data type for the weights.
        """
        super().__init__()
        assert num_heads % num_kv_groups == 0, "num_heads must be divisible by num_kv_groups"

        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups

        if head_dim is None:
            assert d_in % num_heads == 0, "`d_in` must be divisible by `num_heads` if `head_dim` is not set"
            head_dim = d_in // num_heads

        self.head_dim = head_dim
        self.d_out = num_heads * head_dim

        self.W_query = nn.Linear(d_in, self.d_out, bias=False, dtype=dtype)
        self.W_key = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
        self.W_value = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)

        self.out_proj = nn.Linear(self.d_out, d_in, bias=False, dtype=dtype)

        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)
            self.k_norm = RMSNorm(head_dim, eps=1e-6)
        else:
            self.q_norm = self.k_norm = None

    def forward(self, x, mask, cos, sin, start_pos=0, cache=None):
        """
        Performs the forward pass of the grouped-query attention with KV caching.

        Args:
            x (torch.Tensor): The input tensor.
            mask (torch.Tensor): The causal attention mask.
            cos (torch.Tensor): The cosine values for RoPE.
            sin (torch.Tensor): The sine values for RoPE.
            start_pos (int, optional): The starting position for caching.
            cache (tuple, optional): The KV cache from the previous step.

        Returns:
            (torch.Tensor, tuple): A tuple containing the output context vector
            and the updated KV cache.
        """
        b, num_tokens, _ = x.shape

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys_new = keys.view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)
        values_new = values.view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)

        if self.q_norm:
            queries = self.q_norm(queries)
        if self.k_norm:
            keys_new = self.k_norm(keys_new)

        queries = apply_rope(queries, cos, sin, offset=start_pos)
        keys_new = apply_rope(keys_new, cos, sin, offset=start_pos)

        if cache is not None:
            prev_k, prev_v = cache
            keys = torch.cat([prev_k, keys_new], dim=2)
            values = torch.cat([prev_v, values_new], dim=2)
            next_cache = (keys, values)
        else:
            keys, values = keys_new, values_new
            next_cache = (keys, values)

        keys = keys.repeat_interleave(self.group_size, dim=1)
        values = values.repeat_interleave(self.group_size, dim=1)

        attn_scores = queries @ keys.transpose(2, 3)
        attn_scores = attn_scores.masked_fill(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)

        context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        return self.out_proj(context), next_cache


def compute_rope_params(head_dim, theta_base=10_000, context_length=4096, dtype=torch.float32):
    """
    Computes the Rotary Positional Embedding (RoPE) parameters.

    Args:
        head_dim (int): The dimension of each attention head.
        theta_base (float, optional): The base for the theta calculation.
        context_length (int, optional): The maximum context length.
        dtype (torch.dtype, optional): The data type for the parameters.

    Returns:
        (torch.Tensor, torch.Tensor): A tuple containing the cosine and sine parameters.
    """
    assert head_dim % 2 == 0, "Embedding dimension must be even"

    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=dtype)[: (head_dim // 2)].float() / head_dim))
    positions = torch.arange(context_length, dtype=dtype)
    angles = positions[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=1)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin


def apply_rope(x, cos, sin, offset=0):
    """
    Applies Rotary Positional Embedding (RoPE) to the input tensor with an offset.

    Args:
        x (torch.Tensor): The input tensor.
        cos (torch.Tensor): The precomputed cosine values.
        sin (torch.Tensor): The precomputed sine values.
        offset (int, optional): The starting position offset for RoPE.

    Returns:
        torch.Tensor: The tensor with RoPE applied.
    """
    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dimension must be even"
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2:]
    cos = cos[offset:offset + seq_len, :].unsqueeze(0).unsqueeze(0)
    sin = sin[offset:offset + seq_len, :].unsqueeze(0).unsqueeze(0)
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)
    return x_rotated.to(dtype=x.dtype)


class RMSNorm(nn.Module):
    """
    A Root Mean Square Normalization module.

    Attributes:
        eps (float): A small value added for numerical stability.
        qwen3_compatible (bool): Flag for Qwen-3 compatibility mode.
        scale (nn.Parameter): The learnable scale parameter.
        shift (nn.Parameter, optional): The learnable shift parameter.
    """
    def __init__(self, emb_dim, eps=1e-6, bias=False, qwen3_compatible=True):
        """
        Initializes the RMSNorm module.

        Args:
            emb_dim (int): The embedding dimension.
            eps (float, optional): A small value for numerical stability.
            bias (bool, optional): Whether to include a learnable shift parameter.
            qwen3_compatible (bool, optional): Whether to use Qwen-3 compatibility mode.
        """
        super().__init__()
        self.eps = eps
        self.qwen3_compatible = qwen3_compatible
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim)) if bias else None

    def forward(self, x):
        """
        Performs the forward pass of the RMS Normalization.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The normalized tensor.
        """
        input_dtype = x.dtype

        if self.qwen3_compatible:
            x = x.to(torch.float32)

        variance = x.pow(2).mean(dim=-1, keepdim=True)
        norm_x = x * torch.rsqrt(variance + self.eps)
        norm_x = norm_x * self.scale

        if self.shift is not None:
            norm_x = norm_x + self.shift

        return norm_x.to(input_dtype)
