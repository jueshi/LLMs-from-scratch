# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

from ..generate import trim_input_tensor  # noqa: F401
from .utils import KVCache
import torch


def generate_text_simple(model, idx, max_new_tokens, context_size=None, use_cache=True):
    """
    Generates text sequentially for a batch of inputs, with an option for KV caching.

    This function supports batched text generation. It iteratively predicts the
    next token for each sequence in the batch and appends it. It can operate
    with or without a Key-Value (KV) cache for efficiency.

    Args:
        model (nn.Module): The language model to use for generation. Must have a
            `cfg` attribute with model configuration and support batched inference.
        idx (torch.Tensor): The initial batch of context sequences of token indices.
            Shape: (batch_size, sequence_length).
        max_new_tokens (int): The maximum number of new tokens to generate for each sequence.
        context_size (int, optional): The context size of the model. If None,
            it's inferred from `model.cfg["context_length"]`. Defaults to None.
        use_cache (bool, optional): Whether to use the KV cache for faster
            generation. Defaults to True.

    Returns:
        torch.Tensor: The generated sequences of token indices for the entire batch,
            including the initial context.
    """
    model.eval()
    ctx_len = context_size or model.cfg["context_length"]
    batch_size = idx.size(0)

    with torch.no_grad():
        if use_cache:
            # initialize cache and positions
            cache = KVCache(n_layers=model.cfg["n_layers"], batch_size=batch_size)
            model.reset_kv_cache(batch_size=batch_size, device=idx.device)

            # initial full-context pass
            input_ids = idx[:, -ctx_len:]
            seq_len = input_ids.size(1)
            start_pos = model.current_pos.clone()
            logits = model(
                input_ids,
                cache=cache,
                start_pos=start_pos
            )
            model.current_pos += seq_len

            # iterative generation
            for _ in range(max_new_tokens):
                next_token = logits[:, -1].argmax(dim=-1, keepdim=True)  # (B, 1)
                logits = model(
                    next_token,
                    cache=cache,
                    start_pos=model.current_pos.clone()
                )
                model.current_pos += 1
                idx = torch.cat([idx, next_token], dim=1)
        else:
            # no cache
            for _ in range(max_new_tokens):
                input_ids = idx[:, -ctx_len:]
                logits = model(input_ids, cache=None, start_pos=None)
                next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_token], dim=1)

    return idx
