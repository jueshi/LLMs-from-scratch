# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

from ..generate import trim_input_tensor  # noqa: F401
from .utils import KVCache
import torch


def generate_text_simple(model, idx, max_new_tokens, context_size=None, use_cache=True):
    """
    Generates text sequentially using a model, with an option for KV caching.

    This function generates text by iteratively predicting the next token and
    appending it to the input sequence. It can operate with or without a
    Key-Value (KV) cache for efficiency.

    Args:
        model (nn.Module): The language model to use for generation. Must have a
            `cfg` attribute with model configuration.
        idx (torch.Tensor): The initial context sequence of token indices.
        max_new_tokens (int): The maximum number of new tokens to generate.
        context_size (int, optional): The context size of the model. If None,
            it's inferred from `model.cfg["context_length"]`. Defaults to None.
        use_cache (bool, optional): Whether to use the KV cache for faster
            generation. Defaults to True.

    Returns:
        torch.Tensor: The generated sequence of token indices, including the
            initial context.
    """
    model.eval()
    ctx_len = context_size or model.cfg["context_length"]

    with torch.no_grad():
        if use_cache:
            cache = KVCache(n_layers=model.cfg["n_layers"])
            model.reset_kv_cache()
            logits = model(idx[:, -ctx_len:], cache=cache)

            for _ in range(max_new_tokens):
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_idx], dim=1)
                logits = model(next_idx, cache=cache)
        else:
            for _ in range(max_new_tokens):
                logits = model(idx[:, -ctx_len:], cache=None)
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_idx], dim=1)

    return idx


def generate_text_simple_stream(model, token_ids, max_new_tokens, eos_token_id=None, context_size=None):
    """
    Generates text token by token in a streaming fashion using a KV cache.

    This function yields each newly generated token, allowing for real-time
    output of the generated text. It uses a KV cache to maintain context
    efficiently.

    Args:
        model (nn.Module): The language model to use for generation.
        token_ids (torch.Tensor): The initial context sequence of token indices.
        max_new_tokens (int): The maximum number of new tokens to generate.
        eos_token_id (int, optional): The end-of-sequence token ID. If the model
            generates this token, streaming stops. Defaults to None.
        context_size (int, optional): The context size of the model. Currently
            unused in this implementation but kept for API consistency.

    Yields:
        torch.Tensor: The next generated token.
    """
    model.eval()

    with torch.no_grad():
        cache = KVCache(n_layers=model.cfg["n_layers"])
        model.reset_kv_cache()

        # Prime the cache with the initial context
        logits = model(token_ids, cache=cache)

        for _ in range(max_new_tokens):
            next_token = torch.argmax(logits[:, -1], dim=-1, keepdim=True)

            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break

            yield next_token

            token_ids = torch.cat([token_ids, next_token], dim=1)

            # Feed only the new token to the model; cache handles history
            logits = model(next_token, cache=cache)
