# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# Additional utility and helper functions for text generation not covered
# in the main chapters

def trim_input_tensor(input_ids_tensor, context_len, max_new_tokens):
    """
    Trims an input tensor to ensure it fits within the model's context window.

    This function left-truncates the input tensor if its length plus the maximum
    number of new tokens to be generated exceeds the model's context length. This
    prevents errors during generation with long prompts.

    Args:
        input_ids_tensor (torch.Tensor): The input tensor of token IDs, with shape
            (batch_size, sequence_length).
        context_len (int): The context length of the model.
        max_new_tokens (int): The maximum number of new tokens to be generated.

    Returns:
        torch.Tensor: The potentially truncated input tensor.
    """
    assert max_new_tokens < context_len
    keep_len = max(1, context_len - max_new_tokens)

    # If the prompt is too long, left-truncate to keep_len
    if input_ids_tensor.shape[1] > keep_len:
        input_ids_tensor = input_ids_tensor[:, -keep_len:]

    return input_ids_tensor
