# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

class KVCache:
    """
    A simple Key-Value (KV) cache for transformer models.

    This class provides a basic mechanism to store and retrieve the key and value
    tensors for each layer of a transformer model, which is essential for
    efficient text generation.

    Attributes:
        cache (list): A list to store the KV pairs for each layer.
    """
    def __init__(self, n_layers):
        """
        Initializes the KVCache.

        Args:
            n_layers (int): The number of layers in the transformer model.
        """
        self.cache = [None] * n_layers

    def get(self, layer_idx):
        """
        Retrieves the KV cache for a specific layer.

        Args:
            layer_idx (int): The index of the layer.

        Returns:
            The cached KV pair for the specified layer, or None if not cached.
        """
        return self.cache[layer_idx]

    def update(self, layer_idx, value):
        """
        Updates the KV cache for a specific layer.

        Args:
            layer_idx (int): The index of the layer.
            value: The new KV pair to be cached.
        """
        self.cache[layer_idx] = value

    def get_all(self):
        """
        Retrieves the entire cache for all layers.

        Returns:
            list: The list containing the KV cache for all layers.
        """
        return self.cache

    def reset(self):
        """Resets the cache by clearing the stored KV pairs for all layers."""
        for i in range(len(self.cache)):
            self.cache[i] = None
