# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

class KVCache:
    """
    A Key-Value (KV) cache for batched transformer model inference.

    This class provides a mechanism to store and retrieve the key and value
    tensors for each layer and each item in a batch, which is essential for
    efficient batched text generation.

    Attributes:
        cache (list of list): A 2D list to store the KV pairs, where the first
            dimension corresponds to layers and the second to batch items.
    """
    def __init__(self, n_layers, batch_size):
        """
        Initializes the KVCache for a given number of layers and batch size.

        Args:
            n_layers (int): The number of layers in the transformer model.
            batch_size (int): The number of sequences in the batch.
        """
        self.cache = [
            [None for _ in range(batch_size)] for _ in range(n_layers)
        ]

    def get(self, layer_idx, batch_idx):
        """
        Retrieves the KV cache for a specific layer and batch index.

        Args:
            layer_idx (int): The index of the layer.
            batch_idx (int): The index of the item in the batch.

        Returns:
            The cached KV pair for the specified layer and batch index, or None
            if not cached.
        """
        return self.cache[layer_idx][batch_idx]

    def update(self, layer_idx, batch_idx, value):
        """
        Updates the KV cache for a specific layer and batch index.

        Args:
            layer_idx (int): The index of the layer.
            batch_idx (int): The index of the item in the batch.
            value: The new KV pair to be cached.
        """
        self.cache[layer_idx][batch_idx] = value

    def get_layer(self, layer_idx):
        """
        Retrieves the entire KV cache for a specific layer across all batch items.

        Args:
            layer_idx (int): The index of the layer.

        Returns:
            list: A list containing the KV cache for the specified layer for
            all items in the batch.
        """
        return self.cache[layer_idx]

    def reset(self):
        """Resets the cache by clearing the stored KV pairs for all layers and batch items."""
        for layer in self.cache:
            for i in range(len(layer)):
                layer[i] = None