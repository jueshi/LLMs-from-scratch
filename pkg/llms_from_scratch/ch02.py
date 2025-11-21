# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken


class GPTDatasetV1(Dataset):
    """
    A PyTorch Dataset for creating input-target pairs from a text corpus.

    This dataset tokenizes a given text and creates overlapping sequences of a specified
    maximum length. Each input sequence is paired with a target sequence that is
    shifted by one token.

    Attributes:
        tokenizer: The tokenizer instance used for encoding the text.
        input_ids (list of torch.Tensor): A list of tokenized input sequences.
        target_ids (list of torch.Tensor): A list of tokenized target sequences.
    """
    def __init__(self, txt, tokenizer, max_length, stride):
        """
        Initializes the GPTDatasetV1.

        Args:
            txt (str): The input text to be processed.
            tokenizer: The tokenizer to use for encoding the text.
            max_length (int): The maximum length of the input and target sequences.
            stride (int): The step size to move the sliding window across the text.
        """
        self.tokenizer = tokenizer
        self.input_ids = []
        self.target_ids = []

        # Tokenize the entire text
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        # Use a sliding window to chunk the book into overlapping sequences of max_length
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        """
        Returns the total number of samples in the dataset.

        Returns:
            int: The number of input-target pairs.
        """
        return len(self.input_ids)

    def __getitem__(self, idx):
        """
        Retrieves a sample from the dataset at the specified index.

        Args:
            idx (int): The index of the sample to retrieve.

        Returns:
            (torch.Tensor, torch.Tensor): A tuple containing the input and target tensors.
        """
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True, num_workers=0):
    """
    Creates a PyTorch DataLoader for the GPTDatasetV1.

    This function initializes a GPT-2 tokenizer, creates a GPTDatasetV1 instance,
    and wraps it in a DataLoader.

    Args:
        txt (str): The input text for the dataset.
        batch_size (int, optional): The number of samples per batch. Defaults to 4.
        max_length (int, optional): The maximum length of an input sequence.
            Defaults to 256.
        stride (int, optional): The step size for the sliding window in the dataset.
            Defaults to 128.
        shuffle (bool, optional): Whether to shuffle the dataset. Defaults to True.
        drop_last (bool, optional): Whether to drop the last incomplete batch.
            Defaults to True.
        num_workers (int, optional): The number of subprocesses to use for data
            loading. Defaults to 0.

    Returns:
        DataLoader: A PyTorch DataLoader instance.
    """

    # Initialize the tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")

    # Create dataset
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    # Create dataloader
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)

    return dataloader
