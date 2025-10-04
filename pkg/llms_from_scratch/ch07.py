# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

import json
import os
import psutil
import urllib

import torch
from tqdm import tqdm
from torch.utils.data import Dataset


def download_and_load_file(file_path, url):
    """
    Downloads a file from a URL if it doesn't exist and loads it as JSON.

    Args:
        file_path (str or Path): The local path to save the file.
        url (str): The URL to download the file from.

    Returns:
        dict: The loaded JSON data.
    """

    if not os.path.exists(file_path):
        with urllib.request.urlopen(url) as response:
            text_data = response.read().decode("utf-8")
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)

    # The book originally contained this unnecessary "else" clause:
    # else:
    #     with open(file_path, "r", encoding="utf-8") as file:
    #         text_data = file.read()

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


def format_input(entry):
    """
    Formats an instruction-following entry into a standardized prompt format.

    Args:
        entry (dict): A dictionary containing 'instruction' and an optional 'input'.

    Returns:
        str: The formatted prompt string.
    """
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""

    return instruction_text + input_text


class InstructionDataset(Dataset):
    """
    A PyTorch Dataset for instruction-following data.

    This dataset takes a list of instruction entries, formats them, and tokenizes
    them for use in a language model.

    Attributes:
        data (list of dict): The raw dataset, a list of dictionary entries.
        encoded_texts (list of list of int): A list of tokenized texts.
    """
    def __init__(self, data, tokenizer):
        """
        Initializes the InstructionDataset.

        Args:
            data (list of dict): The dataset, where each item is a dictionary
                with 'instruction', 'input', and 'output' keys.
            tokenizer: The tokenizer to use for encoding the text.
        """
        self.data = data

        # Pre-tokenize texts
        self.encoded_texts = []
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(
                tokenizer.encode(full_text)
            )

    def __getitem__(self, index):
        """
        Retrieves a tokenized sample from the dataset at the specified index.

        Args:
            index (int): The index of the sample to retrieve.

        Returns:
            list of int: The tokenized sample.
        """
        return self.encoded_texts[index]

    def __len__(self):
        """
        Returns the total number of samples in the dataset.

        Returns:
            int: The number of samples.
        """
        return len(self.data)


def custom_collate_draft_1(
    batch,
    pad_token_id=50256,
    device="cpu"
):
    """
    A draft collate function for creating input tensors. (Not for general use)

    This function pads sequences in a batch to the same length and creates an
    input tensor. It is a draft version and is superseded by later versions.

    Args:
        batch (list of list of int): A batch of tokenized sequences.
        pad_token_id (int, optional): The ID of the padding token. Defaults to 50256.
        device (str, optional): The device to move the tensor to. Defaults to "cpu".

    Returns:
        torch.Tensor: A tensor of padded input sequences.
    """
    # Find the longest sequence in the batch
    # and increase the max length by +1, which will add one extra
    # padding token below
    batch_max_length = max(len(item)+1 for item in batch)

    # Pad and prepare inputs
    inputs_lst = []

    for item in batch:
        new_item = item.copy()
        # Add an <|endoftext|> token
        new_item += [pad_token_id]
        # Pad sequences to batch_max_length
        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )
        # Via padded[:-1], we remove the extra padded token
        # that has been added via the +1 setting in batch_max_length
        # (the extra padding token will be relevant in later codes)
        inputs = torch.tensor(padded[:-1])
        inputs_lst.append(inputs)

    # Convert list of inputs to tensor and transfer to target device
    inputs_tensor = torch.stack(inputs_lst).to(device)
    return inputs_tensor


def custom_collate_draft_2(
    batch,
    pad_token_id=50256,
    device="cpu"
):
    """
    A second draft collate function creating input and target tensors. (Not for general use)

    This function pads sequences and creates both input and target tensors, where
    targets are shifted by one position. It's a draft version.

    Args:
        batch (list of list of int): A batch of tokenized sequences.
        pad_token_id (int, optional): The ID of the padding token. Defaults to 50256.
        device (str, optional): The device to move the tensors to. Defaults to "cpu".

    Returns:
        (torch.Tensor, torch.Tensor): A tuple of input and target tensors.
    """
    # Find the longest sequence in the batch
    batch_max_length = max(len(item)+1 for item in batch)

    # Pad and prepare inputs
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        # Add an <|endoftext|> token
        new_item += [pad_token_id]
        # Pad sequences to max_length
        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )
        inputs = torch.tensor(padded[:-1])  # Truncate the last token for inputs
        targets = torch.tensor(padded[1:])  # Shift +1 to the right for targets
        inputs_lst.append(inputs)
        targets_lst.append(targets)

    # Convert list of inputs to tensor and transfer to target device
    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor


def custom_collate_fn(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
):
    """
    A custom collate function for preparing batches for instruction finetuning.

    This function pads sequences, creates input and target tensors, masks padding
    tokens in the targets, and optionally truncates sequences to a maximum length.

    Args:
        batch (list of list of int): A batch of tokenized sequences.
        pad_token_id (int, optional): The ID of the padding token. Defaults to 50256.
        ignore_index (int, optional): The value to use for masked tokens in the
            targets. Defaults to -100.
        allowed_max_length (int, optional): The maximum allowed sequence length.
            If specified, sequences are truncated. Defaults to None.
        device (str, optional): The device to move the tensors to. Defaults to "cpu".

    Returns:
        (torch.Tensor, torch.Tensor): A tuple of input and target tensors.
    """
    # Find the longest sequence in the batch
    batch_max_length = max(len(item)+1 for item in batch)

    # Pad and prepare inputs and targets
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        # Add an <|endoftext|> token
        new_item += [pad_token_id]
        # Pad sequences to max_length
        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )
        inputs = torch.tensor(padded[:-1])  # Truncate the last token for inputs
        targets = torch.tensor(padded[1:])  # Shift +1 to the right for targets

        # New: Replace all but the first padding tokens in targets by ignore_index
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        # New: Optionally truncate to maximum sequence length
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    # Convert list of inputs and targets to tensors and transfer to target device
    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)

    return inputs_tensor, targets_tensor


def check_if_running(process_name):
    """
    Checks if a process with a given name is currently running.

    Args:
        process_name (str): The name of the process to check for.

    Returns:
        bool: True if a process with the specified name is found, False otherwise.
    """
    running = False
    for proc in psutil.process_iter(["name"]):
        if process_name in proc.info["name"]:
            running = True
            break
    return running


def query_model(
    prompt,
    model="llama3",
    url="http://localhost:11434/api/chat"
):
    """
    Queries a local language model API (e.g., Ollama) with a given prompt.

    Args:
        prompt (str): The prompt to send to the model.
        model (str, optional): The name of the model to query. Defaults to "llama3".
        url (str, optional): The URL of the chat API endpoint.
            Defaults to "http://localhost:11434/api/chat".

    Returns:
        str: The content of the model's response.
    """
    # Create the data payload as a dictionary
    data = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "options": {     # Settings below are required for deterministic responses
            "seed": 123,
            "temperature": 0,
            "num_ctx": 2048
        }
    }

    # Convert the dictionary to a JSON formatted string and encode it to bytes
    payload = json.dumps(data).encode("utf-8")

    # Create a request object, setting the method to POST and adding necessary headers
    request = urllib.request.Request(
        url,
        data=payload,
        method="POST"
    )
    request.add_header("Content-Type", "application/json")

    # Send the request and capture the response
    response_data = ""
    with urllib.request.urlopen(request) as response:
        # Read and decode the response
        while True:
            line = response.readline().decode("utf-8")
            if not line:
                break
            response_json = json.loads(line)
            response_data += response_json["message"]["content"]

    return response_data


def generate_model_scores(json_data, json_key, model="llama3"):
    """
    Generates scores for model responses using another model as a judge.

    Args:
        json_data (list of dict): A list of data entries, each containing the
            input, correct output, and the model's response.
        json_key (str): The key in the dictionary that holds the model's response
            to be scored.
        model (str, optional): The name of the judge model to use for scoring.
            Defaults to "llama3".

    Returns:
        list of int: A list of integer scores from 0 to 100.
    """
    scores = []
    for entry in tqdm(json_data, desc="Scoring entries"):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )
        score = query_model(prompt, model)
        try:
            scores.append(int(score))
        except ValueError:
            print(f"Could not convert score: {score}")
            continue

    return scores
