"""Torch Dataset utilities."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .vocab import Vocab


class TextMultiLabelDataset(Dataset):
    def __init__(self, texts: Sequence[str], labels: np.ndarray, vocab: Vocab, max_len: int = 160):
        self.texts = list(texts)
        self.labels = labels.astype("float32")
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        input_ids = torch.tensor(self.vocab.encode(self.texts[idx], self.max_len), dtype=torch.long)
        labels = torch.tensor(self.labels[idx], dtype=torch.float32)
        return {"input_ids": input_ids, "labels": labels}
