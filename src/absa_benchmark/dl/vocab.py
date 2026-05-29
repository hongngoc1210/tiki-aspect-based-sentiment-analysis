"""Simple tokenizer and vocabulary for non-Transformer baselines."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, List

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def simple_tokenize(text: str) -> List[str]:
    # Keep Vietnamese words, digits, and common punctuation as rough tokens.
    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)


class Vocab:
    def __init__(self, min_freq: int = 2, max_size: int = 30000):
        self.min_freq = min_freq
        self.max_size = max_size
        self.itos = [PAD_TOKEN, UNK_TOKEN]
        self.stoi = {PAD_TOKEN: 0, UNK_TOKEN: 1}

    def fit(self, texts: Iterable[str]) -> "Vocab":
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(simple_tokenize(text))
        for token, freq in counter.most_common(self.max_size - len(self.itos)):
            if freq < self.min_freq:
                continue
            if token not in self.stoi:
                self.stoi[token] = len(self.itos)
                self.itos.append(token)
        return self

    def encode(self, text: str, max_len: int) -> List[int]:
        ids = [self.stoi.get(tok, self.stoi[UNK_TOKEN]) for tok in simple_tokenize(text)]
        ids = ids[:max_len]
        if len(ids) < max_len:
            ids += [self.stoi[PAD_TOKEN]] * (max_len - len(ids))
        return ids

    def __len__(self) -> int:
        return len(self.itos)
