"""Neural baselines: TextCNN, BiLSTM, and BiLSTM with attention."""

from __future__ import annotations

import torch
from torch import nn


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        embed_dim: int = 200,
        num_filters: int = 128,
        kernel_sizes=(3, 4, 5),
        dropout: float = 0.3,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, kernel_size=k) for k in kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters * len(kernel_sizes), num_labels)

    def forward(self, input_ids):
        emb = self.embedding(input_ids).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            x = torch.relu(conv(emb))
            x = torch.max(x, dim=2).values
            pooled.append(x)
        x = torch.cat(pooled, dim=1)
        x = self.dropout(x)
        return self.classifier(x)


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        embed_dim: int = 200,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_labels)

    def forward(self, input_ids):
        emb = self.embedding(input_ids)
        outputs, _ = self.lstm(emb)
        mask = (input_ids != 0).unsqueeze(-1)
        outputs = outputs.masked_fill(~mask, -1e9)
        pooled = outputs.max(dim=1).values
        pooled = self.dropout(pooled)
        return self.classifier(pooled)


class BiLSTMAttentionClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        embed_dim: int = 200,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_labels)

    def forward(self, input_ids):
        emb = self.embedding(input_ids)
        outputs, _ = self.lstm(emb)
        attn_scores = self.attention(outputs).squeeze(-1)
        attn_scores = attn_scores.masked_fill(input_ids == 0, -1e9)
        attn_weights = torch.softmax(attn_scores, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), outputs).squeeze(1)
        context = self.dropout(context)
        return self.classifier(context)


def build_model(name: str, vocab_size: int, num_labels: int, **kwargs) -> nn.Module:
    name = name.lower()
    if name == "textcnn":
        return TextCNN(vocab_size=vocab_size, num_labels=num_labels, **kwargs)
    if name == "bilstm":
        return BiLSTMClassifier(vocab_size=vocab_size, num_labels=num_labels, **kwargs)
    if name in {"bilstm_attention", "bilstm-attention", "bilstmattn"}:
        return BiLSTMAttentionClassifier(vocab_size=vocab_size, num_labels=num_labels, **kwargs)
    raise ValueError(f"Unknown DL model: {name}")
