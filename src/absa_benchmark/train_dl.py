"""Train PyTorch DL baselines for review-level multi-label Tiki ABSA.

Examples:
    python -m src.absa_benchmark.train_dl --model textcnn --epochs 10
    python -m src.absa_benchmark.train_dl --model bilstm_attention --epochs 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import infer_pair_labels, load_splits, samples_to_multilabel_arrays, save_label_schema
from .dl.dataset import TextMultiLabelDataset
from .dl.models import build_model
from .dl.vocab import Vocab
from .metrics import (
    metrics_to_flat_row,
    multilabel_absa_metrics,
    save_json,
    save_metrics_table,
    scores_to_predictions,
    sigmoid,
    tune_thresholds,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DL baselines for Tiki ABSA.")
    parser.add_argument("--data-dir", default="src/clean_data")
    parser.add_argument("--output-dir", default="experiments/results/dl")
    parser.add_argument("--model", choices=["textcnn", "bilstm", "bilstm_attention"], default="bilstm_attention")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=160)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--embed-dim", type=int, default=200)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab-size", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_pos_weight(y_train: np.ndarray) -> torch.Tensor:
    pos = y_train.sum(axis=0)
    neg = y_train.shape[0] - pos
    pos_weight = neg / np.maximum(pos, 1)
    pos_weight = np.clip(pos_weight, 1.0, 20.0)
    return torch.tensor(pos_weight, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer=None, device="cpu") -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_items = 0

    for batch in tqdm(loader, leave=False):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        with torch.set_grad_enabled(is_train):
            logits = model(input_ids)
            loss = criterion(logits, labels)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        total_loss += float(loss.item()) * input_ids.size(0)
        total_items += input_ids.size(0)
    return total_loss / max(total_items, 1)


@torch.no_grad()
def predict_scores(model, loader, device="cpu") -> np.ndarray:
    model.eval()
    scores = []
    for batch in tqdm(loader, leave=False):
        input_ids = batch["input_ids"].to(device)
        logits = model(input_ids)
        scores.append(sigmoid(logits.detach().cpu().numpy()))
    return np.vstack(scores)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir) / args.model
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(args.data_dir)
    pair_labels = infer_pair_labels(splits)
    save_label_schema(pair_labels, output_dir / "label_schema.json")

    train_texts, y_train, _ = samples_to_multilabel_arrays(splits["train"], pair_labels)
    dev_texts, y_dev, _ = samples_to_multilabel_arrays(splits["dev"], pair_labels)
    test_texts, y_test, _ = samples_to_multilabel_arrays(splits["test"], pair_labels)

    vocab = Vocab(min_freq=args.min_freq, max_size=args.max_vocab_size).fit(train_texts)
    train_ds = TextMultiLabelDataset(train_texts, y_train, vocab, max_len=args.max_len)
    dev_ds = TextMultiLabelDataset(dev_texts, y_dev, vocab, max_len=args.max_len)
    test_ds = TextMultiLabelDataset(test_texts, y_test, vocab, max_len=args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model_kwargs = {
        "embed_dim": args.embed_dim,
        "dropout": args.dropout,
    }
    if args.model != "textcnn":
        model_kwargs["hidden_dim"] = args.hidden_dim

    model = build_model(args.model, vocab_size=len(vocab), num_labels=len(pair_labels), **model_kwargs).to(args.device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=make_pos_weight(y_train).to(args.device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_dev_f1 = -1.0
    history = []
    best_path = output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, args.device)
        dev_loss = run_epoch(model, dev_loader, criterion, None, args.device)
        dev_scores = predict_scores(model, dev_loader, args.device)
        thresholds = tune_thresholds(y_dev, dev_scores)
        dev_pred = scores_to_predictions(dev_scores, thresholds)
        dev_metrics = multilabel_absa_metrics(y_dev, dev_pred, pair_labels)
        history.append({"epoch": epoch, "train_loss": train_loss, "dev_loss": dev_loss, **{k: v for k, v in dev_metrics.items() if isinstance(v, float)}})

        print(f"epoch={epoch} train_loss={train_loss:.4f} dev_loss={dev_loss:.4f} dev_pair_macro_f1={dev_metrics['pair_macro_f1']:.4f}")
        if dev_metrics["pair_macro_f1"] > best_dev_f1:
            best_dev_f1 = dev_metrics["pair_macro_f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab_itos": vocab.itos,
                    "pair_labels": pair_labels,
                    "args": vars(args),
                },
                best_path,
            )

    checkpoint = torch.load(best_path, map_location=args.device)
    model.load_state_dict(checkpoint["model_state_dict"])

    dev_scores = predict_scores(model, dev_loader, args.device)
    test_scores = predict_scores(model, test_loader, args.device)
    thresholds = tune_thresholds(y_dev, dev_scores)
    dev_pred = scores_to_predictions(dev_scores, thresholds)
    test_pred = scores_to_predictions(test_scores, thresholds)

    dev_metrics = multilabel_absa_metrics(y_dev, dev_pred, pair_labels)
    test_metrics = multilabel_absa_metrics(y_test, test_pred, pair_labels)

    np.save(output_dir / "thresholds.npy", thresholds)
    np.save(output_dir / "dev_scores.npy", dev_scores)
    np.save(output_dir / "test_scores.npy", test_scores)
    np.save(output_dir / "test_predictions.npy", test_pred)
    save_json({"history": history}, output_dir / "training_history.json")
    save_json(dev_metrics, output_dir / "dev_metrics.json")
    save_json(test_metrics, output_dir / "test_metrics.json")
    save_metrics_table(
        [
            metrics_to_flat_row(dev_metrics, args.model, "dev"),
            metrics_to_flat_row(test_metrics, args.model, "test"),
        ],
        output_dir / "dl_results_summary.csv",
    )

    print(f"Saved DL results to: {output_dir}")
    print(f"test pair_macro_f1={test_metrics['pair_macro_f1']:.4f} | test pair_micro_f1={test_metrics['pair_micro_f1']:.4f}")


if __name__ == "__main__":
    main()
