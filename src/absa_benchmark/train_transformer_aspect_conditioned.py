from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from torch.utils.data import Dataset
import torch

from .constants import ASPECT_CONDITIONED_LABELS
from .data import load_splits, samples_to_aspect_conditioned
from .metrics import save_json


class AspectConditionedDataset(Dataset):
    def __init__(self, df, tokenizer, max_length: int = 256):
        self.df = df.reset_index(drop=True)
        self.encodings = tokenizer(self.df["input_text"].tolist(), truncation=True, max_length=max_length)
        self.labels = self.df["label_id"].astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(value[idx]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune aspect-conditioned Transformer for Tiki ABSA.")
    parser.add_argument("--data-dir", default="src/clean_data")
    parser.add_argument("--output-dir", default="experiments/results/transformer_aspect_conditioned")
    parser.add_argument("--model-name", default="distilbert-base-multilingual-cased")
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument(
        "--resolve-strategy",
        default="majority",
        choices=["majority", "negative_priority", "positive_priority"],
        help="How to resolve rare cases where one aspect has multiple sentiments in one review.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir) / args.model_name.replace("/", "__")
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(args.data_dir)
    train_df = samples_to_aspect_conditioned(splits["train"], resolve_strategy=args.resolve_strategy)
    dev_df = samples_to_aspect_conditioned(splits["dev"], resolve_strategy=args.resolve_strategy)
    test_df = samples_to_aspect_conditioned(splits["test"], resolve_strategy=args.resolve_strategy)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(ASPECT_CONDITIONED_LABELS),
        id2label={i: label for i, label in enumerate(ASPECT_CONDITIONED_LABELS)},
        label2id={label: i for i, label in enumerate(ASPECT_CONDITIONED_LABELS)},
    )

    train_ds = AspectConditionedDataset(train_df, tokenizer, args.max_length)
    dev_ds = AspectConditionedDataset(dev_df, tokenizer, args.max_length)
    test_ds = AspectConditionedDataset(test_df, tokenizer, args.max_length)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
            "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
        }

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        seed=args.seed,
        fp16=args.fp16,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

    test_output = trainer.predict(test_ds)
    test_preds = np.argmax(test_output.predictions, axis=-1)
    y_test = np.asarray(test_df["label_id"].tolist())
    report = classification_report(
        y_test,
        test_preds,
        target_names=ASPECT_CONDITIONED_LABELS,
        zero_division=0,
        output_dict=True,
    )
    metrics = {
        "accuracy": accuracy_score(y_test, test_preds),
        "macro_f1": f1_score(y_test, test_preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_test, test_preds, average="weighted", zero_division=0),
        "classification_report": report,
    }

    test_df = test_df.copy()
    test_df["pred_id"] = test_preds
    test_df["pred_label"] = [ASPECT_CONDITIONED_LABELS[i] for i in test_preds]
    test_df.to_csv(output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    save_json(metrics, output_dir / "test_metrics.json")
    print(f"Saved aspect-conditioned Transformer results to: {output_dir}")
    print(f"test macro_f1={metrics['macro_f1']:.4f} | weighted_f1={metrics['weighted_f1']:.4f}")


if __name__ == "__main__":
    main()
