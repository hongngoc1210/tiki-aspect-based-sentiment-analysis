from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from .data import infer_pair_labels, load_splits, samples_to_multilabel_arrays, save_label_schema
from .metrics import multilabel_absa_metrics, save_json, scores_to_predictions, sigmoid, tune_thresholds


class MultiLabelTextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length: int = 256):
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length)
        self.labels = labels.astype("float32")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(value[idx]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Transformer for multi-label Tiki ABSA.")
    parser.add_argument("--data-dir", default="src/clean_data")
    parser.add_argument("--output-dir", default="experiments/results/transformer_multilabel")
    parser.add_argument("--model-name", default="distilbert-base-multilingual-cased")
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir) / args.model_name.replace("/", "__")
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(args.data_dir)
    pair_labels = infer_pair_labels(splits)
    save_label_schema(pair_labels, output_dir / "label_schema.json")

    train_texts, y_train, _ = samples_to_multilabel_arrays(splits["train"], pair_labels)
    dev_texts, y_dev, _ = samples_to_multilabel_arrays(splits["dev"], pair_labels)
    test_texts, y_test, _ = samples_to_multilabel_arrays(splits["test"], pair_labels)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(pair_labels),
        problem_type="multi_label_classification",
        id2label={i: label for i, label in enumerate(pair_labels)},
        label2id={label: i for i, label in enumerate(pair_labels)},
    )

    train_ds = MultiLabelTextDataset(train_texts, y_train, tokenizer, args.max_length)
    dev_ds = MultiLabelTextDataset(dev_texts, y_dev, tokenizer, args.max_length)
    test_ds = MultiLabelTextDataset(test_texts, y_test, tokenizer, args.max_length)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    threshold_holder = {"thresholds": np.full(len(pair_labels), 0.5)}

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        scores = sigmoid(np.asarray(logits))
        # During evaluation inside Trainer, tune thresholds on the evaluated split.
        # Final test evaluation below uses dev-tuned thresholds.
        thresholds = tune_thresholds(labels, scores)
        preds = scores_to_predictions(scores, thresholds)
        m = multilabel_absa_metrics(labels, preds, pair_labels)
        return {k: float(v) for k, v in m.items() if isinstance(v, (int, float, np.floating))}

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
        metric_for_best_model="pair_macro_f1",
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

    dev_pred = trainer.predict(dev_ds)
    dev_scores = sigmoid(dev_pred.predictions)
    thresholds = tune_thresholds(y_dev, dev_scores)
    np.save(output_dir / "thresholds.npy", thresholds)

    test_pred = trainer.predict(test_ds)
    test_scores = sigmoid(test_pred.predictions)
    test_predictions = scores_to_predictions(test_scores, thresholds)
    test_metrics = multilabel_absa_metrics(y_test, test_predictions, pair_labels)

    np.save(output_dir / "test_scores.npy", test_scores)
    np.save(output_dir / "test_predictions.npy", test_predictions)
    save_json({"thresholds": thresholds.tolist()}, output_dir / "thresholds.json")
    save_json(test_metrics, output_dir / "test_metrics.json")
    print(f"Saved Transformer multi-label results to: {output_dir}")
    print(f"test pair_macro_f1={test_metrics['pair_macro_f1']:.4f} | test pair_micro_f1={test_metrics['pair_micro_f1']:.4f}")


if __name__ == "__main__":
    main()
