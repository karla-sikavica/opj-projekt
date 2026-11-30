"""Fine-tuning BERT, RoBERTa i DistilBERT za prepoznavanje emocija.

Pokretanje iz korijena repozitorija (preporučeno u Google Colabu s GPU-om):
    python -m src.train_transformer
    python -m src.train_transformer --datasets dair --models bert distilbert
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import DATASETS, LABELS, load
from src.evaluate import evaluate

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
HISTORY_DIR = ROOT / "results" / "training_history"
PREDICTIONS_DIR = ROOT / "results" / "predictions"
MODEL_NAMES = {
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
    "distilbert": "distilbert-base-uncased",
}
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 1e-5
GAMMA = 0.75
SEED = 42


class EmotionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            [str(t) for t in texts],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        self.labels = torch.tensor(np.asarray(labels, dtype=np.int64), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(df, tokenizer, shuffle=False):
    dataset = EmotionDataset(df["text"].tolist(), df["label_id"].tolist(), tokenizer)
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        pin_memory=torch.cuda.is_available(),
    )


def predict(model, loader, device):
    model.eval()
    predictions, probabilities = [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "labels"}
            logits = model(**batch).logits
            probs = torch.softmax(logits, dim=-1)
            predictions.extend(probs.argmax(dim=-1).cpu().tolist())
            probabilities.extend(probs.cpu().tolist())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return np.asarray(predictions), np.asarray(probabilities), elapsed


def train_one(model_key: str, dataset_name: str, device: torch.device, seed: int = SEED):
    set_seed(seed)
    model_name = MODEL_NAMES[model_key]
    experiment = f"{model_key}_{dataset_name}"
    other_dataset = "goemo" if dataset_name == "dair" else "dair"

    print(f"\n{'=' * 70}\n{experiment} | {model_name} | seed={seed} | device={device}")
    train_df = load(dataset_name, "train")
    val_df = load(dataset_name, "validation")
    test_df = load(dataset_name, "test")
    cross_df = load(other_dataset, "test")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_loader = make_loader(train_df, tokenizer, shuffle=True)
    val_loader = make_loader(val_df, tokenizer)
    test_loader = make_loader(test_df, tokenizer)
    cross_loader = make_loader(cross_df, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)},
    ).to(device)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(LABELS)),
        y=train_df["label_id"].to_numpy(),
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights_tensor)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=GAMMA)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history = []
    best_val_f1 = -1.0
    best_epoch = None
    best_dir = MODELS_DIR / experiment
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    total_train_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_start = time.perf_counter()
        running_loss, seen = 0.0, 0

        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            labels = batch.pop("labels")
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        scheduler.step()
        epoch_train_time = time.perf_counter() - epoch_start
        val_pred, _, val_infer_time = predict(model, val_loader, device)
        from sklearn.metrics import f1_score
        val_f1 = f1_score(val_df["label_id"], val_pred, average="macro", zero_division=0)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(seen, 1),
            "validation_macro_f1": float(val_f1),
            "train_time_s": epoch_train_time,
            "validation_infer_time_s": val_infer_time,
            "learning_rate_next_epoch": scheduler.get_last_lr()[0],
        }
        history.append(row)
        print(
            f"Epoch {epoch}/{EPOCHS} | loss={row['train_loss']:.4f} "
            f"| val_macro_f1={val_f1:.4f} | train={epoch_train_time:.1f}s "
            f"| next_lr={row['learning_rate_next_epoch']:.2e}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = float(val_f1)
            best_epoch = epoch
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    total_train_time = time.perf_counter() - total_train_start
    parameter_count = sum(p.numel() for p in model.parameters())
    peak_gpu_memory_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda" else None
    )

    # Učitavamo najbolji validation checkpoint, ne nužno zadnju epohu
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)

    test_pred, test_probs, test_infer_time = predict(model, test_loader, device)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PREDICTIONS_DIR / f"{experiment}_test.npz",
        y_true=test_df["label_id"].to_numpy(),
        y_pred=test_pred,
        probabilities=test_probs,
        labels=np.asarray(LABELS),
    )
    common_extra = {
        "seed": seed,
        "base_model": model_name,
        "best_epoch": best_epoch,
        "validation_macro_f1": best_val_f1,
        "epochs_trained": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "scheduler": "ExponentialLR",
        "scheduler_gamma": GAMMA,
        "max_length": MAX_LENGTH,
        "optimizer": "Adam",
        "class_weights": class_weights.tolist(),
        "train_time_s": total_train_time,
        "infer_ms_per_sample": test_infer_time * 1000 / len(test_df),
        "num_parameters": parameter_count,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
    }
    evaluate(experiment, test_df["label_id"].tolist(), test_pred.tolist(), extra=common_extra)

    cross_pred, cross_probs, cross_infer_time = predict(model, cross_loader, device)
    np.savez_compressed(
        PREDICTIONS_DIR / f"{experiment}__on_{other_dataset}.npz",
        y_true=cross_df["label_id"].to_numpy(),
        y_pred=cross_pred,
        probabilities=cross_probs,
        labels=np.asarray(LABELS),
    )
    evaluate(
        f"{experiment}__on_{other_dataset}",
        cross_df["label_id"].tolist(),
        cross_pred.tolist(),
        extra={
            **common_extra,
            "infer_ms_per_sample": cross_infer_time * 1000 / len(cross_df),
        },
    )

    history_path = HISTORY_DIR / f"{experiment}_seed{seed}.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({"experiment": experiment, "history": history}, f, indent=2)
    print(f"Best checkpoint: {best_dir}")
    print(f"Training history: {history_path}")
    print(f"Test probability matrix shape: {test_probs.shape}; cross: {cross_probs.shape}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--models", nargs="+", choices=list(MODEL_NAMES), default=list(MODEL_NAMES))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cpu":
        print("UPOZORENJE: GPU nije dostupan; fine-tuning će biti znatno sporiji.")
    for dataset_name in args.datasets:
        for model_key in args.models:
            train_one(model_key, dataset_name, device, seed=args.seed)


if __name__ == "__main__":
    main()
