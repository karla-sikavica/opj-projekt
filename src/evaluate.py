"""Zajednička evaluacija za SVE modele. Rezultati idu u results/<ime>.json.

Imenovanje: model_reprezentacija_dataset, npr. "svm_tfidf_dair", "roberta_goemo".
Za cross-dataset dodati sufiks, npr. "svm_tfidf_dair__on_goemo".
"""
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.data import LABELS

RESULTS = Path(__file__).resolve().parent.parent / "results"


def evaluate(name, y_true, y_pred, extra=None):
    """y_true, y_pred: liste oznaka kao stringovi ('joy', ...) ILI kao id-jevi (0-4).
    extra: dict s dodatnim podacima, npr. {"train_time_s": 12.3, "infer_ms_per_sample": 0.8}
    """
    y_true = [LABELS[y] if not isinstance(y, str) else y for y in y_true]
    y_pred = [LABELS[y] if not isinstance(y, str) else y for y in y_pred]

    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    _, _, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    _, _, weighted_f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)

    res = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": {
            label: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(support[i])}
            for i, label in enumerate(LABELS)
        },
        "labels": LABELS,
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        **(extra or {}),
    }
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{name}.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)
    print(f"{name}: acc={res['accuracy']:.4f}  macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}")
    return res
