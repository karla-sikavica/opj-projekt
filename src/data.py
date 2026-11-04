"""Učitavanje dair-ai/emotion i GoEmotions, mapiranje na 5 zajedničkih emocija i spremanje splitova.

Pokretanje (iz korijena projekta):  python -m src.data
Korištenje u ostalom kodu:          from src.data import load, LABELS
                                    df = load("dair", "train")   # stupci: text, label, label_id
"""
from pathlib import Path

import pandas as pd

LABELS = ["anger", "fear", "joy", "sadness", "surprise"]  # fiksni redoslijed, NE MIJENJATI
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
DATASETS = ["dair", "goemo"]
SPLITS = ["train", "validation", "test"]
OUT = Path(__file__).resolve().parent.parent / "data" / "processed"

# dair-ai/emotion: 6 emocija -> love ide u joy
DAIR_MAP = {
    "sadness": "sadness", "joy": "joy", "love": "joy",
    "anger": "anger", "fear": "fear", "surprise": "surprise",
}

# GoEmotions: Ekmanova grupacija (Demszky et al., 2020) bez disgust; neutral i embarrassment se izbacuju
GO_MAP = {
    "joy": "joy", "amusement": "joy", "love": "joy", "excitement": "joy",
    "gratitude": "joy", "optimism": "joy", "admiration": "joy", "approval": "joy",
    "caring": "joy", "desire": "joy", "pride": "joy", "relief": "joy",
    "sadness": "sadness", "grief": "sadness", "disappointment": "sadness", "remorse": "sadness",
    "anger": "anger", "annoyance": "anger", "disapproval": "anger",
    "fear": "fear", "nervousness": "fear",
    "surprise": "surprise", "realization": "surprise", "confusion": "surprise", "curiosity": "surprise",
}


def build_dair():
    from datasets import load_dataset

    ds = load_dataset("dair-ai/emotion")
    names = ds["train"].features["label"].names
    frames = {}
    for split in SPLITS:
        df = ds[split].to_pandas()
        df["label"] = df["label"].map(lambda i: DAIR_MAP[names[i]])
        frames[split] = df[["text", "label"]]
    return frames


def to_common(label_ids, names):
    """GoEmotions oznake -> jedna zajednička emocija ili None.
    Primjer se zadržava ako SVE njegove oznake padaju u istu zajedničku emociju
    (npr. joy + amusement -> joy). Ako sadrži neutral/disgust/embarrassment ili
    oznake koje vode u različite emocije, izbacuje se.
    """
    mapped = [GO_MAP.get(names[i]) for i in label_ids]
    if None in mapped or len(set(mapped)) != 1:
        return None
    return mapped[0]


def build_goemo():
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    names = ds["train"].features["labels"].feature.names
    frames, stats = {}, {}
    for split in SPLITS:
        df = ds[split].to_pandas()
        n_all = len(df)
        n_single_before = int((df["labels"].map(len) == 1).sum())
        df["label"] = df["labels"].map(lambda ids: to_common(ids, names))
        kept = df.dropna(subset=["label"])
        n_multi_kept = int((kept["labels"].map(len) > 1).sum())
        stats[split] = {
            "ukupno": n_all,
            "jedna_oznaka": n_single_before,
            "zadrzano_s_jednom_oznakom": len(kept) - n_multi_kept,
            "zadrzano_s_vise_oznaka": n_multi_kept,
            "nakon_mapiranja": len(kept),
        }
        df = kept
        frames[split] = df[["text", "label"]]
    return frames, stats


def clean_and_save(name, frames):
    """Uklanja duplikate unutar splita i tekstove iz val/test koji se pojavljuju u trainu."""
    report = {}
    train_texts = set()
    for split in SPLITS:
        df = frames[split].drop_duplicates(subset="text")
        n_dup = len(frames[split]) - len(df)
        n_leak = 0
        if split == "train":
            train_texts = set(df["text"])
        else:
            mask = df["text"].isin(train_texts)
            n_leak = int(mask.sum())
            df = df[~mask]
        df = df.reset_index(drop=True)
        df["label_id"] = df["label"].map(LABEL2ID)
        OUT.mkdir(parents=True, exist_ok=True)
        df.to_parquet(OUT / f"{name}_{split}.parquet", index=False)
        report[split] = {"spremljeno": len(df), "duplikati": n_dup, "preklapanje_s_trainom": n_leak}
    return report


def load(name, split):
    """name: 'dair' ili 'goemo'; split: 'train', 'validation' ili 'test'."""
    return pd.read_parquet(OUT / f"{name}_{split}.parquet")


if __name__ == "__main__":
    print("dair-ai/emotion:", clean_and_save("dair", build_dair()))
    go_frames, go_stats = build_goemo()
    print("GoEmotions filtriranje:", go_stats)
    print("GoEmotions:", clean_and_save("goemo", go_frames))
    for name in DATASETS:
        dist = load(name, "train")["label"].value_counts(normalize=True).reindex(LABELS).round(3)
        print(f"\n{name} train distribucija:\n{dist}")
