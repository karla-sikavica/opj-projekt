
from pathlib import Path

import joblib
import numpy as np

from src.data import load, LABELS
from src.features import load_features


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


# Analiza pogrešaka
def analyze_errors(dataset, representation, model_name, n=20):

    # 1. Ucitavanje spremljenog modela
    name = f"{model_name}_{representation}_{dataset}"
    model = joblib.load(MODELS_DIR / f"{name}.joblib")

    # 2. Ucitavanje test podataka
    F = load_features(dataset, representation)
    df = load(dataset, "test")

    # 3. Predvidanje emocija
    y_pred = model.predict(F["X_test"])
    y_true = F["y_test"]

    # 4. Pronalazenje pogresnih predvidanja
    wrong_indices = np.where(y_pred != y_true)[0]

    errors = df.iloc[wrong_indices].copy()

    errors["predicted_label"] = [
        LABELS[int(y_pred[i])] for i in wrong_indices
    ]

    errors["model"] = name

    output_dir = Path(__file__).resolve().parent.parent / "results"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / f"errors_{name}.csv"

    errors.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Pogreske spremljene u: {output_path}")

    print(f"\nMODEL: {name}")
    print(f"Ukupno test primjera: {len(y_true)}")
    print(f"Broj pogresnih predvidanja: {len(wrong_indices)}")

    print(f"\n--- PRVIH {n} POGRESNIH PRIMJERA ---")

    for i in wrong_indices[:n]:
        print(f"\nTekst: {df.iloc[i]['text']}")
        print(f"Stvarna emocija: {LABELS[int(y_true[i])]}")
        print(f"Predvidena emocija: {LABELS[int(y_pred[i])]}")


if __name__ == "__main__":
    analyze_errors("dair", "tfidf", "svm", n=20)
