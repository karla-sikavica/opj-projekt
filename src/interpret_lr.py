
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from src.data import LABELS


ROOT = Path(__file__).resolve().parent.parent


# Interpretacija Logistic Regression modela 
def interpret_lr(dataset, n=15):

    # 1. Ucitavanje spremljenog modela
    model = joblib.load(
        ROOT / "models" / f"lr_tfidf_{dataset}.joblib"
    )

    # 2. Ucitavanje TF-IDF vektorizera
    vectorizer = joblib.load(
        ROOT / "features" / f"{dataset}_tfidf_vectorizer.joblib"
    )

    # 3. Dohvacanje rijeci i njihovih tezina
    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_

    results = []

    # 4. Za svaku emociju pronadi n najvaznijih znacajki
    for class_id, label in enumerate(LABELS):

        weights = coefficients[class_id]

        top_indices = np.argsort(weights)[-n:][::-1]

        print(f"\n--- {label.upper()} ---")

        for index in top_indices:

            word = feature_names[index]
            weight = weights[index]

            print(f"{word:<25} {weight:.4f}")

            results.append({
                "dataset": dataset,
                "emotion": label,
                "feature": word,
                "coefficient": float(weight)
            })

    output_path = ROOT / "results" / f"lr_top_features_{dataset}.csv"

    pd.DataFrame(results).to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nRezultati spremljeni u: {output_path}")


if __name__ == "__main__":
    interpret_lr("dair", n=15)
    interpret_lr("goemo", n=15)
