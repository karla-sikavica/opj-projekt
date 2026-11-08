
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"


def load_results():
    """Ucitava sve JSON datoteke s rezultatima evaluacije."""

    rows = []

    for path in sorted(RESULTS_DIR.glob("*.json")):

        with open(path, "r", encoding="utf-8") as f:
            result = json.load(f)

        if not all(
            key in result
            for key in ["model", "accuracy", "macro_f1", "weighted_f1"]
        ):
            continue

        rows.append({
            "model": result["model"],
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "weighted_f1": result["weighted_f1"],
            "val_macro_f1": result.get("validation_macro_f1"),
            "train_time_s": result.get("train_time_s"),
            "inference_ms_per_sample": result.get(
                "infer_ms_per_sample"
            ),
        })

    return pd.DataFrame(rows)


def make_tables():

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_results()

    if df.empty:
        print("Nema rezultata za obradu.")
        return

    df = df.sort_values("macro_f1", ascending=False)

    df.to_csv(
        TABLES_DIR / "all_results.csv",
        index=False
    )

    own = df[
        ~df["model"].str.contains("__on_", regex=False)
    ].copy()

    own = own.sort_values(
        "macro_f1", ascending=False
    )

    own.to_csv(
        TABLES_DIR / "own_dataset_results.csv",
        index=False
    )

    cross = df[
        df["model"].str.contains("__on_", regex=False)
    ].copy()

    cross = cross.sort_values(
        "macro_f1", ascending=False
    )

    cross.to_csv(
        TABLES_DIR / "cross_dataset_results.csv",
        index=False
    )

    print(f"Ukupno evaluacija: {len(df)}")
    print(f"Own-dataset: {len(own)}")
    print(f"Cross-dataset: {len(cross)}")

    print("\n--- NAJBOLJIH 10 OWN-DATASET REZULTATA ---")
    print(
        own[["model", "accuracy", "macro_f1"]]
        .head(10)
        .to_string(index=False)
    )

    print(f"\nTablice spremljene u: {TABLES_DIR}")


def make_per_class_table():
    """Izvlaci F1 rezultat za svaku emociju."""

    rows = []

    for path in sorted(RESULTS_DIR.glob("*.json")):

        with open(path, "r", encoding="utf-8") as f:
            result = json.load(f)

        if "per_class" not in result or "model" not in result:
            continue

        row = {"model": result["model"]}

        for emotion in ["anger", "fear", "joy", "sadness", "surprise"]:
            row[emotion] = result["per_class"].get(
                emotion, {}
            ).get("f1")

        rows.append(row)

    df = pd.DataFrame(rows)

    if df.empty:
        print("Nema rezultata po emocijama.")
        return

    df = df.sort_values("model")

    df.to_csv(
        TABLES_DIR / "per_class_f1.csv",
        index=False
    )

    print(f"Tablica F1 po emocijama: {len(df)} redaka")


def make_confusion_matrices():
    """Generira confusion matrice za own-dataset evaluacije."""

    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay

    output_dir = RESULTS_DIR / "figures" / "confusion"
    output_dir.mkdir(parents=True, exist_ok=True)

    count = 0

    for path in sorted(RESULTS_DIR.glob("*.json")):

        if "__on_" in path.stem:
            continue

        with open(path, "r", encoding="utf-8") as f:
            result = json.load(f)

        if "confusion" not in result or "labels" not in result:
            continue

        cm = np.array(result["confusion"])
        labels = result["labels"]

        fig, ax = plt.subplots(figsize=(7, 6))

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=labels
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            values_format="d",
            colorbar=False
        )

        ax.set_title(result["model"])
        plt.xticks(rotation=45)
        plt.tight_layout()

        fig.savefig(
            output_dir / f"{path.stem}.png",
            dpi=200
        )

        plt.close(fig)
        count += 1

    print(f"Generirano confusion matrica: {count}")


def make_comparison_plots():
    """Usporeduje macro F1 klasicnih modela na oba dataseta."""

    import matplotlib.pyplot as plt

    output_dir = RESULTS_DIR / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_results()

    df = df[
        ~df["model"].str.contains("__on_", regex=False)
    ].copy()

    parts = df["model"].str.extract(
        r"^(nb|lr|svm)_(tfidf|glove|sbert)_(dair|goemo)$"
    )

    df[["algorithm", "representation", "dataset"]] = parts
    df = df.dropna(
        subset=["algorithm", "representation", "dataset"]
    )

    algorithms = ["nb", "lr", "svm"]
    representations = ["tfidf", "glove", "sbert"]

    for dataset in ["dair", "goemo"]:

        subset = df[df["dataset"] == dataset]

        pivot = subset.pivot(
            index="representation",
            columns="algorithm",
            values="macro_f1"
        )

        pivot = pivot.reindex(
            index=representations,
            columns=algorithms
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(9, 5),
            width=0.75
        )

        ax.set_title(f"Macro F1 - {dataset.upper()}")
        ax.set_xlabel("Text representation")
        ax.set_ylabel("Macro F1")
        ax.set_ylim(0, 1)
        ax.legend(
            ["Naive Bayes", "Logistic Regression", "SVM"]
        )

        plt.xticks(rotation=0)
        plt.tight_layout()

        plt.savefig(
            output_dir / f"macro_f1_{dataset}.png",
            dpi=200
        )

        plt.close()

    print("Generirano usporednih grafova: 2")


def make_cross_comparison_plots():
    """Usporeduje own i cross-dataset macro F1."""

    import matplotlib.pyplot as plt
    import numpy as np

    output_dir = RESULTS_DIR / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_results()

    algorithms = ["nb", "lr", "svm"]
    representations = ["tfidf", "glove", "sbert"]

    for dataset in ["dair", "goemo"]:

        models = []
        own_scores = []
        cross_scores = []

        for rep in representations:
            for alg in algorithms:

                name = f"{alg}_{rep}_{dataset}"

                other = "goemo" if dataset == "dair" else "dair"
                cross_name = f"{name}__on_{other}"

                own_row = df[df["model"] == name]
                cross_row = df[df["model"] == cross_name]

                if own_row.empty or cross_row.empty:
                    continue

                models.append(f"{alg.upper()}\n{rep.upper()}")

                own_scores.append(
                    own_row.iloc[0]["macro_f1"]
                )

                cross_scores.append(
                    cross_row.iloc[0]["macro_f1"]
                )

        if not models:
            continue

        x = np.arange(len(models))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 6))

        ax.bar(
            x - width / 2,
            own_scores,
            width,
            label="Own-dataset"
        )

        ax.bar(
            x + width / 2,
            cross_scores,
            width,
            label="Cross-dataset"
        )

        ax.set_title(
            f"Own vs Cross-dataset Macro F1 - {dataset.upper()}"
        )

        ax.set_ylabel("Macro F1")
        ax.set_ylim(0, 1)

        ax.set_xticks(x)
        ax.set_xticklabels(models)

        ax.legend()
        plt.tight_layout()

        fig.savefig(
            output_dir / f"own_vs_cross_{dataset}.png",
            dpi=200
        )

        plt.close(fig)

    print("Generirano own-vs-cross grafova: 2")


def make_efficiency_table():
    """Usporeduje vrijeme treniranja, predvidanja i velicinu modela."""

    df = load_results()

    df = df[
        df["model"].str.fullmatch(
            r"(nb|lr|svm)_(tfidf|glove|sbert)_(dair|goemo)"
        )
    ].copy()

    if df.empty:
        print("Nema klasicnih modela za usporedbu.")
        return

    models_dir = ROOT / "models"

    sizes = []

    for name in df["model"]:

        model_path = models_dir / f"{name}.joblib"

        if model_path.exists():
            size_mb = model_path.stat().st_size / (1024 ** 2)
        else:
            size_mb = None

        sizes.append(size_mb)

    df["model_size_mb"] = sizes

    columns = [
        "model",
        "train_time_s",
        "inference_ms_per_sample",
        "model_size_mb"
    ]

    df = df[columns].sort_values("model")

    output_path = TABLES_DIR / "efficiency_results.csv"

    df.to_csv(output_path, index=False)

    print(f"Tablica ucinkovitosti: {len(df)} modela")
    print(df.to_string(index=False))


if __name__ == "__main__":
    make_tables()
    make_per_class_table()
    make_confusion_matrices()
    make_comparison_plots()
    make_cross_comparison_plots()
    make_efficiency_table()
