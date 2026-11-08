
import time
from pathlib import Path

import joblib

from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

from src.features import load_features
from src.evaluate import evaluate


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


# 1. Definiranje modela i hiperparametara
def get_models(representation):

    if representation == "tfidf":
        nb_models = [
            ({"alpha": alpha}, MultinomialNB(alpha=alpha))
            for alpha in [0.01, 0.1, 0.5, 1.0, 2.0]
        ]
    else:
        nb_models = [
            (
                {"var_smoothing": v},
                GaussianNB(var_smoothing=v)
            )
            for v in [1e-9, 1e-8, 1e-7]
        ]

    lr_models = [
        (
            {"C": c},
            LogisticRegression(
                C=c,
                class_weight="balanced",
                max_iter=1000,
                random_state=42
            )
        )
        for c in [0.1, 1.0, 10.0]
    ]

    svm_models = [
        (
            {"C": c},
            LinearSVC(
                C=c,
                class_weight="balanced",
                max_iter=5000,
                random_state=42
            )
        )
        for c in [0.1, 1.0, 10.0]
    ]

    return {
        "nb": nb_models,
        "lr": lr_models,
        "svm": svm_models
    }


# 2. Prilagodba podataka za GaussianNB
def prepare_X(X, model_name, representation):

    if model_name == "nb" and representation != "tfidf":
        if hasattr(X, "toarray"):
            return X.toarray()

    return X


# 3. Treniranje i tuning
def train_and_tune(model_name, candidates, F, representation):

    X_train = prepare_X(
        F["X_train"], model_name, representation
    )
    X_val = prepare_X(
        F["X_val"], model_name, representation
    )

    best_model = None
    best_score = -1
    best_params = None
    best_train_time = None

    for params, model in candidates:

        start = time.perf_counter()

        model.fit(X_train, F["y_train"])

        train_time = time.perf_counter() - start

        predictions = model.predict(X_val)

        macro_f1 = f1_score(
            F["y_val"],
            predictions,
            average="macro",
            zero_division=0
        )

        print(
            f"  {params} | "
            f"Macro F1={macro_f1:.4f}"
        )

        if macro_f1 > best_score:
            best_score = macro_f1
            best_model = model
            best_params = params
            best_train_time = train_time

    return best_model, best_params, best_score, best_train_time


# 4. Evaluacija na test i cross-dataset skupu
def evaluate_model(
    model, name, F, model_name, representation,
    best_params, validation_f1, train_time
):

    extra = {
        "best_params": best_params,
        "validation_macro_f1": validation_f1,
        "train_time_s": train_time
    }

    # Test skup
    X_test = prepare_X(
        F["X_test"], model_name, representation
    )

    start = time.perf_counter()
    y_pred = model.predict(X_test)
    inference_time = time.perf_counter() - start

    evaluate(
        name,
        F["y_test"],
        y_pred,
        extra={
            **extra,
            "infer_ms_per_sample":
                inference_time * 1000 / len(y_pred)
        }
    )

    # Cross-dataset test skup
    X_cross = prepare_X(
        F["X_cross_test"], model_name, representation
    )

    start = time.perf_counter()
    y_cross_pred = model.predict(X_cross)
    cross_time = time.perf_counter() - start

    other_dataset = (
        "goemo" if name.endswith("_dair") else "dair"
    )

    evaluate(
        f"{name}__on_{other_dataset}",
        F["y_cross_test"],
        y_cross_pred,
        extra={
            **extra,
            "infer_ms_per_sample":
                cross_time * 1000 / len(y_cross_pred)
        }
    )


def main():

    datasets = ["dair", "goemo"]
    representations = ["tfidf", "glove", "sbert"]

    for dataset in datasets:
        for representation in representations:

            print(f"\nDATASET: {dataset}")
            print(f"REPREZENTACIJA: {representation}")

            F = load_features(dataset, representation)
            models = get_models(representation)

            for model_name, candidates in models.items():

                name = f"{model_name}_{representation}_{dataset}"

                print(f"\nModel: {name}")

                (
                    best_model,
                    best_params,
                    best_score,
                    train_time
                ) = train_and_tune(
                    model_name,
                    candidates,
                    F,
                    representation
                )

                print(
                    f"  Najbolji parametri: {best_params}"
                )
                print(
                    f"  Validation Macro F1: {best_score:.4f}"
                )

                # Spremanje modela
                model_path = MODELS_DIR / f"{name}.joblib"
                joblib.dump(best_model, model_path)

                print(f"  Spremljen model: {model_path.name}")

                # Zavrsna evaluacija
                evaluate_model(
                    best_model,
                    name,
                    F,
                    model_name,
                    representation,
                    best_params,
                    best_score,
                    train_time
                )


if __name__ == "__main__":
    main()
