"""Pretvaranje oba dataseta u brojeve na 3 načina -> 6 skupova brojeva u features/.

Pokretanje (iz korijena projekta):
    python -m src.features              # sve tri reprezentacije
    python -m src.features --rep tfidf  # samo jedna: tfidf | glove | sbert

Korištenje u ostalom kodu (osoba B):
    from src.features import load_features
    F = load_features("dair", "tfidf")
    F["X_train"], F["y_train"], F["X_val"], F["y_val"], F["X_test"], F["y_test"]
    F["X_cross_test"], F["y_cross_test"]   # test DRUGOG dataseta, za cross-dataset evaluaciju

Reprezentacije:
    tfidf  - TF-IDF (unigrami + bigrami), naučen SAMO na trainu svakog dataseta
    glove  - prosjek GloVe Twitter vektora (200 dim) po riječima
    sbert  - sentence-transformers embedding cijele rečenice (originalni tekst)
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np

from src.data import DATASETS, SPLITS, load
from src.preprocess import clean_text

FEATURES = Path(__file__).resolve().parent.parent / "features"
GLOVE_NAME = "glove-twitter-200"           # gensim-data; ~760 MB, preuzima se jednom
SBERT_NAME = "all-MiniLM-L6-v2"            # brz, radi i bez GPU-a
OTHER = {"dair": "goemo", "goemo": "dair"}


def _texts_and_labels():
    """{dataset: {split: (raw_texts, clean_texts, y)}}"""
    out = {}
    for ds in DATASETS:
        out[ds] = {}
        for split in SPLITS:
            df = load(ds, split)
            raw = df["text"].tolist()
            out[ds][split] = (raw, [clean_text(t) for t in raw], df["label_id"].to_numpy())
    return out


def _save(ds, rep, X, data, info):
    FEATURES.mkdir(exist_ok=True)
    other = OTHER[ds]
    bundle = {
        "X_train": X[(ds, "train")], "y_train": data[ds]["train"][2],
        "X_val": X[(ds, "validation")], "y_val": data[ds]["validation"][2],
        "X_test": X[(ds, "test")], "y_test": data[ds]["test"][2],
        "X_cross_test": X[(other, "test")], "y_cross_test": data[other]["test"][2],
        "info": info,
    }
    joblib.dump(bundle, FEATURES / f"{ds}_{rep}.joblib", compress=3)
    print(f"  spremljeno features/{ds}_{rep}.joblib  train shape={bundle['X_train'].shape}")


def build_tfidf(data):
    from sklearn.feature_extraction.text import TfidfVectorizer

    for ds in DATASETS:
        t0 = time.time()
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X = {(ds, "train"): vec.fit_transform(data[ds]["train"][1])}   # fit SAMO na trainu
        X[(ds, "validation")] = vec.transform(data[ds]["validation"][1])
        X[(ds, "test")] = vec.transform(data[ds]["test"][1])
        other = OTHER[ds]
        X[(other, "test")] = vec.transform(data[other]["test"][1])     # isti vektorizer za cross-dataset
        info = {"vocab_size": len(vec.vocabulary_), "seconds": round(time.time() - t0, 1)}
        joblib.dump(vec, FEATURES / f"{ds}_tfidf_vectorizer.joblib")
        _save(ds, "tfidf", X, data, info)


GLOVE_TXT = Path(__file__).resolve().parent.parent / "data" / "raw" / "glove.twitter.27B.200d.txt"


class _TxtVectors(dict):
    """Minimalna zamjena za gensim KeyedVectors (dict riječ -> vektor)."""
    vector_size = 200


def _load_glove():
    try:
        import gensim.downloader as api
        print(f"  učitavam {GLOVE_NAME} preko gensima (prvi put se preuzima, ~760 MB)...")
        return api.load(GLOVE_NAME)
    except ImportError:
        if not GLOVE_TXT.exists():
            raise SystemExit(
                "gensim nije instaliran, a ni GloVe .txt ne postoji.\n"
                "Preuzmi https://nlp.stanford.edu/data/glove.twitter.27B.zip, raspakiraj i stavi\n"
                f"glove.twitter.27B.200d.txt u {GLOVE_TXT.parent}"
            )
        print(f"  gensim nije instaliran -> učitavam {GLOVE_TXT.name} (traje 1-2 min)...")
        kv = _TxtVectors()
        with open(GLOVE_TXT, encoding="utf-8") as fh:
            for line in fh:
                word, *vals = line.rstrip().split(" ")
                if len(vals) == 200:
                    kv[word] = np.asarray(vals, dtype=np.float32)
        return kv


def build_glove(data):
    kv = _load_glove()
    dim = kv.vector_size

    def embed(texts):
        M = np.zeros((len(texts), dim), dtype=np.float32)
        n_tok = n_oov = n_empty = 0
        for i, t in enumerate(texts):
            words = t.split()
            vecs = [kv[w] for w in words if w in kv]
            n_tok += len(words)
            n_oov += len(words) - len(vecs)
            if vecs:
                M[i] = np.mean(vecs, axis=0)
            else:
                n_empty += 1          # nijedna riječ nije u GloVe -> nul-vektor
        return M, n_tok, n_oov, n_empty

    X, stats = {}, {}
    for ds in DATASETS:
        for split in SPLITS:
            M, n_tok, n_oov, n_empty = embed(data[ds][split][1])
            X[(ds, split)] = M
            stats[f"{ds}_{split}"] = {"oov_rate": round(n_oov / max(n_tok, 1), 4), "empty_texts": n_empty}
    print("  GloVe pokrivenost:", json.dumps(stats, indent=2))
    for ds in DATASETS:
        _save(ds, "glove", X, data, {"model": GLOVE_NAME, "dim": dim, "coverage": stats})


def build_sbert(data):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(SBERT_NAME)
    X, times = {}, {}
    for ds in DATASETS:
        for split in SPLITS:
            t0 = time.time()
            X[(ds, split)] = model.encode(data[ds][split][0], batch_size=64,
                                          show_progress_bar=True, convert_to_numpy=True)
            times[f"{ds}_{split}"] = round(time.time() - t0, 1)
    print("  vrijeme kodiranja (s):", times)
    for ds in DATASETS:
        _save(ds, "sbert", X, data, {"model": SBERT_NAME,
                                     "dim": model.get_sentence_embedding_dimension(),
                                     "encode_seconds": times})


def load_features(ds, rep):
    """ds: 'dair' | 'goemo';  rep: 'tfidf' | 'glove' | 'sbert'"""
    return joblib.load(FEATURES / f"{ds}_{rep}.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", choices=["tfidf", "glove", "sbert", "all"], default="all")
    args = ap.parse_args()
    FEATURES.mkdir(exist_ok=True)
    data = _texts_and_labels()
    builders = {"tfidf": build_tfidf, "glove": build_glove, "sbert": build_sbert}
    for rep in (builders if args.rep == "all" else [args.rep]):
        print(f"== {rep} ==")
        builders[rep](data)
