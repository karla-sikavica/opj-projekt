# OPJ projekt: Emotion Recognition in English Text

Projekt iz kolegija Obrada prirodnog jezika: usporedba klasičnih modela strojnog učenja (Naive Bayes, Logistic Regression, SVM) i transformer modela (BERT, RoBERTa, DistilBERT) za prepoznavanje emocija u engleskom tekstu, po uzoru na metodologiju rada Kos et al. (2026).

## Što je napravljeno

- Preuzeta su dva dataseta s HuggingFacea: [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) (tweetovi) i [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (Reddit komentari, verzija `simplified`).
- Oznake su mapirane na **5 zajedničkih emocija**: `anger`, `fear`, `joy`, `sadness`, `surprise`.
  - dair-ai: `love` je spojen u `joy`.
  - GoEmotions: 27 emocija grupirano po Ekmanu; `neutral`, `disgust` i `embarrassment` su izbačeni. Primjeri s više oznaka zadržani su samo ako sve oznake vode u istu emociju (npr. joy + amusement → joy).
- Korištena je službena podjela na train / validation / test. Izbačeni su duplikati i primjeri iz val/testa koji se ponavljaju u trainu.
- Napravljena je EDA (grafovi i tablica u `results/`).
- Napisana je zajednička funkcija `evaluate()` za sve modele.
- Oba dataseta pretvorena su u brojeve na 3 načina, što daje **6 skupova brojeva** u `features/`.

### Podaci

| | Train | Validation | Test |
|---|---|---|---|
| dair-ai | 15.969 | 1.993 | 1.989 |
| GoEmotions | 25.890 | 3.236 | 3.233 |

| Emocija (train) | dair-ai | GoEmotions |
|---|---|---|
| anger | 13,5 % | 16,6 % |
| fear | 12,1 % | 2,1 % |
| joy | 41,6 % | 58,4 % |
| sadness | 29,2 % | 8,1 % |
| surprise | 3,6 % | 14,9 % |

Oba dataseta su neuravnotežena, pa uz accuracy i weighted F1 obavezno prijavljujemo **macro F1**, a u modelima koristimo `class_weight="balanced"` (klasični) odnosno težinski loss (BERT-ovi).

### Reprezentacije

| Reprezentacija | Tekst | Dimenzije | Napomena |
|---|---|---|---|
| TF-IDF (unigrami + bigrami, `min_df=2`) | očišćen | 32.843 (dair) / 37.570 (goemo) | učen samo na trainu |
| GloVe Twitter (`glove.twitter.27B.200d`), prosjek po riječima | očišćen | 200 | OOV: 0,3 % (dair), 1,4 % (goemo) |
| sentence-transformers (`all-MiniLM-L6-v2`) | originalni | 384 | |

Čišćenje (`src/preprocess.py`): mala slova, `[NAME]` → `name`, bez apostrofa, interpunkcije i emojija, kako bi GoEmotions izgledao kao dair-ai. BERT modeli dobivaju **originalni** tekst.

## Postavljanje (prije treniranja)

1. Kloniraj repo i instaliraj pakete:

```bat
git clone https://github.com/karla-sikavica/opj-projekt.git
cd opj-projekt
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. S Google Drivea preuzmi mapu **`features`** i stavi je u korijen projekta, pored `src` i `data`:
   https://drive.google.com/drive/folders/15EkKgj2ILBgctrc0xZrB4DrZJ8kxNzt2?usp=sharing

   Mapa nije na GitHubu jer je prevelika (~140 MB).

3. Provjeri da sve radi:

```bat
python -c "from src.features import load_features; F = load_features('dair', 'tfidf'); print(F['X_train'].shape)"
```

Treba ispisati `(15969, 32843)`.

Podatke **ne treba** ponovno preuzimati ni pretvarati: `data/processed/` je u repou, a `features/` na Driveu.

## Korištenje

```python
from src.data import load, LABELS            # originalni tekst (za BERT-ove)
from src.features import load_features       # brojevi (za klasične modele)
from src.evaluate import evaluate            # spremanje rezultata

# Tekst
df = load("dair", "train")                   # stupci: text, label, label_id

# Brojevi: "dair" / "goemo"  ×  "tfidf" / "glove" / "sbert"
F = load_features("dair", "glove")
F["X_train"], F["y_train"]
F["X_val"],   F["y_val"]
F["X_test"],  F["y_test"]
F["X_cross_test"], F["y_cross_test"]         # test DRUGOG dataseta, za cross-dataset

# Rezultati
evaluate("lr_glove_dair", F["y_test"], y_pred, extra={"train_time_s": 1.2})
evaluate("lr_glove_dair__on_goemo", F["y_cross_test"], y_pred_cross)
```

`y` vrijednosti su id-jevi emocija: `0 = anger, 1 = fear, 2 = joy, 3 = sadness, 4 = surprise` (redoslijed iz `LABELS`).

## Pravila

- Emocije i njihov redoslijed su u `LABELS` i **ne mijenjaju se**.
- Svi koriste iste podatke (`data/processed/`, `features/`) i istu funkciju `evaluate()`.
- Rezultate spremamo samo preko `evaluate()`, s imenom `model_reprezentacija_dataset`, npr. `svm_tfidf_dair`, `nb_sbert_goemo`, `roberta_goemo`. Za cross-dataset dodaj `__on_<drugi_dataset>`.
- BERT modeli koriste originalni tekst iz `load()`, ne featuree.
- Seed 42 svugdje.
- `data/raw/`, `features/` i `models/` se ne commitaju.

## Struktura

```
opj-projekt/
├── data/processed/          obrađeni splitovi (6 parquet datoteka)
├── features/                6 skupova brojeva (preuzeti s Drivea)
├── notebooks/01_eda.ipynb   EDA
├── results/                 grafovi, tablice, JSON rezultati modela
├── src/
│   ├── data.py              učitavanje, mapiranje oznaka, splitovi
│   ├── preprocess.py        čišćenje teksta
│   ├── features.py          TF-IDF, GloVe, sentence-transformers
│   └── evaluate.py          zajednička evaluacija
└── requirements.txt
```

## Ponovno generiranje (nije potrebno)

Samo ako se nešto mijenja u podacima ili reprezentacijama:

```bat
python -m src.data
python -m src.features --rep tfidf
python -m src.features --rep glove    # treba data/raw/glove.twitter.27B.200d.txt
python -m src.features --rep sbert
```

GloVe se preuzima s HuggingFacea (Stanfordov server često ne radi):

```bat
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('stanfordnlp/glove', 'glove.twitter.27B.zip', local_dir='data/raw')"
tar -xf data\raw\glove.twitter.27B.zip -C data\raw glove.twitter.27B.200d.txt
```

`gensim` nije potreban (nema instalaciju za Python 3.14), GloVe se učitava izravno iz `.txt` datoteke.

## Transformacijski modeli

Za prepoznavanje emocija korištena su tri predtrenirana transformacijska modela:

- **BERT** (`bert-base-uncased`) – koristi kontekst riječi s obje strane teksta kako bi bolje razumio njihovo značenje.
- **RoBERTa** (`roberta-base`) – unaprijeđena verzija BERT-a, trenirana drukčijim postupkom i na većoj količini podataka.
- **DistilBERT** (`distilbert-base-uncased`) – manja i brža verzija BERT-a, koja nastoji zadržati sličnu kvalitetu predviđanja uz manji broj parametara.

Modeli su prilagođeni zadatku prepoznavanja pet emocija postupkom *fine-tuninga*. 

## Fine-tuning transformer modela 

BERT modeli koriste originalni tekst iz `data/processed/` i vlastiti tokenizer; ne koriste
`features/` niti `src/preprocess.py`. Skripta `src/train_transformer.py` trenira BERT,
RoBERTa i DistilBERT na oba dataseta, bira checkpoint prema validation macro F1 te
zatim radi evaluaciju na vlastitom test skupu i cross-dataset testu.

Pokretanje svih šest eksperimenata:

```bash
python -m src.train_transformer
```

Odabrani eksperimenti (primjer):

```bash
python -m src.train_transformer --datasets dair --models bert distilbert
```

Eksperimenti su pokretani kroz Google Colab zbog GPU-a: https://colab.research.google.com/drive/1MzgCM5IabTMOJW0J8yi3-NsfAcvGHKkp?usp=sharing

Skripta koristi seed 42, `max_length=128`, batch size 16, 5 epoha, Adam (`lr=1e-5`) i
`ExponentialLR(gamma=0.75)`. Zbog neuravnoteženosti klasa koristi se class-weighted
CrossEntropyLoss, u skladu s pravilom navedenim u ovom README-u. Nakon svake epohe
računa se validation macro F1, a sprema se najbolji checkpoint. Test skup se ne koristi
za odabir epohe.

Izlazi:

- `models/<model>_<dataset>/` – najbolji model i pripadajući tokenizer (`save_pretrained`)
- `results/<model>_<dataset>.json` – test metrike preko zajedničkog `evaluate()`
- `results/<model>_<dataset>__on_<drugi_dataset>.json` – cross-dataset metrike
- `results/training_history/<model>_<dataset>_seed42.json` – loss, validation macro F1,
  vrijeme epohe i learning rate za svaku epohu
- `results/predictions/` – stvarne oznake, predikcije i vjerojatnosti po klasama za test i
  cross-dataset test; korisno za analizu mean probabilities po emociji

U JSON rezultatima su dodatno spremljeni konfiguracija, najbolja epoha, ukupno vrijeme
treniranja, inferencija u ms po primjeru, broj parametara i vršna alocirana GPU memorija.
Za dodatne seedove pokrenite skriptu ponovno s `--seed`, primjerice `--seed 123`.


