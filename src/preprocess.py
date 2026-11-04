"""Zajedničko čišćenje teksta za TF-IDF i GloVe.

dair-ai/emotion je već sav malim slovima, bez interpunkcije i apostrofa ("i didnt feel...").
GoEmotions ima interpunkciju, velika slova i maske [NAME] / [RELIGION].
Da bi oba dataseta izgledala isto (važno za cross-dataset), GoEmotions svodimo na stil dair-ai.

BERT modeli i sentence-transformers dobivaju ORIGINALNI tekst, ne ovaj očišćeni.
"""
import re

_MASKS = re.compile(r"\[(name|religion)\]", flags=re.IGNORECASE)
_URL = re.compile(r"https?://\S+|www\.\S+")
_APOSTROPHE = re.compile(r"[’'`]")
_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = text.lower()
    text = _MASKS.sub(lambda m: f" {m.group(1).lower()} ", text)  # [NAME] -> name
    text = _URL.sub(" url ", text)
    text = _APOSTROPHE.sub("", text)        # didn't -> didnt (kao u dair-ai)
    text = _NON_ALNUM.sub(" ", text)        # interpunkcija i emoji -> razmak
    return _SPACES.sub(" ", text).strip()
