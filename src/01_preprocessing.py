import re
import string
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk
import os
import pickle

nltk.download("stopwords", quiet=True)

# ---------- Konfigurasi ----------
TRAIN_PATH = "data/Constraint_Train.csv"
VAL_PATH   = "data/Constraint_Val.csv"
TEST_PATH  = "data/english_test_with_labels.csv"
MAX_LEN    = 128                                # sesuai spesifikasi paper untuk Word2Vec
LABEL_MAP  = {"real": 0, "fake": 1}             # keputusan kita, tulis di laporan
PROC       = "data/processed"

STOP_WORDS = set(stopwords.words("english"))    # paper tidak menyebut daftar stop word
STEMMER    = PorterStemmer()                    # paper menyebut stemming, jenisnya tidak

# ---------- Load dan verifikasi ----------
def load(path):
    df = pd.read_csv(path, encoding="utf-8")
    df["label"] = df["label"].astype(str).str.strip().str.lower().map(LABEL_MAP)
    print(path, df.shape, "| label kosong:", df["label"].isna().sum())
    return df

splits = {"train": load(TRAIN_PATH), "val": load(VAL_PATH), "test": load(TEST_PATH)}

# ---------- Cleaning ----------
def basic_tokens(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)            # hapus angka: keputusan kita
    return text.split()

def clean(text):                                # jalur umum (Section 4.3)
    return [t for t in basic_tokens(text) if t not in STOP_WORDS]

def clean_w2v(text):                            # jalur Word2Vec (Section 4.1.2)
    stems = [STEMMER.stem(t) for t in basic_tokens(text)]   # urutan ikut paper:
    return [t for t in stems if t not in STOP_WORDS]        # stemming lalu stop word

# ---------- Vocabulary, encode, simpan ----------
def process(cleaner, suffix):
    tokens = {k: df["tweet"].apply(cleaner) for k, df in splits.items()}

    vocab = {"<PAD>": 0, "<UNK>": 1}            # dibangun dari train saja
    for toks in tokens["train"]:
        for t in toks:
            if t not in vocab:
                vocab[t] = len(vocab)

    def encode(toks):
        ids = [vocab.get(t, vocab["<UNK>"]) for t in toks][:MAX_LEN]
        return ids + [vocab["<PAD>"]] * (MAX_LEN - len(ids))

    arrays = {}
    for k, df in splits.items():
        arrays[f"X_{k}"] = np.array([encode(t) for t in tokens[k]])
        arrays[f"y_{k}"] = df["label"].values
        pd.DataFrame({"text": [" ".join(t) for t in tokens[k]],
                      "label": df["label"].values}
                     ).to_csv(f"{PROC}/{k}_clean{suffix}.csv", index=False)

    np.savez(f"{PROC}/encoded{suffix}.npz", **arrays)
    with open(f"{PROC}/vocab{suffix}.pkl", "wb") as f:
        pickle.dump(vocab, f)

    print(f"[{suffix or 'umum'}] X_train: {arrays['X_train'].shape} | vocab: {len(vocab)}")

os.makedirs(PROC, exist_ok=True)
process(clean, "")             # BoW, TF-IDF, GloVe
process(clean_w2v, "_w2v")     # Word2Vec
print("Distribusi train (0=real, 1=fake):", np.bincount(splits["train"]["label"]))