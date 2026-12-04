import os
import pickle
import numpy as np
import pandas as pd
from gensim.models import KeyedVectors

W2V_DIM   = 300
GLOVE_DIM = 100
GLOVE_PATH = "data/glove/glove.6B.100d.txt"
W2V_PATH = os.path.expanduser(
    "~/gensim-data/word2vec-google-news-300/word2vec-google-news-300.gz")
PROC = "data/processed"

# ---------- Muat hasil 01 ----------
def load_vocab(suffix):
    with open(f"{PROC}/vocab{suffix}.pkl", "rb") as f:
        return pickle.load(f)

def load_tokens(name, suffix):
    df = pd.read_csv(f"{PROC}/{name}_clean{suffix}.csv")
    return [str(t).split() if pd.notna(t) else [] for t in df["text"]]

SPLITS = ("train", "val", "test")
vocab_glove = load_vocab("")
vocab_w2v   = load_vocab("_w2v")
tok_glove = {s: load_tokens(s, "") for s in SPLITS}
tok_w2v   = {s: load_tokens(s, "_w2v") for s in SPLITS}

# ---------- 1. Word2Vec pretrained Google News (paper: pretrained, file tidak disebut) ----------
print("Memuat Google News Word2Vec, tunggu beberapa menit...")
w2v_lookup = KeyedVectors.load_word2vec_format(W2V_PATH, binary=True)

# ---------- 2. GloVe (pretrained) ----------
glove = {}
with open(GLOVE_PATH, encoding="utf-8") as f:
    for line in f:
        parts = line.rstrip().split(" ")
        glove[parts[0]] = np.asarray(parts[1:], dtype=np.float32)

# ---------- 3. Matriks embedding sejajar dengan vocab masing-masing ----------
def build_matrix(name, vocab, dim, lookup, rng):
    mat = np.zeros((len(vocab), dim), dtype=np.float32)   # <PAD> tetap nol
    hit = 0
    for word, idx in vocab.items():
        if word == "<PAD>":
            continue
        if word in lookup:
            mat[idx] = lookup[word]
            hit += 1
        else:
            mat[idx] = rng.uniform(-0.25, 0.25, dim)
    print(f"Coverage {name}: {hit}/{len(vocab)-1}")
    np.save(f"{PROC}/emb_{name}.npy", mat)

build_matrix("word2vec", vocab_w2v, W2V_DIM, w2v_lookup, np.random.default_rng(42))

# GloVe: posisi RNG disamakan dengan versi sebelumnya supaya matriksnya identik
rng_glove = np.random.default_rng(42)
rng_glove.uniform(-0.25, 0.25, W2V_DIM)
build_matrix("glove", vocab_glove, GLOVE_DIM, glove, rng_glove)

# ---------- 4. Vektor dokumen (rata-rata) untuk model klasik ----------
def doc_mean(token_lists, lookup, dim):
    out = np.zeros((len(token_lists), dim), dtype=np.float32)
    for i, toks in enumerate(token_lists):
        vecs = [lookup[t] for t in toks if t in lookup]
        if vecs:
            out[i] = np.mean(vecs, axis=0)
    return out

np.savez(f"{PROC}/doc_w2v.npz",
         **{s: doc_mean(tok_w2v[s], w2v_lookup, W2V_DIM) for s in SPLITS})
np.savez(f"{PROC}/doc_glove.npz",
         **{s: doc_mean(tok_glove[s], glove, GLOVE_DIM) for s in SPLITS})
print("Selesai: emb_*.npy, doc_w2v.npz, doc_glove.npz")