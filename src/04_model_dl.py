"""04 - Model DL (Alghamdi et al. 2022, Tabel 14) dengan Word2Vec dan GloVe.

Jalankan dari root repo:  python src/04_model_dl.py
"""
import argparse
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

PROC = "data/processed"
OUT = "results/dl_results.csv"

# Dari paper
UNITS = 128          # filter CNN dan unit LSTM/GRU
KERNEL = 5
DROPOUT = 0.3
BATCH = 32
EPOCHS = 10

MODELS = ["CNN", "BiLSTM", "BiGRU", "CNN-LSTM", "CNN-GRU",
          "CNN-BiLSTM", "CNN-BiGRU", "Hybrid"]

# F1 test Tabel 14 (COVID-19), urutan sama dengan MODELS
PAPER_F1 = {
    "word2vec": [0.9242, 0.9289, 0.9332, 0.9324, 0.9363, 0.9333, 0.9056, 0.9340],
    "glove":    [0.9563, 0.9400, 0.9461, 0.8791, 0.6869, 0.9511, 0.9502, 0.9420],
}


def build(name, matrix, max_len):
    inp = keras.Input(shape=(max_len,), dtype="int32")
    # Keputusan kita: embedding di-fine-tune (paper hanya menulis "initialised")
    x = layers.Embedding(
        matrix.shape[0], matrix.shape[1],
        embeddings_initializer=keras.initializers.Constant(matrix),
        trainable=True)(inp)

    if name == "BiLSTM":
        x = layers.Bidirectional(layers.LSTM(UNITS))(x)
    elif name == "BiGRU":
        x = layers.Bidirectional(layers.GRU(UNITS))(x)
    else:
        x = layers.Conv1D(UNITS, KERNEL, activation="relu")(x)
        if name == "CNN":
            x = layers.MaxPooling1D()(x)      # pool size 2 (default, tidak disebut paper)
            x = layers.Flatten()(x)
        elif name == "CNN-LSTM":
            x = layers.LSTM(UNITS)(x)
        elif name == "CNN-GRU":
            x = layers.GRU(UNITS)(x)
        elif name == "CNN-BiLSTM":
            x = layers.Bidirectional(layers.LSTM(UNITS))(x)
        elif name == "CNN-BiGRU":
            x = layers.Bidirectional(layers.GRU(UNITS))(x)
        elif name == "Hybrid":
            x = layers.MaxPooling1D()(x)
            x = layers.Bidirectional(layers.LSTM(UNITS, return_sequences=True))(x)
            x = layers.Bidirectional(layers.GRU(UNITS))(x)

    x = layers.Dropout(DROPOUT)(x)            # posisi dropout: keputusan kita
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out, name=name.replace("-", "_"))
    model.compile(optimizer=keras.optimizers.Adam(),   # learning rate default
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def evaluate(model, X, y):
    pred = (model.predict(X, batch_size=BATCH, verbose=0).ravel() >= 0.5).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", pos_label=1, zero_division=0)   # positif = fake
    return {"accuracy": accuracy_score(y, pred), "precision": p, "recall": r, "f1": f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding", nargs="+", default=["word2vec", "glove"],
                    choices=["word2vec", "glove"])
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    res = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    print("GPU:", tf.config.list_physical_devices("GPU") or "tidak ada (pakai CPU)")

    for emb in args.embedding:
        matrix = np.load(f"{PROC}/emb_{emb}.npy")
        # Word2Vec memakai token ber-stemming (vocab sendiri), GloVe tidak
        data = np.load(f"{PROC}/encoded{'_w2v' if emb == 'word2vec' else ''}.npz")
        X_tr, y_tr = data["X_train"], data["y_train"]
        splits = {"val": (data["X_val"], data["y_val"]),
                  "test": (data["X_test"], data["y_test"])}
        for name in args.models:
            # lewati kombinasi yang sudah selesai (bisa lanjut kalau terputus)
            if len(res) and ((res.embedding == emb) & (res.model == name) &
                             (res.epochs == args.epochs) & (res.seed == args.seed)).any():
                print(f"[skip] {emb} {name} sudah ada di {OUT}")
                continue

            print(f"\n=== {emb} | {name} ===")
            keras.backend.clear_session()
            keras.utils.set_random_seed(args.seed)
            model = build(name, matrix, X_tr.shape[1])
            # 10 epoch penuh, tanpa early stopping; validation hanya dipantau
            model.fit(X_tr, y_tr, validation_data=splits["val"],
                      epochs=args.epochs, batch_size=BATCH, shuffle=True, verbose=2)

            rows = []
            for split, (X, y) in splits.items():
                row = {"embedding": emb, "model": name, "split": split,
                       "epochs": args.epochs, "seed": args.seed, **evaluate(model, X, y)}
                if split == "test":
                    row["paper_f1"] = PAPER_F1[emb][MODELS.index(name)]
                    row["selisih_f1"] = row["f1"] - row["paper_f1"]
                    print(f"TEST F1 {row['f1']:.4f} | paper {row['paper_f1']:.4f}")
                rows.append(row)
            res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
            res.to_csv(OUT, index=False)

    print("\nSelesai. Hasil di", OUT)


if __name__ == "__main__":
    main()