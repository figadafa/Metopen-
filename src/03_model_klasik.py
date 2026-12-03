import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

SEED = 42
PROC = "data/processed"
RES = "results"
OUT = f"{RES}/classical_results_revisi.csv"   # hasil lama tidak ditimpa
os.makedirs(RES, exist_ok=True)

# F1 test Tabel 13 (COVID-19)
MODEL_ORDER = ["LR", "SVM", "MNB", "DT", "RF", "XGB", "Ensemble"]
PAPER_F1 = {
    "BoW":      [0.9342, 0.9349, 0.9090, 0.8925, 0.9310, 0.8997, 0.9351],
    "TF-IDF":   [0.9335, 0.9462, 0.9236, 0.8751, 0.8759, 0.8934, 0.9387],
    "Word2Vec": [0.9074, 0.9102, 0.8549, 0.8014, 0.8790, 0.8967, 0.9055],
    "GloVe":    [0.8289, 0.8284, 0.7421, 0.7519, 0.8411, 0.8510, 0.8523],
}

# ---------- Muat data hasil 01 ----------
def read_text(name):
    df = pd.read_csv(f"{PROC}/{name}_clean.csv")
    df["text"] = df["text"].fillna("")
    return df["text"].values, df["label"].values.astype(int)

X_tr_txt, y_tr = read_text("train")
X_va_txt, y_va = read_text("val")
X_te_txt, y_te = read_text("test")

w2v = np.load(f"{PROC}/doc_w2v.npz")       # dibuat di 02
glove = np.load(f"{PROC}/doc_glove.npz")   # dibuat di 02

# ---------- Representasi ----------
def rep_bow():
    v = CountVectorizer()
    return v.fit_transform(X_tr_txt), v.transform(X_va_txt), v.transform(X_te_txt)

def rep_tfidf():
    v = TfidfVectorizer()
    return v.fit_transform(X_tr_txt), v.transform(X_va_txt), v.transform(X_te_txt)

def rep_w2v():
    return w2v["train"], w2v["val"], w2v["test"]

def rep_glove():
    return glove["train"], glove["val"], glove["test"]

REPS = [("BoW", rep_bow), ("TF-IDF", rep_tfidf),
        ("Word2Vec", rep_w2v), ("GloVe", rep_glove)]

# ---------- Model ----------
def build_models(rep_name):
    models = {
        "LR":  LogisticRegression(max_iter=1000, random_state=SEED),
        "SVM": SVC(kernel="linear", random_state=SEED),
        "MNB": MultinomialNB(),
        "DT":  DecisionTreeClassifier(random_state=SEED),
        "RF":  RandomForestClassifier(random_state=SEED, n_jobs=-1),
        "XGB": XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=-1),
    }
    # MNB butuh fitur non-negatif, embedding bisa negatif, jadi di-scale ke [0,1]
    if rep_name in ("Word2Vec", "GloVe"):
        models["MNB"] = make_pipeline(MinMaxScaler(), MultinomialNB())
    return models

def metrics(y, p):
    return {
        "Accuracy":  accuracy_score(y, p),
        "Precision": precision_score(y, p),
        "Recall":    recall_score(y, p),
        "F1":        f1_score(y, p),
    }

# ---------- Jalankan ----------
rows = []
for rep_name, rep_fn in REPS:
    Xtr, Xva, Xte = rep_fn()
    models = build_models(rep_name)
    models["Ensemble"] = VotingClassifier(
        estimators=[(n, models[n]) for n in ["LR", "SVM", "DT", "MNB", "RF", "XGB"]],
        voting="hard",
    )

    for name, model in models.items():
        model.fit(Xtr, y_tr)
        for split, X, y in [("val", Xva, y_va), ("test", Xte, y_te)]:
            m = metrics(y, model.predict(X))
            row = {"representasi": rep_name, "model": name, "split": split, **m}
            if split == "test":
                row["Paper_F1"] = PAPER_F1[rep_name][MODEL_ORDER.index(name)]
                row["Selisih_F1"] = m["F1"] - row["Paper_F1"]
            rows.append(row)
        print(f"selesai: {rep_name} | {name}")

df = pd.DataFrame(rows).round(4)
df.to_csv(OUT, index=False)
print("\nHasil test set:")
print(df[df["split"] == "test"].to_string(index=False))