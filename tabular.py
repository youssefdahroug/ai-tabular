"""Day 25: do neural nets beat gradient boosting on tabular data?

Adult census income dataset (UCI). Official train (32,561 rows) and test (16,281 rows).
Protocol: the train file is split 90/10 into train/validation; every hyperparameter is chosen on
validation; the official test file is scored once, after the configuration is locked.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SEED = 0
CATS = ["workclass", "education", "marital", "occupation", "relationship", "race", "sex",
        "native_country"]
NUMS = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital", "occupation",
        "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week",
        "native_country", "income"]


def save(key, value):
    path = os.path.join(HERE, "results.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    R[key] = value
    json.dump(R, open(path, "w"), indent=1)
    print(key, value, flush=True)


def load():
    def read(path, test=False):
        df = pd.read_csv(path, header=None, names=COLS, skipinitialspace=True,
                         skiprows=1 if test else 0, na_values="?")
        df["income"] = df["income"].astype(str).str.replace(".", "", regex=False).str.strip()
        df["target"] = (df["income"] == ">50K").astype(int)
        return df.drop(columns=["income"])

    tr = read(os.path.join(DATA, "adult.data"))
    te = read(os.path.join(DATA, "adult.test"), test=True)
    return tr, te


def prepare(tr, te):
    """One-hot for the linear model, ordinal codes + standardised numerics for trees and nets."""
    y_tr, y_te = tr["target"].values, te["target"].values
    Xtr_raw, Xte_raw = tr.drop(columns=["target"]), te.drop(columns=["target"])

    # shared category vocabularies from train only
    vocab = {c: sorted(Xtr_raw[c].astype(str).unique()) for c in CATS}
    med = {c: float(Xtr_raw[c].median()) for c in NUMS}
    mu = {c: float(Xtr_raw[c].mean()) for c in NUMS}
    sd = {c: float(Xtr_raw[c].std() or 1.0) for c in NUMS}

    def ordinal(df):
        out = np.zeros((len(df), len(CATS) + len(NUMS)), dtype=np.float32)
        for j, c in enumerate(CATS):
            m = {v: i for i, v in enumerate(vocab[c])}
            out[:, j] = df[c].astype(str).map(m).fillna(len(m)).values
        for j, c in enumerate(NUMS):
            v = df[c].astype(float).fillna(med[c]).values
            out[:, len(CATS) + j] = (v - mu[c]) / sd[c]
        return out

    def onehot(df):
        parts = []
        for c in CATS:
            m = {v: i for i, v in enumerate(vocab[c])}
            idx = df[c].astype(str).map(m).fillna(len(m)).astype(int).values
            oh = np.zeros((len(df), len(m) + 1), dtype=np.float32)
            oh[np.arange(len(df)), idx] = 1
            parts.append(oh)
        nums = np.stack([df[c].astype(float).fillna(med[c]).values for c in NUMS], axis=1)
        nums = (nums - nums.mean(0)) / (nums.std(0) + 1e-9)
        parts.append(nums.astype(np.float32))
        return np.concatenate(parts, axis=1)

    return {"ordinal": (ordinal(Xtr_raw), ordinal(Xte_raw)),
            "onehot": (onehot(Xtr_raw), onehot(Xte_raw)),
            "y": (y_tr, y_te),
            "cardinalities": [len(vocab[c]) + 1 for c in CATS]}


def split_train_val(y, frac=0.1):
    rng = np.random.RandomState(SEED)
    idx = rng.permutation(len(y))
    n_val = int(round(frac * len(y)))
    return idx[n_val:], idx[:n_val]


def stage_sklearn():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    tr, te = load()
    P = prepare(tr, te)
    y_tr, y_te = P["y"]
    tr_idx, va_idx = split_train_val(y_tr)
    t0 = time.time()

    save("data", {"train_rows": int(len(y_tr)), "test_rows": int(len(y_te)),
                  "val_rows": int(len(va_idx)), "positive_rate_train": round(float(y_tr.mean()), 4),
                  "positive_rate_test": round(float(y_te.mean()), 4),
                  "majority_baseline_test": round(float(max(y_te.mean(), 1 - y_te.mean())), 4)})

    Xoh_tr, Xoh_te = P["onehot"]
    Xord_tr, Xord_te = P["ordinal"]

    # --- selection on validation ---
    grid = []
    for C in (0.1, 1.0):
        clf = LogisticRegression(max_iter=2000, C=C, n_jobs=1).fit(Xoh_tr[tr_idx], y_tr[tr_idx])
        grid.append({"model": "logreg", "C": C,
                     "val": round(float(clf.score(Xoh_tr[va_idx], y_tr[va_idx])), 4)})
    for lr, leaves in ((0.1, 31), (0.1, 63)):
        g = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves,
                                           random_state=SEED).fit(Xord_tr[tr_idx], y_tr[tr_idx])
        grid.append({"model": "hist_gbm", "learning_rate": lr, "leaves": leaves,
                     "val": round(float(g.score(Xord_tr[va_idx], y_tr[va_idx])), 4)})
    for n in (300,):
        rf = RandomForestClassifier(n_estimators=n, min_samples_leaf=3, random_state=SEED,
                                    n_jobs=1).fit(Xord_tr[tr_idx], y_tr[tr_idx])
        grid.append({"model": "random_forest", "trees": n,
                     "val": round(float(rf.score(Xord_tr[va_idx], y_tr[va_idx])), 4)})
    save("sklearn_grid", {"grid": grid, "wall": round(time.time() - t0, 1)})
    print("grid:", grid, flush=True)

    # --- locked configurations scored once on the official test file ---
    best_log = max([g for g in grid if g["model"] == "logreg"], key=lambda g: g["val"])
    best_gbm = max([g for g in grid if g["model"] == "hist_gbm"], key=lambda g: g["val"])
    best_rf = max([g for g in grid if g["model"] == "random_forest"], key=lambda g: g["val"])

    clf = LogisticRegression(max_iter=2000, C=best_log["C"], n_jobs=1).fit(Xoh_tr, y_tr)
    p = clf.predict_proba(Xoh_te)[:, 1]
    save("logreg", {"config": best_log, "test_acc": round(float((p > 0.5).mean() == 0 or 0), 4),
                    "test_accuracy": round(float(((p > 0.5).astype(int) == y_te).mean()), 4),
                    "test_auc": round(float(roc_auc_score(y_te, p)), 4)})

    g = HistGradientBoostingClassifier(learning_rate=best_gbm["learning_rate"],
                                       max_leaf_nodes=best_gbm["leaves"],
                                       random_state=SEED).fit(Xord_tr, y_tr)
    p = g.predict_proba(Xord_te)[:, 1]
    save("hist_gbm", {"config": best_gbm, "test_accuracy": round(float((g.predict(Xord_te) == y_te).mean()), 4),
                      "test_auc": round(float(roc_auc_score(y_te, p)), 4),
                      "wall": round(time.time() - t0, 1)})

    rf = RandomForestClassifier(n_estimators=best_rf["trees"], min_samples_leaf=3,
                                random_state=SEED, n_jobs=1).fit(Xord_tr, y_tr)
    p = rf.predict_proba(Xord_te)[:, 1]
    save("random_forest", {"config": best_rf, "test_accuracy": round(float((rf.predict(Xord_te) == y_te).mean()), 4),
                           "test_auc": round(float(roc_auc_score(y_te, p)), 4)})


class MLP(nn.Module):
    """Embeddings for the categorical columns, then a small MLP."""

    def __init__(self, cards, n_num, hidden=64, emb=8):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, emb) for c in cards])
        d = emb * len(cards) + n_num
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, xc, xn):
        e = torch.cat([emb(xc[:, i]) for i, emb in enumerate(self.embs)], dim=1)
        return self.net(torch.cat([e, xn], dim=1)).squeeze(1)


def stage_mlp(epochs=30, hidden=64, emb=8, lr=1e-3):
    from sklearn.metrics import roc_auc_score
    tr, te = load()
    P = prepare(tr, te)
    y_tr, y_te = P["y"]
    Xord_tr, Xord_te = P["ordinal"]
    n_cat = len(CATS)
    tr_idx, va_idx = split_train_val(y_tr)

    def tensors(X, idx=None):
        Xc = torch.tensor(X[:, :n_cat].astype(np.int64))
        Xn = torch.tensor(X[:, n_cat:].astype(np.float32))
        if idx is not None:
            Xc, Xn = Xc[idx], Xn[idx]
        return Xc, Xn

    cards = P["cardinalities"]
    results = {}
    t0 = time.time()
    for h in (64, 128):
        torch.manual_seed(SEED)
        model = MLP(cards, len(NUMS), hidden=h, emb=emb)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss()
        Xc, Xn = tensors(Xord_tr, tr_idx)
        yt = torch.tensor(y_tr[tr_idx].astype(np.float32))
        Vc, Vn = tensors(Xord_tr, va_idx)
        yv = torch.tensor(y_tr[va_idx].astype(np.float32))
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(yt))
            for i in range(0, len(yt), 256):
                b = perm[i:i + 256]
                opt.zero_grad()
                loss = lossf(model(Xc[b], Xn[b]), yt[b])
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            val_acc = float(((model(Vc, Vn) > 0).float() == yv).float().mean())
        results[h] = round(val_acc, 4)
        print(f"mlp hidden {h}: val {val_acc:.4f}", flush=True)
    best_h = max(results, key=results.get)
    save("mlp_grid", {"val_by_hidden": results, "best_hidden": best_h,
                      "wall": round(time.time() - t0, 1)})

    # locked configuration, scored once on test
    torch.manual_seed(SEED)
    model = MLP(cards, len(NUMS), hidden=best_h, emb=emb)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xc, Xn = tensors(Xord_tr)
    yt = torch.tensor(y_tr.astype(np.float32))
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = lossf(model(Xc[b], Xn[b]), yt[b])
            loss.backward()
            opt.step()
    model.eval()
    Tc, Tn = tensors(Xord_te)
    with torch.no_grad():
        logit = model(Tc, Tn)
        prob = torch.sigmoid(logit).numpy()
    save("mlp", {"config": {"hidden": best_h, "emb": emb, "epochs": epochs, "lr": lr},
                 "test_accuracy": round(float(((prob > 0.5).astype(int) == y_te).mean()), 4),
                 "test_auc": round(float(roc_auc_score(y_te, prob)), 4),
                 "params": int(sum(p.numel() for p in model.parameters())),
                 "wall": round(time.time() - t0, 1)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sklearn", "mlp", "all"])
    a = ap.parse_args()
    torch.manual_seed(SEED)
    if a.stage == "sklearn":
        stage_sklearn()
    elif a.stage == "mlp":
        stage_mlp()
    else:
        stage_sklearn()
        stage_mlp()
