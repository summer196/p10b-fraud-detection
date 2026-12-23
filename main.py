"""Fraud detection: MLP 1 hidden layer (12 ReLU) + sigmoid, ditulis dari nol dengan NumPy."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HIDDEN, LR, BETA = 12, 0.05, 0.9
BATCH, MAX_EPOCH, PATIENCE, SEED = 64, 100, 10, 42


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def init_params(n_in, rng):
    # He initialization (cocok untuk ReLU)
    return {"W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, HIDDEN)), "b1": np.zeros(HIDDEN),
            "W2": rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, 1)), "b2": np.zeros(1)}


def forward(p, X):
    z1 = X @ p["W1"] + p["b1"]
    h1 = np.maximum(0, z1)
    z2 = (h1 @ p["W2"] + p["b2"]).ravel()
    return z1, h1, z2


def loss_fn(p, X, y, pos_weight):
    """Binary cross-entropy berbobot, dihitung dari logit agar stabil."""
    z = forward(p, X)[2]
    return np.mean(pos_weight * y * np.logaddexp(0, -z) + (1 - y) * np.logaddexp(0, z))


def backward(p, X, y, pos_weight):
    z1, h1, z2 = forward(p, X)
    out = sigmoid(z2)
    # turunan loss berbobot terhadap logit
    d2 = (-pos_weight * y * (1 - out) + (1 - y) * out)[:, None] / len(y)
    d1 = (d2 @ p["W2"].T) * (z1 > 0)
    return {"W1": X.T @ d1, "b1": d1.sum(0), "W2": h1.T @ d2, "b2": d2.sum(0)}


def gradient_check(eps=1e-6):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 4))
    y = np.array([1, 0, 0, 1, 0, 1, 0, 0], float)
    p = init_params(4, rng)
    grads = backward(p, X, y, 3.0)
    num = {k: np.zeros_like(v) for k, v in p.items()}
    for k, v in p.items():
        for idx in np.ndindex(v.shape):
            old = v[idx]
            v[idx] = old + eps
            plus = loss_fn(p, X, y, 3.0)
            v[idx] = old - eps
            minus = loss_fn(p, X, y, 3.0)
            v[idx] = old
            num[k][idx] = (plus - minus) / (2 * eps)
    a = np.concatenate([grads[k].ravel() for k in p])
    n = np.concatenate([num[k].ravel() for k in p])
    return float(np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n)))


def load_data(path):
    df = pd.read_csv(path)
    y = df.pop("is_fraud").to_numpy(float)
    ids = df.pop("transaction_id")
    raw = df.copy()
    df["amount_idr"] = np.log1p(df["amount_idr"])
    df = pd.get_dummies(df, columns=["merchant_category", "channel"], dtype=float)
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
    scaler = StandardScaler().fit(df.iloc[tr])
    X = scaler.transform(df)
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te]), raw.assign(transaction_id=ids).iloc[te]


def train(train_set, val_set, beta, pos_weight):
    (X, y), (Xv, yv) = train_set, val_set
    rng = np.random.default_rng(SEED)
    p = init_params(X.shape[1], rng)
    vel = {k: np.zeros_like(v) for k, v in p.items()}
    best, best_p, wait, hist = np.inf, None, 0, {"train": [], "val": []}
    for _ in range(MAX_EPOCH):
        order = rng.permutation(len(y))
        for s in range(0, len(y), BATCH):
            b = order[s:s + BATCH]
            g = backward(p, X[b], y[b], pos_weight)
            for k in p:
                vel[k] = beta * vel[k] + g[k]
                p[k] -= LR * vel[k]
        hist["train"].append(float(loss_fn(p, X, y, pos_weight)))
        hist["val"].append(float(loss_fn(p, Xv, yv, pos_weight)))
        if hist["val"][-1] < best:
            best, best_p, wait = hist["val"][-1], {k: v.copy() for k, v in p.items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    hist["best_epoch"] = int(np.argmin(hist["val"])) + 1
    return best_p, hist


def evaluate(p, val_set, test_set):
    # ambang dipilih di data validasi (F1 maksimum)
    Xv, yv = val_set
    prec, rec, thr = precision_recall_curve(yv, sigmoid(forward(p, Xv)[2]))
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    t = float(thr[np.argmax(f1)])
    X, y = test_set
    prob = sigmoid(forward(p, X)[2])
    pred = (prob >= t).astype(int)
    return {"threshold": t, "confusion_matrix": confusion_matrix(y, pred).tolist(),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred)), "f1": float(f1_score(y, pred)),
            "pr_auc": float(average_precision_score(y, prob))}, pred


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "transaksi_fraud.csv"
    error = gradient_check()
    print(f"Gradient check, selisih relatif: {error:.2e}")
    assert error < 1e-5, "gradient check gagal"
    tr, va, te, raw_test = load_data(path)
    pos_weight = float((tr[1] == 0).sum() / (tr[1] == 1).sum())
    results = {"gradient_check": error, "pos_weight": pos_weight}
    plt.figure(figsize=(8, 4.5))
    for name, beta in (("momentum", BETA), ("tanpa_momentum", 0.0)):
        p, hist = train(tr, va, beta, pos_weight)
        metrics, pred = evaluate(p, va, te)
        be = hist["best_epoch"]
        results[name] = dict(metrics, beta=beta, epochs=len(hist["val"]), best_epoch=be,
                             train_loss=hist["train"][be - 1], val_loss=hist["val"][be - 1],
                             hist=hist)
        for split, style in (("train", "-"), ("val", "--")):
            plt.plot(range(1, len(hist[split]) + 1), hist[split], style, label=f"{split}, beta={beta}")
        print(name, json.dumps(results[name]))
        if beta == BETA:
            raw_test[(te[1] == 1) & (pred == 0)].to_csv("hasil/false_negative.csv", index=False)
            fn_info = (raw_test.assign(y=te[1], pred=pred), p)
    plt.xlabel("epoch")
    plt.ylabel("BCE berbobot")
    plt.legend()
    plt.tight_layout()
    plt.savefig("hasil/loss.png", dpi=150)
    with open("hasil/metrik.json", "w") as f:
        json.dump(results, f, indent=2)
    from laporan import tulis_readme
    tulis_readme(results, fn_info[0], dict(hidden=HIDDEN, lr=LR, beta=BETA, batch=BATCH,
                                           max_epoch=MAX_EPOCH, patience=PATIENCE, seed=SEED))
    print("README.md diperbarui dengan hasil run ini.")


if __name__ == "__main__":
    main()
