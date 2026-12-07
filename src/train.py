"""Score design and validation on the labelled clip set.

Two candidate scorers are compared on the same features:

  rule  : score = max over frames of (proximity + 0.5 * intrusion)
          proximity already mixes 1/TTC with how close the object is, intrusion covers
          objects entering the ego path from the side.
  model : logistic regression on the four per-frame features (max over the window),
          fitted on the development split.

Both are reported. The number that matters is cross-validated clip-level AUC, because
the set is small (97 clips, 16 of them negative) and a single split is noisy.

    python -m src.train --features results/features --out results
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from src.common import save_json

POSITIVE = {"Crash", "Near Crash"}
FEATURES = ["approach", "proximity", "intrusion", "size"]


def load(feature_dir: str):
    rows = []
    for npz in sorted(glob.glob(os.path.join(feature_dir, "*.npz"))):
        meta_path = npz.replace(".npz", ".json")
        if not os.path.exists(meta_path):
            continue
        meta = json.load(open(meta_path))
        arr = np.load(npz)["feats"]
        if len(arr) == 0:
            continue
        if meta["category"] not in POSITIVE | {"Normal"}:
            continue          # Outliers carry no label: the dataset author could not sort them
        rows.append({"clip": meta["clip"], "category": meta["category"], "split": meta["split"],
                     "frames": meta["frames"], "duration_s": meta["duration_s"],
                     "x": [float(arr[:, i].max()) for i in range(len(FEATURES))],
                     "rule": float((arr[:, 1] + 0.5 * arr[:, 2]).max()),
                     "y": 1 if meta["category"] in POSITIVE else 0})
    return rows


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def fit_logreg(X, y, l2=0.05, iters=3000, lr=0.5):
    w, b = np.zeros(X.shape[1]), 0.0
    n = len(X)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (p - y) / n + l2 * w)
        b -= lr * float(np.mean(p - y))
    return w, b


def folds(rows, k=5, seed=7):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(rows))
    rng.shuffle(idx)
    return [idx[i::k] for i in range(k)]


def cv_auc(rows, score_fn, k=5):
    scores = np.zeros(len(rows))
    for test_idx in folds(rows, k):
        train_idx = np.setdiff1d(np.arange(len(rows)), test_idx)
        scores[test_idx] = score_fn(rows, train_idx, test_idx)
    y = [r["y"] for r in rows]
    return auc(list(scores), y), scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="results/features")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    rows = load(args.features)
    if len(rows) < 20:
        print(json.dumps({"error": "not enough clips", "n": len(rows)}))
        return

    # rule: no fitting needed, so cross-validation is just the AUC on all clips
    y = [r["y"] for r in rows]
    rule_auc = auc([r["rule"] for r in rows], y)

    def rule_fn(rs, train_idx, test_idx):
        return np.array([rs[i]["rule"] for i in test_idx])

    def model_fn(rs, train_idx, test_idx):
        Xtr = np.array([rs[i]["x"] for i in train_idx])
        ytr = np.array([rs[i]["y"] for i in train_idx], dtype=float)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        w, b = fit_logreg((Xtr - mu) / sd, ytr)
        Xte = (np.array([rs[i]["x"] for i in test_idx]) - mu) / sd
        return 1 / (1 + np.exp(-(Xte @ w + b)))

    model_cv, model_scores = cv_auc(rows, model_fn)
    rule_cv, rule_scores = cv_auc(rows, rule_fn)

    # threshold from the development split, alert rates per category on everything
    dev = [r for r in rows if r["split"] == "dev"]
    best_t, best_j = 0.5, -1
    for i in range(5, 100):
        t = i / 100
        tp = sum(1 for r in dev if r["y"] and r["rule"] >= t)
        fp = sum(1 for r in dev if not r["y"] and r["rule"] >= t)
        fn = sum(1 for r in dev if r["y"] and r["rule"] < t)
        tn = sum(1 for r in dev if not r["y"] and r["rule"] < t)
        j = tp / max(tp + fn, 1) - fp / max(fp + tn, 1)
        if j > best_j:
            best_j, best_t = j, t

    by_cat = {}
    for cat in ("Normal", "Near Crash", "Crash"):
        sub = [r for r in rows if r["category"] == cat]
        if sub:
            by_cat[cat] = {"n": len(sub),
                           "alert_rate": round(sum(1 for r in sub if r["rule"] >= best_t) / len(sub), 3),
                           "median_score": round(float(np.median([r["rule"] for r in sub])), 3)}

    test = [r for r in rows if r["split"] == "test"]
    tp = sum(1 for r in test if r["y"] and r["rule"] >= best_t)
    fp = sum(1 for r in test if not r["y"] and r["rule"] >= best_t)
    fn = sum(1 for r in test if r["y"] and r["rule"] < best_t)
    tn = sum(1 for r in test if not r["y"] and r["rule"] < best_t)

    out = {
        "n_clips": len(rows), "n_positive": int(sum(y)), "n_negative": len(rows) - int(sum(y)),
        "categories": {c: sum(1 for r in rows if r["category"] == c) for c in
                       ("Normal", "Near Crash", "Crash")},
        "rule": {
            "definition": "score = max over frames of (proximity + 0.5 * intrusion)",
            "auc_all_clips": round(rule_auc, 3),
            "auc_5fold": round(rule_cv, 3),
            "threshold_from_dev": best_t,
            "by_category": by_cat,
            "holdout_at_threshold": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                                     "recall": round(tp / max(tp + fn, 1), 3),
                                     "precision": round(tp / max(tp + fp, 1), 3),
                                     "false_alarm_rate": round(fp / max(fp + tn, 1), 3)},
        },
        "model": {"auc_5fold": round(model_cv, 3) if model_cv else None,
                  "note": "logistic on 4 features, cross-validated the same way"},
        "per_clip": [{"clip": r["clip"], "category": r["category"], "split": r["split"],
                      "rule_score": round(r["rule"], 4), "model_score": round(float(ms), 4),
                      "features": [round(v, 4) for v in r["x"]]}
                     for r, ms in zip(rows, model_scores)],
    }
    save_json(out, os.path.join(args.out, "model.json"))
    print(json.dumps({k: v for k, v in out.items() if k != "per_clip"}, indent=2))


if __name__ == "__main__":
    main()
