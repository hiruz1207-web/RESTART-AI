"""Train and evaluate the RESTART AI time-context model.

    python train.py --data data/MS-LaTTE.json
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             hamming_loss, precision_score, recall_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from restart.data import LABELS, load_dataset

SEED = 42


def build(classifier):
    features = ColumnTransformer([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "title"),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                  sublinear_tf=True), "title"),
        ("category", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "category"),
    ])
    return Pipeline([("features", features), ("clf", OneVsRestClassifier(classifier))])


def candidates():
    for c in (0.3, 1, 3, 10):
        yield f"LogisticRegression C={c}", build(LogisticRegression(C=c, max_iter=3000)), "predict_proba"
    for c in (0.1, 0.3, 1):
        yield f"LinearSVM C={c}", build(LinearSVC(C=c)), "decision_function"


def best_thresholds(y, scores):
    """Per-label decision threshold that maximises F1 on out-of-fold scores."""
    out = []
    for i in range(y.shape[1]):
        grid = np.quantile(scores[:, i], np.linspace(0.01, 0.99, 99))
        f1 = [f1_score(y[:, i], scores[:, i] >= t, zero_division=0) for t in grid]
        out.append(float(grid[int(np.argmax(f1))]))
    return np.array(out)


def evaluate(y, scores, pred):
    top = scores.argmax(axis=1)
    return {
        "micro_f1": f1_score(y, pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "micro_precision": precision_score(y, pred, average="micro", zero_division=0),
        "micro_recall": recall_score(y, pred, average="micro", zero_division=0),
        "mean_average_precision": average_precision_score(y, scores, average="macro"),
        "hamming_loss": hamming_loss(y, pred),
        "exact_match_accuracy": accuracy_score(y, pred),
        "top1_slot_hit_rate": float(y[np.arange(len(y)), top].mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/MS-LaTTE.json")
    parser.add_argument("--out", default="models")
    args = parser.parse_args()

    df = load_dataset(args.data)
    X, y = df[["title", "category"]], df[LABELS].to_numpy()
    # Group by title so the same task never sits in both train and test.
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(split.split(X, y, groups=df["title"]))
    X_tr, X_te, y_tr, y_te = X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx]
    groups = df["title"].iloc[train_idx]
    print(f"{len(df)} tasks: {len(train_idx)} train, {len(test_idx)} test")

    # Model selection uses cross-validation on the training split only.
    results, best = {}, None
    for name, model, method in candidates():
        scores = cross_val_predict(model, X_tr, y_tr, groups=groups,
                                   cv=GroupKFold(5), method=method, n_jobs=-1)
        thresholds = best_thresholds(y_tr, scores)
        cv = evaluate(y_tr, scores, (scores >= thresholds).astype(int))
        results[name] = cv
        print(f"  {name:28s} macro-F1 {cv['macro_f1']:.3f}  micro-F1 {cv['micro_f1']:.3f}"
              f"  mAP {cv['mean_average_precision']:.3f}")
        # Rank by mAP (threshold-free). The app needs probabilities, so only LR can ship.
        if method == "predict_proba" and (best is None or cv["mean_average_precision"] > best[0]):
            best = (cv["mean_average_precision"], name, model, thresholds)

    _, name, model, thresholds = best
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)
    test = evaluate(y_te, proba, (proba >= thresholds).astype(int))

    # Baseline ignores the text: it always predicts from label frequencies.
    dummy = DummyClassifier(strategy="prior")
    base = OneVsRestClassifier(dummy).fit(X_tr, y_tr).predict_proba(X_te)
    base_thr = best_thresholds(y_tr, np.tile(y_tr.mean(axis=0), (len(y_tr), 1)))
    baseline = evaluate(y_te, base, (base >= base_thr - 1e-9).astype(int))

    per_label = {}
    for i, lab in enumerate(LABELS):
        pred = proba[:, i] >= thresholds[i]
        per_label[lab] = {
            "positive_rate": float(y_te[:, i].mean()),
            "precision": precision_score(y_te[:, i], pred, zero_division=0),
            "recall": recall_score(y_te[:, i], pred, zero_division=0),
            "f1": f1_score(y_te[:, i], pred, zero_division=0),
        }

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    joblib.dump({"model": model, "labels": LABELS, "thresholds": thresholds,
                 "base_rates": y_tr.mean(axis=0), "name": name,
                 "sklearn_version": sklearn.__version__}, out / "restart_ai.joblib", compress=3)
    report = {"selected": name, "n_train": len(train_idx), "n_test": len(test_idx),
              "cross_validation": results, "test": test, "test_baseline": baseline,
              "per_label": per_label}
    (out / "metrics.json").write_text(json.dumps(report, indent=2))

    print(f"\nSelected: {name}\n{'metric':28s}{'model':>8s}{'baseline':>10s}")
    for key in test:
        print(f"{key:28s}{test[key]:8.3f}{baseline[key]:10.3f}")
    print()
    for lab, m in per_label.items():
        print(f"{lab:14s} rate {m['positive_rate']:.2f}  P {m['precision']:.2f}  R {m['recall']:.2f}  F1 {m['f1']:.2f}")


if __name__ == "__main__":
    main()
