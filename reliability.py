"""Probability reliability and error analysis on a fixed country holdout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from classify import prepare, split_indices, check_class_coverage


def probability_diagnostics(y, probabilities, labels):
    y, p, labels = np.asarray(y), np.asarray(probabilities, dtype=float), np.asarray(labels)
    if (len(y) == 0 or len(labels) < 2 or len(set(labels)) != len(labels)
            or p.shape != (len(y), len(labels)) or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(axis=1), 1)
            or not np.isin(y, labels).all()):
        raise ValueError("Invalid labels or probability matrix")
    predicted = labels[p.argmax(axis=1)]
    correct = predicted == y
    confidence = p.max(axis=1)
    observed = y[:, None] == labels
    bins = []
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        mask = (confidence >= lo) & ((confidence < hi) if hi < 1 else (confidence <= hi))
        if mask.any():
            bins.append(dict(lower=float(lo), upper=float(hi), count=int(mask.sum()),
                             confidence=float(confidence[mask].mean()), accuracy=float(correct[mask].mean())))
    coverage = []
    for threshold in (.10, .12, .15, .20, .30, .50, .70, .90):
        mask = confidence >= threshold
        coverage.append(dict(threshold=threshold, count=int(mask.sum()), coverage=float(mask.mean()),
                             accuracy=float(correct[mask].mean()) if mask.any() else None))
    return dict(accuracy=float(correct.mean()), log_loss=float(log_loss(y, p, labels=labels)),
                brier=float(np.mean(np.sum((p - observed)**2, axis=1))),
                ece=float(sum(b["count"] * abs(b["confidence"] - b["accuracy"]) for b in bins)/len(y)),
                calibration=bins, selective=coverage,
                confusion=confusion_matrix(y, predicted, labels=labels).tolist())


def analyse(frame):
    x, y, groups = prepare(frame)
    train, test = split_indices(y, groups, "country")
    check_class_coverage(y, train, test)
    if set(groups.iloc[train]) & set(groups.iloc[test]):
        raise ValueError("Country overlap between partitions")
    numeric = list(x.select_dtypes(include="number").columns)
    categorical = [c for c in x if c not in numeric]
    transform = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])
    models = {"prior": DummyClassifier(strategy="prior"),
              "logistic": make_pipeline(transform, LogisticRegression(max_iter=300, random_state=42))}
    labels = sorted(y.unique())
    actual = y.iloc[test].to_numpy()
    countries = groups.iloc[test].to_numpy()
    result = dict(labels=labels, train_rows=len(train), test_rows=len(test),
                  test_countries=len(set(countries)), models={}, countries=[])
    correctness = {}
    for name, estimator in models.items():
        estimator.fit(x.iloc[train], y.iloc[train])
        p = estimator.predict_proba(x.iloc[test])
        if list(estimator.classes_) != labels:
            raise ValueError("Probability column order does not match labels")
        result["models"][name] = probability_diagnostics(actual, p, labels)
        correctness[name] = (np.asarray(labels)[p.argmax(axis=1)] == actual)
    for country in sorted(set(countries)):
        mask = countries == country
        row = dict(country=str(country), count=int(mask.sum()))
        for name, values in correctness.items():
            row[name] = float(values[mask].mean())
        row["difference"] = row["logistic"] - row["prior"]
        result["countries"].append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Datasets/global_cancer_predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/reliability.json"))
    args = parser.parse_args()
    report = analyse(pd.read_csv(args.data))
    report["source_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, allow_nan=False))
