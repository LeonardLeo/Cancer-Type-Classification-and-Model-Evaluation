"""Repeat country-held-out linear classification against a prior baseline."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from classify import prepare, check_class_coverage


def repeated_country_checks(frame, seeds=(13, 42, 73, 101, 211)):
    x, y, groups = prepare(frame)
    numeric = list(x.select_dtypes(include="number").columns)
    categorical = [c for c in x if c not in numeric]
    results = []
    for seed in seeds:
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(x, y, groups))
        assert not set(groups.iloc[train]) & set(groups.iloc[test])
        check_class_coverage(y, train, test)
        baseline = DummyClassifier(strategy="prior").fit(x.iloc[train], y.iloc[train])
        transform = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
        ])
        model = make_pipeline(transform, LogisticRegression(max_iter=300, random_state=seed))
        model.fit(x.iloc[train], y.iloc[train])
        result = {"seed": seed, "train_rows": len(train), "test_rows": len(test),
                  "test_countries": int(groups.iloc[test].nunique()), "models": {}}
        for name, estimator in (("prior", baseline), ("logistic", model)):
            predicted = estimator.predict(x.iloc[test])
            result["models"][name] = {"accuracy": accuracy_score(y.iloc[test], predicted),
                                      "balanced_accuracy": balanced_accuracy_score(y.iloc[test], predicted),
                                      "macro_f1": f1_score(y.iloc[test], predicted, average="macro", zero_division=0)}
        results.append(result)
    differences = [r["models"]["logistic"]["accuracy"]-r["models"]["prior"]["accuracy"] for r in results]
    return {"splits": results, "accuracy_difference_range": [min(differences), max(differences)],
            "mean_accuracy_difference": float(np.mean(differences)),
            "warning": "Splits overlap across repetitions; these descriptive differences are not independent estimates or confidence intervals."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Datasets/global_cancer_predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/country_sensitivity.json"))
    args = parser.parse_args()
    result = repeated_country_checks(pd.read_csv(args.data))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))
