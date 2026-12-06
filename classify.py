"""Evaluate cancer-type classification on the supplied tabular dataset."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Cancer_Type"
GROUP = "Country"
# These fields may describe outcomes or treatment after disease identification.
EXCLUDE = ["Incidence", "Mortality", "Prevalence", "Treatment_Coverage_%"]


FEATURES = ["Age_Group","Risk_Factors","Urban_Population","Health_Expenditure_%GDP","Tobacco_Use_%","Alcohol_Consumption_Liters","Physical_Activity_%","Obesity_%","Air_Quality_Index","UV_Radiation","Family_History_%","Genetic_Mutation_%","GDP_per_Capita","Life_Expectancy","Health_Infrastructure_Index","Education_Index","Population_Density"]


def check_class_coverage(y, train, test):
    labels = set(y)
    if set(y.iloc[train]) != labels or set(y.iloc[test]) != labels:
        raise ValueError("Every class must occur in both training and test partitions")


def prepare(frame):
    if not frame.columns.is_unique:
        raise ValueError("Duplicate column names")
    required = {TARGET, GROUP, *FEATURES, *EXCLUDE}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(frame.columns))}")
    if frame[[TARGET, GROUP]].isna().any().any():
        raise ValueError("Missing target or country")
    unexpected = set(frame.columns) - required
    if unexpected:
        raise ValueError(f"Unexpected columns: {sorted(unexpected)}")
    if len(frame) == 0 or frame[TARGET].nunique() < 2 or frame[GROUP].nunique() < 2:
        raise ValueError("Need observations from at least two classes and countries")
    features = frame[FEATURES]
    return features, frame[TARGET], frame[GROUP]


def split_indices(y, groups, mode):
    if mode == "random":
        return train_test_split(range(len(y)), test_size=.2, stratify=y, random_state=42)
    if mode == "country":
        return next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                    .split(y, y, groups))
    raise ValueError("Unknown split")


def evaluate(frame):
    x, y, groups = prepare(frame)
    numeric = list(x.select_dtypes(include="number").columns)
    categorical = [c for c in x.columns if c not in numeric]
    report = {"rows": len(frame), "countries": int(groups.nunique()),
              "duplicate_rows": int(frame.duplicated().sum()),
              "target_counts": {str(k): int(v) for k, v in y.value_counts().items()},
              "excluded_features": EXCLUDE + [GROUP], "features": list(x.columns),
              "experiments": {}}
    labels = sorted(y.unique())
    for mode in ("random", "country"):
        train, test = split_indices(y, groups, mode)
        check_class_coverage(y, train, test)
        entry = {"train_rows": len(train), "test_rows": len(test),
                 "shared_countries": len(set(groups.iloc[train]) & set(groups.iloc[test])),
                 "models": {}}
        for name, model in (
            ("prior", DummyClassifier(strategy="prior")),
            ("logistic", LogisticRegression(max_iter=300, random_state=42)),
            ("gradient_boosting", HistGradientBoostingClassifier(max_iter=60, random_state=42)),
        ):
            preprocess = ColumnTransformer([
                ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
                ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                     OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
            ])
            pipeline = make_pipeline(preprocess, model)
            pipeline.fit(x.iloc[train], y.iloc[train])
            predictions = pipeline.predict(x.iloc[test])
            entry["models"][name] = {
                "accuracy": accuracy_score(y.iloc[test], predictions),
                "balanced_accuracy": balanced_accuracy_score(y.iloc[test], predictions),
                "macro_f1": f1_score(y.iloc[test], predictions, average="macro", zero_division=0),
                "labels": labels,
                "confusion_matrix": confusion_matrix(y.iloc[test], predictions, labels=labels).tolist(),
            }
        report["experiments"][mode] = entry
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Datasets/global_cancer_predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/classification.json"))
    args = parser.parse_args()
    result = evaluate(pd.read_csv(args.data))
    result["source_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
