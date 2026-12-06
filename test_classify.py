import pandas as pd
import pytest
from classify import prepare, split_indices, evaluate, EXCLUDE, FEATURES, check_class_coverage


def fixture():
    return pd.DataFrame([{"Country": f"C{i % 8}", "Cancer_Type": ["A", "B"][(i // 8) % 2],
                          "Age_Group": "adult", "Risk_Factors": ["X", "Y"][i % 3 == 0],
                          **{name: i % 11 for name in FEATURES[2:]}, **dict.fromkeys(EXCLUDE, i)}
                         for i in range(160)])


def test_exclusion_and_groups():
    x, y, groups = prepare(fixture())
    assert not set(EXCLUDE + ["Country", "Cancer_Type"]) & set(x)
    a, b = split_indices(y, groups, "country")
    assert not set(groups.iloc[a]) & set(groups.iloc[b])


def test_missing_target():
    with pytest.raises(ValueError):
        prepare(fixture().drop(columns="Cancer_Type"))


def test_fixture_models():
    result = evaluate(fixture())
    assert result["experiments"]["country"]["shared_countries"] == 0
    assert set(result["experiments"]["random"]["models"]) == {"prior", "logistic", "gradient_boosting"}


def test_repeated_country_checks():
    from sensitivity import repeated_country_checks
    result = repeated_country_checks(fixture(), seeds=(13, 42))
    assert len(result["splits"]) == 2
    assert all(r["test_countries"] > 0 for r in result["splits"])
    assert result["accuracy_difference_range"][0] <= result["accuracy_difference_range"][1]


def test_accuracy_chart():
    from visualise import render
    output = render(evaluate(fixture()))
    assert "0–100%" in output
    assert "<svg" in output



def test_unknown_feature_rejected():
    frame = fixture().assign(future_outcome=1)
    with pytest.raises(ValueError, match="Unexpected columns"):
        prepare(frame)


def test_missing_class_partition_rejected():
    y = pd.Series(["A", "A", "B", "B"])
    with pytest.raises(ValueError, match="Every class"):
        check_class_coverage(y, [0, 1], [2, 3])
