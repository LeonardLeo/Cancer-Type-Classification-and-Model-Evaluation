import numpy as np
import pandas as pd
import pytest
from reliability import probability_diagnostics, analyse
from classify import FEATURES, EXCLUDE, GROUP, TARGET


def test_perfect_predictions():
    result = probability_diagnostics(["A", "B"], [[1, 0], [0, 1]], ["A", "B"])
    assert result["accuracy"] == 1
    assert result["brier"] == 0
    assert result["ece"] == 0
    assert result["confusion"] == [[1, 0], [0, 1]]
    assert sum(b["count"] for b in result["calibration"]) == 2


def test_uniform_and_empty_coverage():
    result = probability_diagnostics(["A", "B"], [[.5, .5], [.5, .5]], ["A", "B"])
    assert result["accuracy"] == .5
    assert result["brier"] == .5
    assert result["log_loss"] == pytest.approx(np.log(2))
    assert result["selective"][-1]["accuracy"] is None
    assert result["selective"][-1]["coverage"] == 0


@pytest.mark.parametrize("p", [[[.3, .3]], [[-1, 2]], [[np.nan, 1]], [[.1, .2, .7]]])
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        probability_diagnostics(["A"], p, ["A", "B"])


def test_country_partition_reconciles():
    rng = np.random.default_rng(42)
    rows = []
    for country in range(10):
        for label in ["A", "B"]:
            for i in range(12):
                row = {name: rng.random() for name in FEATURES + EXCLUDE}
                row.update({GROUP: str(country), TARGET: label,
                            "Age_Group": "adult", "Risk_Factors": "unknown"})
                rows.append(row)
    result = analyse(pd.DataFrame(rows))
    assert result["test_countries"] == 2
    assert sum(c["count"] for c in result["countries"]) == result["test_rows"]
    for model in ("prior", "logistic"):
        metrics = result["models"][model]
        assert sum(b["count"] for b in metrics["calibration"]) == result["test_rows"]
        assert np.array(metrics["confusion"]).sum() == result["test_rows"]
        weighted = sum(c[model] * c["count"] for c in result["countries"]) / result["test_rows"]
        assert weighted == pytest.approx(metrics["accuracy"])
        assert np.all(np.diff([s["coverage"] for s in metrics["selective"]]) <= 0)
