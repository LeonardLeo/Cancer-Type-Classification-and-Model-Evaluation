# Cancer Type Classification and Model Evaluation

How well can a model distinguish ten recorded cancer types when it encounters countries that were absent from training? The results from this dataset are close to chance, even with nonlinear models. I compared the accuracy and probability estimates against a simple class-prior baseline to see whether the available features offer any reliable improvement.

| Records | Countries | Cancer-type labels |
| ---: | ---: | ---: |
| 160,000 | 51 | 10 |

## Model evidence

The interactive report examines the fixed country holdout through four views: probability quality, confidence and coverage, country errors and confusion counts. It runs locally in a browser, without external scripts or a server.

Download [the interactive HTML report](docs/model-evidence.html) and open it in a browser, or generate it from the source using the instructions below.

![Probability quality report](docs/screenshots/desktop-calibration.jpg)

<details>
<summary>Confidence thresholds, country comparison and confusion matrix</summary>

![Confidence thresholds and coverage](docs/screenshots/desktop-coverage.jpg)

![Country error comparison](docs/screenshots/desktop-countries.jpg)

![Confusion matrix with diagonal highlights](docs/screenshots/desktop-confusion.jpg)

</details>

![Accuracy differences by held-out country](docs/country-reliability.svg)

### How the models were evaluated

Logistic regression and histogram gradient boosting are compared with a majority-class baseline using both a stratified random split and a country-held-out split. The second experiment contains 125,608 training records and 34,392 test records from 11 unseen countries.

Country identifiers, incidence, mortality, prevalence and treatment coverage are excluded from the features. The last four fields may encode information available only after identification of disease. Preprocessing is fitted on training data alone; unexpected fields are rejected, and every partition must contain every class.

| Split | Model | Accuracy | Balanced accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| Random | Prior baseline | 10.11% | 10.00% | 0.0184 |
| Random | Logistic regression | 10.34% | 10.31% | 0.1006 |
| Random | Histogram gradient boosting | 10.14% | 10.11% | 0.0928 |
| Country holdout | Prior baseline | 9.85% | 10.00% | 0.0179 |
| Country holdout | Logistic regression | 10.09% | 10.09% | 0.0976 |
| Country holdout | Histogram gradient boosting | 9.82% | 9.79% | 0.0931 |

### Does performance hold across different countries?

Five repetitions each exclude 11 countries. Logistic regression exceeds the baseline in only two splits, with a mean difference of -0.031 percentage points.

| Seed | Prior baseline | Logistic regression | Difference (pp) |
| ---: | ---: | ---: | ---: |
| 13 | 9.94% | 9.63% | -0.310 |
| 42 | 9.85% | 10.09% | +0.244 |
| 73 | 9.79% | 9.74% | -0.041 |
| 101 | 10.05% | 10.08% | +0.023 |
| 211 | 9.95% | 9.88% | -0.072 |

The country partitions overlap across repetitions, so these differences are descriptive rather than independent estimates or confidence intervals.

### Are the probabilities any better?

On the fixed country holdout, logistic regression has slightly higher accuracy but worse log loss, Brier score and top-label calibration error than the baseline.

| Model | Accuracy | Log loss | Brier score | Calibration error |
| --- | ---: | ---: | ---: | ---: |
| Prior baseline | 9.85% | 2.3026 | 0.9000 | 0.29% |
| Logistic regression | 10.09% | 2.3035 | 0.9002 | 0.65% |

At 12% confidence, logistic regression retains only two predictions; neither is correct. At 15%, both models retain none. The features do not demonstrate useful discrimination or a reliable confidence-based classification rule.

## Run locally

With Python 3.11:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python classify.py
python sensitivity.py
python reliability.py
python reliability_report.py
```

Open `results/reliability.html` in a browser. The JSON reports contain the underlying evaluation results. The GitHub Actions workflows run the analytical tests and generate the browser report and screenshots.

## Dataset and scope

The supplied file, `Datasets/global_cancer_predictions.csv`, contains country names, age groups, recorded risk factors and population-level measures. Its collection method, origin and licence remain unverified. There are no exact duplicate rows and no date or future-outcome field. This is a study of recorded labels, not individual risk estimation, diagnosis or forecasting.
