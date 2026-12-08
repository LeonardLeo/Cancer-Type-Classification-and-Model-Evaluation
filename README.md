# Cancer Type Classification and Model Evaluation

The dataset contains cancer-type labels alongside country, age group, recorded risk factors and population-level measures. This project examines how well classification models can distinguish the recorded cancer types and whether performance changes when entire countries are left out of training.

There is no date or future-outcome column in the supplied CSV. The task is therefore classification of existing labels, not a forecast of future cancer incidence.

## Experimental design

The majority-class baseline, logistic regression and histogram gradient boosting are compared using a stratified random split and a separate country-held-out split. Country identifiers and incidence, mortality, prevalence and treatment coverage are excluded from the predictors. Those variables may encode information that would not be available before diagnosis. Excluding them does not establish that the remaining features are clinically appropriate.

The feature schema is explicit: unexpected columns are rejected rather than silently becoming predictors. Every evaluated partition must contain all ten labels. Preprocessing is fitted on the training data only. Accuracy, balanced accuracy, macro F1 and confusion matrices are recorded for each model and split.

## Running the analysis

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python classify.py
```

The script reads `Datasets/global_cancer_predictions.csv` and writes `results/classification.json`. The data source, collection method and licence have not been established. The results should not be treated as evidence of clinical utility or individual cancer risk.

## Results on the supplied dataset

The complete CSV contains 160,000 records across 51 recorded country names and ten nearly balanced cancer-type labels. There are no exact duplicate rows.

| Split | Model | Accuracy | Balanced accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| Random | Prior baseline | 10.11% | 10.00% | 0.0184 |
| Random | Logistic regression | 10.34% | 10.31% | 0.1006 |
| Random | Histogram gradient boosting | 10.14% | 10.11% | 0.0928 |
| Country-held-out | Prior baseline | 9.85% | 10.00% | 0.0179 |
| Country-held-out | Logistic regression | 10.09% | 10.09% | 0.0976 |
| Country-held-out | Histogram gradient boosting | 9.82% | 9.79% | 0.0931 |

The country-held-out experiment uses 125,608 training rows and 34,392 test rows, with no countries shared across the two partitions. The trained models perform close to the ten-class baseline in both experiments. The macro F1 improvement over the prior baseline reflects predictions across multiple classes; it does not establish useful predictive accuracy.

### Repeated country holdouts

Each of five splits holds out 11 countries. The logistic model's accuracy varies from 9.63% to 10.09%.

| Seed | Prior baseline | Logistic regression | Difference (percentage points) |
| ---: | ---: | ---: | ---: |
| 13 | 9.94% | 9.63% | -0.310 |
| 42 | 9.85% | 10.09% | +0.244 |
| 73 | 9.79% | 9.74% | -0.041 |
| 101 | 10.05% | 10.08% | +0.023 |
| 211 | 9.95% | 9.88% | -0.072 |

The mean difference is -0.031 percentage points. Logistic regression beats the prior baseline in two of five splits, with very small differences in either direction. The available predictors do not demonstrate reliable improvement over this baseline. Overlapping repetitions are not independent experiments; the observed range is not a confidence interval.

![Observed classification accuracies on five held-out-country splits](docs/country-sensitivity.svg)

```bash
python sensitivity.py
python visualise.py
python visualise_sensitivity.py --check docs/country-sensitivity.svg
```

The workflow regenerates the published sensitivity chart and checks it against the checked-in SVG. The full-data results are available in the [classification workflow](https://github.com/LeonardLeo/Cancer-Type-Classification-and-Model-Evaluation/actions/runs/47664302707). The results do not establish a clinically useful classification model, and the CSV's provenance remains unverified.

## Probability quality and error analysis

Accuracy alone cannot show whether the model's assigned probabilities are useful. The reliability analysis compares logistic regression with the training-set class prior on the same fixed country holdout. It records multiclass log loss, Brier score, top-label calibration error, coverage at eight confidence thresholds and accuracy by held-out country.

The report provides four views: probability quality, confidence and coverage, country errors and confusion counts. Country results can be sorted by sample size or the difference in accuracy against the baseline. The confusion matrix can be switched between the two models. All figures are calculated from held-out observations; no threshold is chosen as a clinical decision rule.

```bash
python reliability.py
python reliability_report.py
```

Open `results/reliability.html` in a browser. The report is generated locally from aggregate evaluation results and does not require a server or external scripts.

On the fixed 34,392-record holdout, logistic regression is slightly more accurate than the prior baseline but its log loss and Brier score are worse.

| Model | Accuracy | Log loss | Brier score | Calibration error |
| --- | ---: | ---: | ---: | ---: |
| Prior baseline | 9.85% | 2.3026 | 0.9000 | 0.29% |
| Logistic regression | 10.09% | 2.3035 | 0.9002 | 0.65% |

At a confidence threshold of 12%, logistic regression retains just two predictions; neither is correct. At 15%, neither model retains any predictions. These results do not establish a useful confidence-based classification rule.

![Accuracy difference between logistic regression and the prior baseline in eleven held-out countries](docs/country-reliability.svg)

The figure and probability scores use the full-data [reliability workflow](https://github.com/LeonardLeo/Cancer-Type-Classification-and-Model-Evaluation/actions/runs/47969683964).
