# Cancer Type Classification and Model Evaluation

The dataset contains cancer-type labels alongside country, age group, recorded risk factors and population-level measures. This project examines how well classification models can distinguish the recorded cancer types and whether performance changes when entire countries are left out of training.

There is no date or future-outcome column in the supplied CSV. The task is therefore classification of existing labels, not a forecast of future cancer incidence.

## Experimental design

The majority-class baseline, logistic regression and histogram gradient boosting are compared using a stratified random split and a separate country-held-out split. Country identifiers and incidence, mortality, prevalence and treatment coverage are excluded from the predictors. Those variables may encode information that would not be available before diagnosis. Excluding them does not establish that the remaining features are clinically appropriate.

Preprocessing is fitted on the training data only. Accuracy, balanced accuracy, macro F1 and confusion matrices are recorded for each model and split.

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

A separate sensitivity script repeats the country split using five fixed seeds. This tests whether the observed accuracy difference is sensitive to the choice of held-out countries, without treating overlapping repetitions as independent experiments.

```bash
python sensitivity.py
python visualise.py
```

The full-data results are available in the [classification workflow](https://github.com/LeonardLeo/Cancer-Type-Classification-and-Model-Evaluation/actions/runs/47654785338). The results do not establish a clinically useful classification model, and the CSV's provenance remains unverified.
