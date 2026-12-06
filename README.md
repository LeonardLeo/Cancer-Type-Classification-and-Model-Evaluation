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
