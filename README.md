# Temporal validation of depression screening models in NHANES

Code and results for *Explainable Machine Learning for Depression Screening: Temporal Validation and Recalibration Across Pre- and Post-Pandemic NHANES Cycles* by Nikhil E. Karale and Vijay S. Gulhane.

The study develops logistic regression, random forest, XGBoost and TabNet models on NHANES 2013–2018 and tests them on August 2021–August 2023. The outcome is a PHQ-9 score of 10 or more.

**The models are for research only. They must not be used to screen or diagnose anyone.**

## Main results

| Model | AUROC 2013–2018 | AUROC 2021–2023 | Observed/expected 2021–2023 |
| --- | --- | --- | --- |
| Logistic regression | 0.819 | 0.739 | 1.83 |
| Random forest | 0.801 | 0.740 | 1.72 |
| XGBoost | 0.817 | 0.753 | 1.77 |
| TabNet | 0.783 | 0.718 | 1.69 |

## Contents

| Path | What it holds |
| --- | --- |
| `depression_screening_nhanes.ipynb` | Full analysis; downloads the data itself |
| `main_results/` | Tables, predictions, tuning log, run settings |
| `figures/`, `make_figures.py` | Published figures and the script that draws them |
| `activity_sensitivity_results/` | Analysis without the two activity predictors, and related checks |
| `requirements.txt` | Package versions of the published run |

## How to run

1. Open the notebook in [Google Colab](https://colab.research.google.com).
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Choose **Runtime > Run all**.

## Data

The notebook downloads public, de-identified files from the [National Center for Health Statistics](https://wwwn.cdc.gov/nchs/nhanes/). No raw data are stored here.

## Notes

- The speed-test cell (13) was corrected after the main run stopped there. This affects only `table_speed.csv`.
- The sensitivity analysis (cell 14) was added after the main results were seen.
- Results may differ in the last decimal places on other hardware or package versions, mainly for TabNet.

## Licence

MIT, see `LICENSE`. NHANES data are subject to the NCHS data use terms.
