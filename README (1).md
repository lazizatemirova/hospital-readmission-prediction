# Predicting 30-Day Hospital Readmission of Diabetic Patients

End-to-end data science project on a real-world clinical dataset: cleaning, exploratory analysis, feature engineering, model comparison with leakage-free validation, evaluation and interpretation.

**Author:** Laziza Temirova

## Problem
Early hospital readmissions are costly and often preventable. Given information available at discharge, can we rank diabetic patients by their risk of being readmitted within 30 days, so that follow-up care can focus on the highest-risk patients?

## Data
UCI Machine Learning Repository, *Diabetes 130-US hospitals for years 1999-2008* (~100,000 hospital encounters, 50 features: demographics, admission details, lab/medication information, diagnoses, prior visits).
Target: `readmitted == "<30"` (binary, ~11% positive, strongly imbalanced).

## Approach
1. **Cleaning:** missing values (`?`), removal of encounters that cannot lead to readmission (death / hospice), dropping an almost-empty column (`weight`), identifier handling.
2. **EDA:** class imbalance, readmission rate by age, prior hospitalisations, length of stay, lab results.
3. **Feature engineering:** age midpoints, ICD-9 diagnosis grouping, total prior visits, number of medications used / changed.
4. **Validation without leakage:** encounters of the same patient are highly correlated, so I split and cross-validate **by patient** (`GroupShuffleSplit`, `GroupKFold`).
5. **Models:** majority-class baseline, logistic regression, random forest, gradient boosting (class-weighted).
6. **Metrics:** ROC-AUC and PR-AUC (accuracy is misleading at ~89% negatives), plus recall / precision at a threshold chosen on out-of-fold training predictions only.
7. **Interpretation:** permutation importance, performance across age / gender / race subgroups, "follow up with the top k%" lift table.

## Results
Patient-grouped 3-fold cross-validation on the training set (80% of patients):

| Model | CV ROC-AUC | CV PR-AUC |
|---|---|---|
| Baseline (most frequent) | 0.500 | 0.114 |
| Logistic Regression | 0.662 | 0.213 |
| Random Forest | 0.669 | 0.212 |
| Gradient Boosting | **0.670** | **0.223** |

**Held-out test set (best model, gradient boosting):** ROC-AUC = **0.673**, PR-AUC = **0.230** (random baseline 0.112, i.e. about 2x better).

**Practical view:** following up with the 10% highest-risk patients reaches about 25% of all 30-day readmissions (2.5x lift); the top 20% reaches about 40%.

**Most important features:** discharge disposition (where the patient goes after the stay) and the number of previous inpatient visits.

**Subgroups:** performance is lower for older patients (ROC-AUC 0.63 for 80+ vs 0.78 for under 40).


## Limitations
Data from 1999-2008 US hospitals; readmissions elsewhere are not observed; social and behavioural factors are missing; fairness across subgroups only checked superficially.

## How to run
**Google Colab (recommended):** upload `readmission_prediction.ipynb`, run all cells. The data is downloaded automatically with `ucimlrepo`.
**Locally:**
```bash
pip install pandas numpy scikit-learn matplotlib seaborn ucimlrepo jupyter
jupyter notebook readmission_prediction.ipynb
```
If automatic download fails, put `diabetic_data.csv` (from UCI or Kaggle) next to the notebook; it is used first when present.

## Repository structure
```
readmission_prediction.ipynb   # full analysis
README.md
```
