# StreamLoop churn tuning report

## Goal and metric
Missed churners are more costly to StreamLoop than unnecessary retention outreach. The primary selection metric is therefore **recall** for the churn class, rather than default accuracy. Precision, F1, average precision and ROC AUC are shown for context; increased recall does produce more false-positive outreach.

## Data and leakage controls
Source: IBM Telco Customer Churn public CSV, used as a proxy for the fictional StreamLoop case. The 7,043-row dataset contains 1,869 churners (26.5%). `customerID` was dropped; `Churn` was mapped Yes/No to 1/0; 11 blank `TotalCharges` values were interpreted as missing. Median/mode imputation and one-hot encoding are fitted only within the scikit-learn Pipeline. A single stratified 80/20 split (random_state=42) was made before model fitting. Baseline and final test evaluations are the only two accesses to the held-out test set; both hyperparameter searches used training data only.

## Results
| Test-set metric | Default RandomForest baseline | Tuned RandomForest |
|---|---:|---:|
| Recall | 0.4759 | 0.7807 |
| Precision | 0.6096 | 0.5309 |
| F1 | 0.5345 | 0.6320 |
| Average precision | 0.6027 | 0.6459 |
| ROC AUC | 0.8166 | 0.8439 |
| Confusion matrix (TN, FP, FN, TP) | (921, 114, 196, 178) | (777, 258, 82, 292) |

The tuned model detects 114 more churners in this held-out test split (false negatives fall from 196 to 82), at the cost of 144 additional false-positive retention contacts (114 to 258). This is aligned with the stated asymmetric cost, but the outreach budget and per-contact economics should be reviewed before deployment.

## Search and final configuration
A `RandomizedSearchCV` explored 18 combinations across tree count, depth, split/leaf sizes, feature subsampling and class weighting using five-fold stratified CV, `n_jobs=-1`, and recall scoring. The best random candidate reached mean CV recall **0.7853** (std **0.0277**). Its neighborhood was refined with `GridSearchCV`, again on training data only. The selected configuration is:

- `n_estimators=100`
- `max_depth=5`
- `min_samples_split=13`
- `min_samples_leaf=2`
- `max_features=0.8`
- `class_weight="balanced_subsample"`

The selected GridSearch candidate reached mean CV recall **0.7886**, with fold standard deviation **0.0270**. Other top grid candidates had nearly identical mean recalls (approximately 0.7880–0.7886) and fold standard deviations around 0.0245–0.0294. We prioritize the highest mean recall because missing churn is the dominant cost; the observed fold variation is small relative to the gain over the baseline. This is not proof of production stability, and should be revalidated on later cohorts.

`refit=True` was left at its default; GridSearchCV refit the winner on all training data. The test set was then used once for the final tuned evaluation. No manual post-search fit was performed.

## Reproducibility
- Executed notebook: `notebooks/churn_tuning.ipynb`
- Search implementation: `src/tuning.py`
- Dataset snapshot: `data/raw/streamloop_churn.csv`
- Random seed: 42; 5-fold stratified CV
- Dependency versions: `requirements.txt`
