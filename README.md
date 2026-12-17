# Diabetes Classification using Scikit-learn, Git and DVC

Predicting diabetes (binary classification) from a synthetic dataset of 5,000 records
with 15 features. Target: `diabetes` (1 = 3,230 records, 0 = 1,770). There are no
missing values or duplicate rows.

## Project structure

```
data/raw/      original dataset (DVC)
data/split/    80/20 stratified split (DVC)
data/scaled/   Min-Max scaled train and test sets (DVC)
data/smote/    SMOTE-balanced training set (DVC)
models/        scaler and three trained models (DVC)
src/           preprocess.py, train.py
reports/       results.csv
```

## How to run

Tested with Python 3.13.

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
dvc pull
python src/preprocess.py
python src/train.py
```

The DVC remote is a local folder, so `dvc pull` works only on the author's machine.
On another machine, place `diabetes.csv` in `data/raw/`, skip `dvc pull` and run the two scripts.

## Preprocessing

1. **Split:** 80% training and 20% testing, stratified on the target (`random_state=42`).
2. **Scaling:** `MinMaxScaler` fitted on the training set only, then applied to both sets, to avoid data leakage.
3. **Balancing:** SMOTE applied to the training set only.

| Set | Class 0 | Class 1 |
|---|---|---|
| Train before SMOTE | 1416 | 2584 |
| Train after SMOTE | 2584 | 2584 |
| Test | 354 | 646 |

The test set keeps its original rows and class balance. It is only scaled.

## Models and results

All models are trained on the SMOTE-balanced training set and evaluated on the test set.

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic Regression | 0.9600 | 0.9856 | 0.9520 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 |
| SVM (RBF kernel) | 0.9580 | 0.9809 | 0.9536 |

Random Forest performed best. Logistic Regression and SVM are very close to each other.

## Limitations

- **The perfect score is a property of this synthetic data.** In all 5,000 records,
  `diabetes = 1` exactly when `hba1c > 6.45` or `fasting_glucose > 125.5`. A decision
  tree recovers this rule, so these results should not be read as real-world performance.
- SMOTE can create fractional values in yes/no columns such as `smoker`. `SMOTENC` would avoid this.

## Data and model versioning

Git stores the code and the small `.dvc` pointer files. DVC stores the datasets and models.

The notebook `notebooks/analysis.ipynb` shows the data overview, class balance and model comparison.
