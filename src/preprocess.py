from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

SEED = 42
TARGET = "diabetes"
OUT = Path("data")


def save(X, y, folder, name):
    path = OUT / folder
    path.mkdir(parents=True, exist_ok=True)
    X.assign(**{TARGET: y}).to_csv(path / f"{name}.csv", index=False)


df = pd.read_csv("data/raw/diabetes.csv")
X, y = df.drop(columns=TARGET), df[TARGET]

# 1. Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)
save(X_train, y_train, "split", "train")
save(X_test, y_test, "split", "test")

# 2. Min-Max scaling, fitted on the training set only (avoids data leakage)
scaler = MinMaxScaler()
X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
save(X_train_s, y_train, "scaled", "train")
save(X_test_s, y_test, "scaled", "test")
Path("models").mkdir(exist_ok=True)
joblib.dump(scaler, "models/scaler.joblib")

# 3. SMOTE on the training set only
X_bal, y_bal = SMOTE(random_state=SEED).fit_resample(X_train_s, y_train)
save(X_bal, y_bal, "smote", "train")

print("Train before SMOTE:", y_train.value_counts().to_dict())
print("Train after SMOTE: ", y_bal.value_counts().to_dict())
print("Test (untouched):  ", y_test.value_counts().to_dict())
