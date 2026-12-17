from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.svm import SVC

SEED = 42
TARGET = "diabetes"

train = pd.read_csv("data/smote/train.csv")  # balanced training set
test = pd.read_csv("data/scaled/test.csv")   # original test rows, scaled only
X_train, y_train = train.drop(columns=TARGET), train[TARGET]
X_test, y_test = test.drop(columns=TARGET), test[TARGET]

models = {
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=SEED),
    "random_forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    "svm": SVC(kernel="rbf", random_state=SEED),
}

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)
rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
    })
    joblib.dump(model, f"models/{name}.joblib")

results = pd.DataFrame(rows).round(4)
results.to_csv("reports/results.csv", index=False)
print(results.to_string(index=False))
