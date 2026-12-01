"""
Telecom Customer Churn Prediction
=================================

Predicts which telecom customers will cancel their service (churn) using
10 account and usage features for 3,333 customers.

Only 14.5% of customers churn, so a model that always predicts "no churn"
already scores 85.5% accuracy. This script therefore:
  * reports a majority-class baseline next to every model,
  * judges models by recall, precision, F1, ROC-AUC and PR-AUC on the churn
    class rather than by accuracy alone,
  * handles the class imbalance with class weights,
  * tunes hyperparameters with 5-fold stratified cross-validation,
  * picks a decision threshold from cross-validated predictions on the
    training set only (the test set is used once, at the end).

Run:
    python churn_analysis.py

Outputs go to results/.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
DATA_PATH = "telecom_churn.csv"
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load and inspect the data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
TARGET = "Churn"
FEATURES = [c for c in df.columns if c != TARGET]

print(f"Dataset: {df.shape[0]} customers, {len(FEATURES)} features")
print(f"Missing values: {int(df.isnull().sum().sum())}")
churn_rate = df[TARGET].mean()
print(f"Churn rate: {churn_rate:.1%}  ->  always predicting 'no churn' "
      f"gives {1 - churn_rate:.1%} accuracy\n")

# Churn rate by number of customer-service calls (a key business insight)
calls = df.groupby(df["CustServCalls"].clip(upper=5))[TARGET].mean()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
df[TARGET].value_counts().sort_index().plot.bar(
    ax=axes[0], color=["#4C72B0", "#DD8452"])
axes[0].set_xticklabels(["Stayed (0)", "Churned (1)"], rotation=0)
axes[0].set_title("Class balance")
axes[0].set_ylabel("Customers")
calls.plot.bar(ax=axes[1], color="#DD8452")
axes[1].set_xticklabels([str(i) if i < 5 else "5+" for i in calls.index], rotation=0)
axes[1].set_xlabel("Customer service calls")
axes[1].set_ylabel("Churn rate")
axes[1].set_title("Churn rate by customer service calls")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/eda.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# 2. Train / test split (stratified so both sets keep the 14.5% churn rate)
# ---------------------------------------------------------------------------
X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# ---------------------------------------------------------------------------
# 3. Models (hyperparameters tuned by 5-fold CV on PR-AUC)
# ---------------------------------------------------------------------------
search_spaces = {
    "Logistic Regression": (
        make_pipeline(StandardScaler(),
                      LogisticRegression(class_weight="balanced", max_iter=1000)),
        {"logisticregression__C": [0.01, 0.1, 1, 10]},
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", n_estimators=300,
                               random_state=RANDOM_STATE, n_jobs=-1),
        {"max_depth": [None, 8, 12], "min_samples_leaf": [1, 3, 5]},
    ),
    "Gradient Boosting": (
        HistGradientBoostingClassifier(class_weight="balanced",
                                       random_state=RANDOM_STATE),
        {"learning_rate": [0.05, 0.1], "max_depth": [3, 5, None],
         "max_iter": [200, 400]},
    ),
}

models = {"Baseline (always 'no churn')": DummyClassifier(strategy="most_frequent")}
cv_scores = {}
for name, (estimator, grid) in search_spaces.items():
    search = GridSearchCV(estimator, grid, scoring="average_precision", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"{name}: best CV PR-AUC {search.best_score_:.3f} with {search.best_params_}")
    models[name] = search.best_estimator_
    cv_scores[name] = search.best_score_
print()

# ---------------------------------------------------------------------------
# 4. Choose each model's decision threshold from cross-validated predictions
#    on the training set (maximises F1 on the churn class)
# ---------------------------------------------------------------------------
def best_threshold(model):
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])])


rows, probas, thresholds = [], {}, {}
for name, model in models.items():
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    thr = 0.5 if name.startswith("Baseline") else best_threshold(model)
    pred = (proba >= thr).astype(int)
    probas[name], thresholds[name] = proba, thr
    rows.append({
        "Model": name,
        "Threshold": round(thr, 2),
        "Accuracy": accuracy_score(y_test, pred),
        "Precision (churn)": precision_score(y_test, pred, zero_division=0),
        "Recall (churn)": recall_score(y_test, pred),
        "F1 (churn)": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
        "PR-AUC": average_precision_score(y_test, proba),
    })

results = pd.DataFrame(rows).round(3)
results.to_csv(f"{OUT_DIR}/model_comparison.csv", index=False)
print(f"Test-set results ({len(y_test)} customers, {int(y_test.sum())} churners):")
print(results.to_string(index=False))

# Pick the final model by cross-validation score, so the test set is not used for selection
best_name = max(cv_scores, key=cv_scores.get)
best_model = models[best_name]
print(f"\nBest model (highest CV PR-AUC): {best_name}")

# ---------------------------------------------------------------------------
# 5. Charts: ROC and precision-recall curves, confusion matrix, importance
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for name, proba in probas.items():
    if name.startswith("Baseline"):
        continue
    fpr, tpr, _ = roc_curve(y_test, proba)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, proba):.2f})")
    prec, rec, _ = precision_recall_curve(y_test, proba)
    axes[1].plot(rec, prec, label=f"{name} (AP {average_precision_score(y_test, proba):.2f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
axes[1].axhline(churn_rate, color="k", ls="--", lw=1, label=f"Random guess ({churn_rate:.2f})")
axes[1].set(xlabel="Recall (churners caught)", ylabel="Precision", title="Precision-recall curves")
for ax in axes:
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/roc_pr_curves.png", dpi=150)
plt.close()

best_pred = (probas[best_name] >= thresholds[best_name]).astype(int)
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, best_pred, display_labels=["Stayed", "Churned"], cmap="Blues")
disp.ax_.set_title(f"{best_name}: test-set confusion matrix")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=150)
plt.close()

imp = permutation_importance(best_model, X_test, y_test, scoring="average_precision",
                             n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1)
order = np.argsort(imp.importances_mean)
plt.figure(figsize=(7, 4.5))
plt.barh(np.array(FEATURES)[order], imp.importances_mean[order],
         xerr=imp.importances_std[order], color="#4C72B0")
plt.xlabel("Drop in PR-AUC when the feature is shuffled")
plt.title(f"Permutation feature importance ({best_name})")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/feature_importance.png", dpi=150)
plt.close()

pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean}) \
    .sort_values("importance", ascending=False).round(4) \
    .to_csv(f"{OUT_DIR}/feature_importance.csv", index=False)

print(f"\nCharts and tables saved to {OUT_DIR}/")
