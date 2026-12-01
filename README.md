# Telecom Customer Churn Prediction

Predicts which telecom customers will cancel their service, so a retention team can contact them first. It uses 10 account and usage features for **3,333 customers**.

**Result:** the tuned **Random Forest catches 67% of churners with 72% precision** (F1 = 0.70, ROC-AUC = 0.86, PR-AUC = 0.72). A model that always predicts "no churn" catches none.

## Why accuracy alone is misleading here

Only **14.5%** of customers churn, so a model that always answers "no churn" already scores **85.5% accuracy** while finding zero churners.

My first internship attempt used 4 features and reported accuracy only. It scored 84.6–85.6%, which is no better than that baseline. This project redoes it properly:

- every model is compared against a **majority-class baseline**
- models are judged on **recall, precision, F1, ROC-AUC and PR-AUC for the churn class**
- **class weights** handle the imbalance
- hyperparameters are tuned with **5-fold stratified cross-validation** (GridSearchCV, scored on PR-AUC)
- the **decision threshold** is chosen from cross-validated predictions on the training set
- the test set is used exactly once, and the final model is picked by **cross-validation score**, not test score

## Results (held-out test set: 667 customers, 97 churners)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Baseline (always "no churn") | 0.855 | 0.000 | 0.000 | 0.000 | 0.500 | 0.145 |
| Logistic Regression | 0.793 | 0.371 | 0.608 | 0.461 | 0.811 | 0.415 |
| **Random Forest** ✅ | **0.915** | **0.722** | **0.670** | **0.695** | **0.862** | 0.719 |
| Gradient Boosting | 0.894 | 0.623 | 0.680 | 0.650 | 0.852 | 0.733 |

*Precision, recall and F1 are for the churn class. Random Forest was selected because it had the best cross-validated PR-AUC (0.80).*

![ROC and precision-recall curves](results/roc_pr_curves.png)

The tree-based models clearly beat Logistic Regression. Churn depends on non-linear effects, such as risk jumping sharply after a certain number of service calls, which a linear model can't capture.

| Confusion matrix (Random Forest) | What drives churn |
|---|---|
| ![Confusion matrix](results/confusion_matrix.png) | ![Feature importance](results/feature_importance.png) |

## Business insights

- **Customer service calls are the strongest warning sign.** Customers with 0–3 calls churn at about 11%; with 4 or more calls, the rate jumps to **52%**. A 4th support call is a good trigger for a retention offer.
- **Monthly charge, contract renewal status and daytime minutes** come next. Heavy daytime users on high bills who haven't renewed are the highest-risk group.
- **Account age and number of daytime calls** have almost no predictive value.

![EDA](results/eda.png)

## Run it

```bash
pip install -r requirements.txt
python churn_analysis.py
```

All charts and tables are written to `results/`.

## Project structure

```
├── churn_analysis.py   # full pipeline: EDA → tuning → threshold selection → evaluation → charts
├── telecom_churn.csv   # 3,333 customers, 10 features + Churn label
├── requirements.txt
└── results/            # model_comparison.csv, feature_importance.csv and all charts
```

## Tech stack

Python · scikit-learn · Pandas · NumPy · Matplotlib

---
**Author:** [Aaqib Faiyad](https://www.linkedin.com/in/aaqib-faiyad-09853126a/) · built on work from my AI/ML internship at RISS Technologies
