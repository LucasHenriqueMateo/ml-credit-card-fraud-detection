# Credit Card Fraud Detection — Unbalanced Classes

Binary classification project to detect fraudulent credit card transactions in a severely imbalanced dataset (0.172% fraud rate), applying SMOTE oversampling and comparing five ML/DL models.

---

## Key Results

| Model | Accuracy (%) | Precision — Fraud | Recall — Fraud | F1 — Fraud | AUC-ROC (%) |
|---|---|---|---|---|---|
| **XGBoost** | **99.92** | 0.69 | 0.87 | **0.77** | **98.76** |
| Deep Learning | 99.69 | 0.30 | 0.90 | 0.44 | 98.10 |
| Logistic Regression | 91.41 | 0.02 | **0.92** | 0.03 | 94.51 |
| **Random Forest** | 99.90 | **0.82** | 0.88 | **0.85** | 93.73 |
| Decision Tree | 99.77 | 0.39 | 0.80 | 0.52 | 89.97 |

| Dataset fact | Value |
|---|---|
| Total transactions | 284,807 |
| Fraudulent transactions | 492 (0.172%) |
| Legitimate transactions | 284,315 (99.83%) |
| Features | 30 (V1–V28 PCA + Amount + Time) |
| Train set (before SMOTE) | 199,364 rows |
| Train set (after SMOTE) | 398,016 rows (balanced 50/50) |
| Test set | 85,443 rows (original distribution) |

### Random Forest — Confusion Matrix (absolute)

|  | Predicted: Normal | Predicted: Fraud |
|---|---|---|
| **Actual: Normal** | 85,281 | 26 |
| **Actual: Fraud** | 17 | 119 |

### XGBoost — Confusion Matrix (absolute)

|  | Predicted: Normal | Predicted: Fraud |
|---|---|---|
| **Actual: Normal** | 85,255 | 52 |
| **Actual: Fraud** | 18 | 118 |

---

## Highlights

- **Random Forest delivers the best fraud-specific F1 (0.85):** with only 17 missed frauds and 26 false alarms out of 85,443 test transactions, it offers the most practical balance for a production fraud system where both false positives (blocking legitimate customers) and false negatives (missed fraud) carry real costs.
- **XGBoost leads on AUC-ROC (98.76%) but has twice the false positives of Random Forest (52 vs 26):** if the priority is ranking fraud probability for human review rather than hard binary decisions, XGBoost is the stronger pick; if the goal is automated blocking, Random Forest causes less friction.
- **SMOTE was essential — without it, models converge to predicting "no fraud" for everything:** before balancing, fraud represented 0.17% of training data; SMOTE expanded this to 199,008 synthetic fraud samples, giving tree-based models enough signal to learn discriminative boundaries.
- **Logistic Regression achieves 92% recall on fraud but near-zero precision (0.02):** it flags nearly every transaction as potentially fraudulent, generating 7,331 false positives — effectively unusable in practice despite high recall, showing that accuracy and recall alone are misleading metrics on unbalanced data.
- **Deep Learning reaches 90% recall but generates 228 false positives**, the highest across all models; its relatively lightweight architecture (1,917 parameters, 5 dense layers) may be insufficient for the complexity of PCA-transformed features and warrants architecture tuning before production use.
- **Accuracy is a meaningless metric here:** Logistic Regression scores only 91.4% accuracy while achieving 92% fraud recall — but the accuracy drop is entirely explained by 7,331 false alarms on normal transactions, not by better fraud detection. AUC-ROC and F1 on the minority class are the only metrics that matter.

---

## Notebook Structure

| Section | Description |
|---|---|
| Import | Library imports including imbalanced-learn, Keras, XGBoost, and scikit-learn |
| EDA | Dataset shape (284,807 × 31); class distribution (99.83% / 0.17%); descriptive statistics showing near-zero means on PCA features; class imbalance highlighted |
| Pre-Processing | `Amount` normalized with StandardScaler; `Time` dropped; 70/30 train-test split; second StandardScaler fitted on train only; SMOTE applied to training set producing 398,016 balanced samples |
| Random Forest | RandomizedSearchCV over 10 hyperparameter configurations (3-fold CV); best params: n\_estimators=200, max\_depth=30, min\_samples\_split=5; evaluation with ROC curve, Precision-Recall curve, confusion matrix, and feature importance |
| Decision Tree | GridSearchCV over criterion × depth × sample split combinations; best model evaluated with ROC curve and confusion matrix |
| XGBoost | Default XGBClassifier with logloss eval metric; trained on SMOTE-balanced data; ROC curve and confusion matrix |
| Logistic Regression | LogisticRegression (max\_iter=1000); trained on balanced data, evaluated on original test distribution; full confusion matrix exposes false positive problem |
| Deep Learning | Sequential network: 5 Dense layers (16→24→Dropout(0.5)→20→24→1), sigmoid output, Adam optimizer, binary crossentropy; EarlyStopping on val\_loss (patience=3); stopped at epoch 5 |
| Conclusion | Side-by-side model comparison table sorted by AUC-ROC; justification for SMOTE and model selection |

---

## Stack

`pandas` · `numpy` · `matplotlib` · `seaborn` · `scikit-learn` · `imbalanced-learn` · `xgboost` · `keras` · `tensorflow`

---

## How to Run

1. Open a new Kaggle notebook and attach the dataset **Credit Card Fraud Detection** by mlg-ulb.
2. Confirm the CSV path is `/kaggle/working/creditcard.csv` after extraction (the notebook handles the unzip automatically).
3. Enable GPU accelerator in Kaggle settings (Notebook → Settings → Accelerator → GPU T4 x2) — required for the Deep Learning section to run in reasonable time.
4. Run all cells in order — all libraries are pre-installed in the Kaggle environment.

---

## Data Source

[https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
