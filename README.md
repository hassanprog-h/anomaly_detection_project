# Credit Card Fraud Detection using Machine Learning

Detecting fraudulent credit card transactions using ensemble learning methods on highly imbalanced data (0.17% fraud rate). The final model — a tuned Random Forest — achieves **88% recall** and **87% precision**, catching the vast majority of fraud while keeping false alarms low.

---

## Project Overview

Credit card fraud is a major challenge for financial institutions. This project builds and compares multiple machine learning models to automatically detect fraudulent transactions from a dataset of 284,807 European cardholder transactions (September 2013). The dataset is heavily imbalanced, with only 492 frauds (0.17%), making this a realistic and challenging classification problem.

**Dataset:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

---

## Key Results

| Model | Threshold | Precision | Recall | F1-Score |
|-------|-----------|-----------|--------|----------|
| Logistic Regression | 0.5 | 0.05 | 0.92 | 0.10 |
| **Random Forest (tuned)** | **0.4** | **0.87** | **0.88** | **0.87** |
| XGBoost | 0.9 | 0.91 | 0.83 | 0.87 |

**Final recommendation:** Random Forest with threshold 0.4. Both Random Forest and XGBoost achieve the same F1-score (0.87), but Random Forest has higher recall (88% vs 83%). In fraud detection, recall is the priority — a missed fraud means real money lost, while a false alarm only triggers a quick verification.

---

## Project Structure

```
anomaly_detection_project/
├── notebooks/
│   ├── 01_data_exploration.ipynb      # Data inspection, class imbalance, distributions, correlations
│   ├── 02_feature_engineering.ipynb    # Feature creation, scaling, train/test split, SMOTE
│   ├── 03_model_building.ipynb        # Logistic Regression & Random Forest baselines
│   ├── 04_model_optimization.ipynb    # Threshold tuning, cross-validation, hyperparameter search
│   └── 05_advanced_model.ipynb        # XGBoost, final comparison, feature importance
├── data/
│   └── creditcard.csv                 # Not included — download from Kaggle (see link above)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Methodology

1. **Data Exploration** — Inspected 284,807 transactions across 31 features. Identified severe class imbalance (99.83% normal, 0.17% fraud) and discovered that fraudulent transactions tend to use smaller amounts and peak around 3 AM.

2. **Feature Engineering** — Transformed raw Time (seconds) into Hour of the day to capture behavioral patterns. Applied log transformation to Amount to reduce skewness. Dropped the original Time and Amount columns to avoid redundancy.

3. **Preprocessing** — Split data into 80/20 train/test with stratification to preserve the fraud ratio. Applied StandardScaler (fit on training data only to prevent data leakage). Used SMOTE oversampling on training data to balance classes.

4. **Model Building** — Trained Logistic Regression (baseline) and Random Forest. Evaluated using confusion matrix, precision, recall, and F1-score instead of accuracy (which is misleading on imbalanced data).

5. **Model Optimization** — Tuned the decision threshold to control the precision-recall tradeoff. Validated with 5-fold cross-validation (mean F1 = 0.82 ± 0.06). Performed hyperparameter search with GridSearchCV.

6. **Advanced Modeling** — Trained XGBoost and compared with tuned Random Forest. Analyzed feature importance — V14, V10, and V4 are the top fraud indicators.

---

## Key Findings

- **Class imbalance matters:** A naive model predicting "not fraud" for everything achieves 99.83% accuracy but catches zero fraud. Precision, recall, and F1-score are the right metrics for this problem.

- **Fraud patterns:** Fraudulent transactions tend to be smaller amounts (median €9.25 vs €22.00 for normal) and peak around 3 AM when cardholders are asleep.

- **Threshold tuning > algorithm choice:** Adjusting the decision threshold from 0.5 to 0.4 on Random Forest improved results more than switching to XGBoost. Simple optimizations often beat complex algorithms.

- **Feature importance:** V14 is by far the most important feature (0.197 importance), followed by V10 and V4. These largely overlap with the features most correlated with fraud found during data exploration, though Random Forest also identified non-linear patterns (V10) missed by correlation analysis.

- **ROC AUC ≈ 0.97:** The model has near-perfect ability to distinguish fraud from normal transactions. The remaining challenge is choosing the right threshold for the specific business context.

---

## Setup & Reproduction

### Prerequisites
- Python 3.10+
- conda (recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/hassanprog-h/anomaly_detection_project.git
cd anomaly_detection_project

# Create and activate the environment
conda create -n anomaly_detection python=3.10 -y
conda activate anomaly_detection

# Install dependencies
pip install -r requirements.txt

# Download the dataset from Kaggle and place it in data/
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

# Launch Jupyter
python -m jupyter notebook
```

### Run the notebooks in order (01 → 05)

---

## Technologies Used

- **Python** 3.10
- **pandas** & **NumPy** — data manipulation
- **matplotlib** & **seaborn** — visualization
- **scikit-learn** — preprocessing, model training, evaluation
- **XGBoost** — gradient boosting classifier
- **imbalanced-learn** — SMOTE oversampling

---

## Author

El Hassan Lyoussi — Anomaly Detection Portfolio Project, February 2026
