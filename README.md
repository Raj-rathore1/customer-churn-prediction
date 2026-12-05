# Customer Churn Prediction

Predicts whether a telecom customer will leave (churn), so the business can target at-risk customers with retention offers.

- **Dataset:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 21 columns
- **Model:** `RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=20)`
- **Notebook:** [customer_churn_random_forest.ipynb](customer_churn_random_forest.ipynb)

## Steps
- Dropped `customerID`, mapped `Churn` to 1/0
- Converted `TotalCharges` to numeric and filled missing values with the median
- One-hot encoded all categorical features
- Stratified 80/20 train-test split

## Results (test set, 1,409 customers)

| Metric | Value |
|---|---|
| Accuracy | **80.3%** |
| Precision (churn) | 0.67 |
| Recall (churn) | 0.52 |
| F1 (churn) | 0.58 |

The model also outputs a churn probability for a new customer (for example, 29% churn risk).

## How to run

Built on Kaggle; the notebook reads data from `/kaggle/input/...`. Run it on Kaggle with the dataset attached, or download the CSV and change the `pd.read_csv(...)` path.

```bash
pip install pandas numpy scikit-learn jupyter
jupyter notebook
```

**Tech stack:** Python · Pandas · NumPy · scikit-learn

## Author

**Raj Rathore** · AI Engineer | Data Analyst · [LinkedIn](https://www.linkedin.com/in/raj-rathore-b776b1311) · [Kaggle](https://www.kaggle.com/rathor8454123)
