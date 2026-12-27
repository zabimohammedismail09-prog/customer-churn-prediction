# Customer Churn Prediction

Predicts whether a telecom customer is likely to leave, so the company can act before losing them.

**Live demo:** https://customer-churn-prediction-kkmeegkehknzhpookvowff.streamlit.app

## Dataset
Telecom customer churn data from Kaggle: 7,043 customers and 21 columns. Target: `Churn`.

## Approach
1. Cleaned the data (converted `TotalCharges` to numbers, dropped `customerID`)
2. Explored churn patterns with charts
3. One-hot encoded text columns, 80/20 stratified split
4. Compared Logistic Regression, Random Forest and Gradient Boosting with 5-fold cross-validation
5. Lowered the decision threshold to 0.3 to catch more churners

## Results
Best model: Gradient Boosting (ROC-AUC 0.842)

| Test set | Threshold 0.5 | Threshold 0.3 |
|---|---|---|
| Recall (churners) | 0.51 | 0.75 |
| Precision (churners) | 0.66 | 0.53 |
| F1 (churners) | 0.57 | 0.62 |
| Accuracy | 0.80 | 0.76 |

## Key findings
- Month-to-month customers leave more often than those on longer contracts
- Newer customers are more likely to leave
- Customers who left tend to have higher monthly charges

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Tech stack
Python, pandas, seaborn, scikit-learn, Streamlit
