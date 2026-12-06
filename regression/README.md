# Customer Spending Regression

**Author:** Leen Alqahtani · Tuwaiq Bootcamp

## Problem
How much will a customer spend in October 2026?

## Data
Two bootcamp CSVs are included in `data/`. Customer Profiles contains one row per customer. Transactions contains purchase amounts, dates, and statuses. The notebook joins the inputs by customer ID. June–September 2026 supplies the behavioral features. October 2026 defines the target `october_net_spend`.

## Method
The notebook covers EDA, date parsing, order validation, feature engineering, fold-local preprocessing, and hyperparameter tuning. All supervised candidates share five-fold CV and one untouched 20% customer holdout. Model selection uses CV RMSE.

## Evaluation
```text
                                CV RMSE       MAE      RMSE      R²
Model
Support Vector Regressor       391.8847  172.1896  241.3209  0.4811
Linear Regression              410.4039  198.7154  265.4053  0.3724
Gradient Boosting Regressor    417.8745  203.4432  260.8864  0.3936
Random Forest Regressor        426.4223  201.9820  271.1569  0.3449
K-Nearest Neighbors Regressor  427.1621  217.1929  276.8099  0.3173
Decision Tree Regressor        442.6862  210.4034  280.4029  0.2995
Baseline                       466.7640  279.2486  343.1857 -0.0493
```

## Conclusion
**Selected model:** Support Vector Regressor. It achieved the lowest mean CV RMSE (391.8847 versus 410.4039 for Linear Regression), so it performed better on the training folds under the primary metric. On the holdout, its RMSE was 241.3209 versus 343.1857 for the baseline. The strongest holdout RMSE among supervised candidates belonged to Support Vector Regressor. The CV result determines model selection. These estimates cover one target month, so performance over future months remains unmeasured.

SVR's kernel can represent nonlinear relationships among historical spending, recency and customer behavior. Its epsilon-insensitive loss may also reduce sensitivity to small target deviations. These properties are plausible explanations for the lower CV RMSE, but the experiment does not isolate their individual effects.

## Run locally
1. Install dependencies with `python -m pip install -r requirements.txt`.
2. Start Jupyter from the repository root with `jupyter lab`.
3. Open `Customer_Spending_Regression.ipynb` and choose **Run All**.
