# Customer Spending Classification

**Author:** Leen Alqahtani · Tuwaiq Bootcamp

## Problem
Will a customer spend at least SAR 250 in October 2026?

## Data
Two bootcamp CSVs are included in `data/`. Customer Profiles contains one row per customer. Transactions contains purchase amounts, dates, and statuses. The notebook joins the inputs by customer ID. June–September 2026 supplies the behavioral features. October 2026 defines the target `high_spender_next_month`.

## Method
The notebook covers EDA, date parsing, order validation, feature engineering, fold-local preprocessing, and hyperparameter tuning. All supervised candidates share five-fold CV and one untouched 20% customer holdout. Model selection uses CV F1.

## Evaluation
```text
                                 CV F1  Accuracy  Precision  Recall      F1  ROC-AUC
Model
Random Forest Classifier        0.6498    0.6310     0.6190  0.6341  0.6265   0.7482
Gradient Boosting Classifier    0.6415    0.6071     0.6000  0.5854  0.5926   0.7110
Decision Tree Classifier        0.6379    0.6310     0.5893  0.8049  0.6804   0.6509
Support Vector Classifier       0.5990    0.6667     0.6970  0.5610  0.6216   0.7379
Logistic Regression             0.5891    0.6310     0.6389  0.5610  0.5974   0.7107
K-Nearest Neighbors Classifier  0.5795    0.6190     0.6452  0.4878  0.5556   0.6560
Gaussian Naive Bayes            0.5663    0.6429     0.6774  0.5122  0.5833   0.7062
Baseline                        0.0000    0.5119     0.0000  0.0000  0.0000   0.5000
```

## Conclusion
**Selected model:** Random Forest Classifier. It achieved the highest mean CV F1 (0.6498 versus 0.6415 for Gradient Boosting Classifier), so it performed better on the training folds under the primary metric. On the holdout, its F1 was 0.6265 versus 0.0000 for the baseline. The strongest holdout F1 among supervised candidates belonged to Decision Tree Classifier. The CV result determines model selection. These estimates cover one target month, so performance over future months remains unmeasured.

Random Forest averages predictions across many trees, which can reduce sensitivity to individual splits and capture interactions among spending and activity features. This may explain its higher mean CV F1. The small CV margin and the stronger holdout F1 from a single tree make the ranking provisional.

## Run locally
1. Install dependencies with `python -m pip install -r requirements.txt`.
2. Start Jupyter from the repository root with `jupyter lab`.
3. Open `Customer_Spending_Classification.ipynb` and choose **Run All**.
