# Customer Segmentation and Loan Classification

Assignment 1 for **IT734A Data Mining**. Two tasks in Python:

1. **Clustering**: segment 200 mall customers into groups for targeted marketing.
2. **Classification**: predict whether a loan will be repaid (`PAIDOFF`) or sent to debt collection (`COLLECTION`).

## Repository structure

```
.
├── data/
│   ├── mall_customers_dataset.csv
│   └── loan_train.csv
├── notebooks/
│   ├── DM26-Clustering-Mohammad-Khizar-Imran.ipynb
│   └── DM26-Classification-Mohammad-Khizar-Imran.ipynb
├── requirements.txt
└── README.md
```

## Task 1: Clustering (mall customers)

- **EDA:** summary statistics, histograms, box plots, pair plot, IQR outlier check.
- **Features:** Annual Income and Spending Score, scaled with `StandardScaler`.
- **Algorithms:** K-means, Agglomerative (Ward), DBSCAN and Gaussian Mixture.
  Parameters chosen with the elbow method, silhouette scores, a dendrogram, a k-distance plot and BIC.
- **Evaluation:** Silhouette, Davies-Bouldin and Calinski-Harabasz in one comparison table.

| Model | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ |
|---|---|---|---|
| K-means | 0.555 | 0.572 | 248.6 |
| Hierarchical | 0.554 | 0.578 | 244.4 |
| DBSCAN* | 0.511 | 0.553 | 212.1 |
| GMM | 0.554 | 0.576 | 244.9 |

\*DBSCAN scored on 184 customers (16 labelled as noise).

**Result:** K-means with 5 clusters was chosen. The 5 segments (e.g. high income / high spending,
high income / low spending) are profiled with a marketing strategy for each.

## Task 2: Classification (loans)

- **Preprocessing:** dropped index columns, converted dates, engineered `starting_day_of_loan`
  and a `weekend` flag, merged rare education categories, encoded categoricals, checked
  missing values, duplicates, outliers and class balance (75% PAIDOFF / 25% COLLECTION).
- **Split:** stratified 80/20 train/test split, `StandardScaler` inside a scikit-learn `Pipeline`,
  oversampling of the minority class on the training data only.
- **Models:** Logistic Regression, k-NN, Decision Tree and SVM, compared with a
  majority-class baseline (confusion matrices, accuracy, precision, recall, F1).
- **Tuning:** `GridSearchCV` with stratified 5-fold cross-validation, scored on **recall**
  (a missed bad loan costs the bank more than a false alarm).

**Final model:** tuned Logistic Regression (`C = 0.01`), chosen for its recall and its explainability.

| Test set (70 loans) | Accuracy | Precision (COLLECTION) | Recall (COLLECTION) | F1 (COLLECTION) |
|---|---|---|---|---|
| Baseline (always PAIDOFF) | 0.757 | 0.000 | 0.000 | 0.000 |
| Tuned Logistic Regression | 0.700 | 0.447 | 1.000 | 0.618 |

The notebook also discusses how a bank could use the model and the risks of using
gender and age in lending decisions.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Open the notebooks in `notebooks/` and run all cells. Data is loaded with relative paths
(`../data/...`) and all randomness uses `random_state=42`, so results are reproducible.

## Tools

Python, NumPy, pandas, scikit-learn, Matplotlib, Seaborn, Plotly, Jupyter.
