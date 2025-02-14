# Machine Learning

Lab exercises from the *Machine Learning* course: nine assignments covering unsupervised learning (frequent itemsets, hierarchical and density-based clustering, SVD/PCA), supervised learning (decision trees, SVM, neural networks, regression, gradient boosting) and time series forecasting, plus two semester projects.

## Contents

| # | Exercise | Topic | Data | Key techniques |
|---|----------|-------|------|----------------|
| 1 | [ml01.py](ml01.py) | Frequent itemsets | `data/ml01/itemsets_test.dat` | Support, confidence, frequent pattern mining, association rules |
| 2 | [ml02.py](ml02.py), [ml02.ipynb](ml02.ipynb) | Hierarchical clustering from scratch | `data/ml02/original/` (synthetic 2D sets) | Agglomerative clustering, single/complete linkage, Euclidean/Manhattan/cosine distance, normalization vs. standardization |
| 3 | [ml03.ipynb](ml03.ipynb) | Clustering | `data/ml03/winequality-red.csv` ([UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)) | Scaling, K-Means, elbow method (SSE, silhouette), DBSCAN, spectral clustering, Mahalanobis distance, cluster interpretation |
| 4 | [ml04.ipynb](ml04.ipynb) | Dimensionality reduction | `data/ml04/bars*.csv` (8×8 synthetic images), wine quality | SVD, low-rank reconstruction, Frobenius norm, denoising, PCA and t-SNE for 2D visualization |
| 5 | [ml05.py](ml05.py), [ml05.ipynb](ml05.ipynb) | Decision tree from scratch | `data/ml05/` (sep, nonsep, iris, Titanic) | Gini index, entropy, recursive splitting, max depth / min leaf size, over- and underfitting, comparison with scikit-learn |
| 6 | [ml06.ipynb](ml06.ipynb) | Classification | `data/ml06/titanic.csv` | Preprocessing (missing values, one-hot/ordinal encoding), decision tree, SVM, MLP, (stratified) K-fold CV, confusion matrix, Optuna |
| 7 | [ml07.ipynb](ml07.ipynb) | Regression | `data/ml07/hr-data.csv` (salary prediction) | Linear regression, Orthogonal Matching Pursuit, random forest, Boruta and importance-based feature selection, SVR, MLP regressor |
| 8 | [ml08.ipynb](ml08.ipynb) | Imbalanced classification | `data/ml08/` (bank telemarketing, term deposit subscription) | Feature engineering, smoothed target encoding, binning, SMOTEENN, random forest, XGBoost, LightGBM, soft voting, Optuna, F1 score |
| 9 | [ml09.ipynb](ml09.ipynb) | Time series forecasting | Natural gas consumption ([ai.vsb.cz](https://ai.vsb.cz/natural-gas-forecasting), downloaded automatically) | ACF/PACF/CCF, STL decomposition, AR/ARIMA, lag features, cyclical encoding, random forest, LightGBM, XGBoost, MAE/RMSE/R² |

## Projects

| Project | Topic | Data | Key techniques |
|---------|-------|------|----------------|
| [projects/clustering.ipynb](projects/clustering.ipynb) | Clustering analysis | `data/project/student_depression.csv` ([Kaggle: Student Depression Dataset](https://www.kaggle.com/datasets/hopesb/student-depression-dataset)) | EDA, chi-squared test, encoding, K-Means, agglomerative clustering, HDBSCAN, t-SNE, cluster interpretation |
| [projects/implementation.ipynb](projects/implementation.ipynb), [projects/implementation.py](projects/implementation.py) | Neural network from scratch | Iris, Wine (scikit-learn) | Multilayer perceptron in NumPy, backpropagation, Adam optimizer, comparison with `MLPClassifier` |

## Project layout

```
.
├── ml01.py … ml09.ipynb
├── projects/
│   ├── clustering.ipynb
│   ├── implementation.ipynb
│   └── implementation.py
├── requirements.txt
└── data/
    ├── ml01/ … ml08/
    └── project/
```

## Setup

```bash
python3 -m venv .pyenv
source .pyenv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Run the notebooks and scripts from the project root, since they use relative paths.

## Data

- All datasets except the one for exercise 9 are in `data/`.
- `ml02.py` writes its clustering results to `data/ml02/clustered/`, which `ml02.ipynb` then plots.
- `ml09.ipynb` downloads the preprocessed natural gas consumption dataset from GitHub.
- The Iris and Wine datasets for the neural network project come with scikit-learn.
