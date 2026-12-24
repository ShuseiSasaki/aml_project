# Credit card fraud detection

Individual project for Advanced Machine Learning (MSc DSBA, CentraleSupélec, 2026/2027).

The goal is to detect fraudulent credit card transactions. Five models are written from scratch in numpy and compared on the same data: LDA, QDA, linear SVM, decision tree and gradient boosting.

## Data

The dataset is [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from the Machine Learning Group of ULB. After removing duplicates, it has 283,726 transactions, of which 473 (0.17%) are frauds.

The file is too large for GitHub. Download `creditcard.csv` from Kaggle and put it here:

```
data/raw/creditcard.csv
```

## Setup

The project uses Python 3.13. From the project root, on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## How to run

Each model can be run from the project root. It prints the average precision on the 5 folds and the mean:

```
python -m src.LDA
python -m src.QDA
python -m src.SVM
python -m src.trees
python -m src.boosting
```

Run the notebooks from the `notebooks` folder. Boosting takes a few minutes.

## Structure

| Path | Content |
|---|---|
| `src/data.py` | loads the data and prepares the 29 features |
| `src/cv.py` | stratified 5-fold split |
| `src/metrics.py` | precision-recall curve, average precision, ROC curve |
| `src/LDA.py`, `src/QDA.py`, `src/SVM.py`, `src/trees.py`, `src/boosting.py` | the five models |
| `notebooks/01_exploration.ipynb` | data exploration |
| `notebooks/02_comparison.ipynb` | comparison of the five models |
| `results/images/` | figures used in the report |

## Results

Average precision, mean over the 5 test folds:

| Model | Average precision |
|---|---|
| LDA | 0.736 |
| QDA | 0.614 |
| SVM | 0.724 |
| Decision tree | 0.755 |
| Boosting | 0.824 |

![Precision-recall curves](results/images/precision_recall.png)