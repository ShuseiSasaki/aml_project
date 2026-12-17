"""
Metrics for evaluating model performance.
Includes precision recall curve, average precision, ROC curve, and ROC area under the curve.
"""

import numpy as np

def _ranked_counts(y_true, scores):
    """Return reused y, tp, fp, all ordered by scores descending"""

    # transform pandas columns to nparrays
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    order = np.argsort(-scores)
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1-y)
    return y, tp, fp

def precision_recall_curve(y_true, scores):
    """Return precision and recall when flagging the top k, for every k"""

    # get ordered y and tp
    y, tp, _ = _ranked_counts(y_true, scores)

    # prepare k from 1 to n
    k = np.arange(1, len(y) + 1)

    # calculate precision and recall at each k
    precision = tp / k
    recall = tp / y.sum()

    return precision, recall


def average_precision(y_true, scores):
    """
    Mean of precision of scores for all the frauds to be caught by the model
    """
    precision, _ = precision_recall_curve(y_true, scores)

    # return the mean of prescision where y_true is 1 (fraud)
    y, _, _ = _ranked_counts(y_true, scores)
    mask = y == 1
    return precision[mask].mean()


def roc_curve(y_true, scores):
    """Return false positive rate and true positive rate for every k (ordered by scores descending), 
    starting at (0, 0)."""

    # get ordered y, tp, fp
    _, tp, fp = _ranked_counts(y_true, scores)

    # calculate TPR and FPR
    tpr = tp / tp[-1]
    fpr = fp / fp[-1]

    # add (0, 0) point at the beginning as the starting point
    tpr = np.concat([[0], tpr])
    fpr = np.concat([[0], fpr])

    return fpr, tpr

def roc_auc(y_true, scores):
    """Area under the ROC curve"""
    fpr, tpr = roc_curve(y_true, scores)
    area = 0
    for i in range(1, len(tpr)):
        width = fpr[i] - fpr[i-1]
        area += width * tpr[i]

    return area

if __name__ == "__main__":
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    s = np.array([.95, .90, .80, .70, .60, .50, .40, .30, .20, .10])
    print(average_precision(y, s))
    print(roc_auc(y, s))