import numpy as np

class SVM:

    def __init__(self, C = 0.01, n_iter = 1000, step = 0.1):
        """set the price of violation (C) and number of iteration"""
        self.C = C
        self.n_iter = n_iter
        self.step = step

    def fit(self, X, y):
        """take features X and classes y to fit linear SVM"""
        # all feaures on the same scale (standardise)
        self.mean = X.mean(axis = 0)
        self.std = X.std(axis = 0)
        X = (X - self.mean) / self.std

        # labels set to 1 or -1 for SVM
        y = np.where(y==1, 1, -1)

        # start from all w and b zero and best cost to infinity 
        n = len(X)
        lam = 1/(self.C * n)
        w = np.zeros(X.shape[1])
        b = 0
        best = np.inf

        # compute J with these settings
        for t in range(1, self.n_iter+1):
            
            # y_i * f(x_i) for every transaction
            signed_score = y*(X@w + b)

            # cost
            J = 0.5*lam*(w@w) + np.maximum(0, 1-signed_score).mean()

            if J < best:
                best = J
                self.w = w
                self.b = b

            # find violating points
            v = signed_score < 1

            # derivatives of J to update only on bad points (ignore max as it is just bad points)
            grad_w = lam*w - X[v].T @ y[v] / n
            grad_b = -y[v].sum()/n

            # get the size to be used to normalise the descend
            size = np.sqrt(grad_w @ grad_w + grad_b**2)

            # diminishing learning rate
            learning_rate = self.step / np.sqrt(t)

            # update
            w = w - learning_rate*grad_w/size
            b = b - learning_rate*grad_b/size

        return self

    def decision_function(self, X):
        """return the score of each transaction
        the hogher the score is, the more likely to be fraud the transaction is"""

        X = (X - self.mean) / self.std

        return X @ self.w + self.b

# test
# only when we run this file, so importing SVM elsewhere does not start the training
if __name__ == "__main__":
    from src.data import load_data, FEATURES
    from src.cv import stratified_kfold
    from src.metrics import average_precision

    df = load_data()
    X = df[FEATURES].values
    y = df['Class'].values

    # score only transactions the model has never seen, otherwise the result is too optimistic
    ap = []
    for train, test in stratified_kfold(y):
        z = SVM().fit(X[train], y[train]).decision_function(X[test])
        ap.append(average_precision(y[test], z))

    print(np.round(ap, 4))
    print(np.mean(ap))