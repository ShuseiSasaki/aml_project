import numpy as np

def _quad_form(X, mu, S):
    """Scaled squared distance of every row of X to the mean mu, using cov S"""
    D = X - mu
    A = np.linalg.solve(S, D.T)

    return np.sum(D*A.T, axis = 1)

class QDA:

    def fit(self, X, y):
        """Takes features X and classes y to fit QDA
        unlike LDA, we have separate covariance matrices for two classes"""
        # set X, mean and difference for both classes
        X0 = X[y == 0]
        X1 = X[y == 1]
        self.mu0 = X0.mean(axis = 0)
        self.mu1 = X1.mean(axis = 0)
        D0 = X0 - self.mu0
        D1 = X1 - self.mu1

        # set covariance matrices for both classes
        self.S0 = (D0.T @ D0) / (len(X0) - 1)
        self.S1 = (D1.T @ D1) / (len(X1) - 1)

        # log|S1| - log|S0| for the spread penalty
        self.logdet_ratio = np.linalg.slogdet(self.S1)[1] - np.linalg.slogdet(self.S0)[1]

        # then get the log prior ratio where the denominators of each cancel out
        self.log_prior = np.log(len(X1) / len(X0))

        return self
    
    def decision_function(self, X):
        '''
        return z for each transaction (score), which is log of the ratio of the posterior
        it is log odds. so if z > 0, it is more likely to be a fraud.
        Uses logdet_ratio and log_prior from fit.
        '''
        q1 = _quad_form(X, self.mu1, self.S1)
        q0 = _quad_form(X, self.mu0, self.S0)

        return -0.5*q1 + 0.5*q0 - 0.5*self.logdet_ratio + self.log_prior


# test
if __name__ == "__main__":
    from src.data import load_data, FEATURES
    from src.cv import stratified_kfold
    from src.metrics import average_precision

    # load the 29 features and the labels
    df = load_data()
    X = df[FEATURES].values
    y = df['Class'].values

    # fit on the training rows and score the test rows of each fold
    ap = []
    for train, test in stratified_kfold(y):
        z = QDA().fit(X[train], y[train]).decision_function(X[test])
        ap.append(average_precision(y[test], z))

    # expected: mean about 0.614
    print(np.round(ap, 4))
    print(np.mean(ap))