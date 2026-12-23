import numpy as np

class LDA:
    def fit(self, X, y):
        """Takes features X and classes y to fit LDA"""
        # set X, mean and difference for both classes
        X0 = X[y == 0]
        X1 = X[y == 1]
        mu0 = X0.mean(axis = 0)
        mu1 = X1.mean(axis = 0)
        D0 = X0 - mu0
        D1 = X1 - mu1

        # set a shared covariance matrix
        sigma = (D0.T @ D0 + D1.T @ D1) / (len(X) - 2)

        # one weight per feature. Solve linear system 
        # rather than computing inverse for a faster and more accurate results
        # for the weights in sigma_hat w = mu1 - mu0
        self.w = np.linalg.solve(sigma, mu1-mu0)

        # set constant in z(x) = (x^T)w + b
        self.b = -0.5*(mu0 + mu1) @ self.w + np.log(len(X1)/len(X0))

        return self

    def decision_function(self, X):
        '''
        return z for each transaction (score), which is log of the ratio of the posterior
        it is log odds. so if z > 0, it is more likely to be a fraud
        '''
        return X@self.w + self.b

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
        z = LDA().fit(X[train], y[train]).decision_function(X[test])
        ap.append(average_precision(y[test], z))

    print(np.round(ap, 4))
    print(np.mean(ap))