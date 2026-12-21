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