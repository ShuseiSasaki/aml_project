import numpy as np

def get_cutoffs(X, y, n_parts = 64):
    """Return a short list of cut-offs for each feature"""
    q = np.linspace(0, 1, n_parts + 1)[1:-1]
    cutoffs = []
    for feature in range(X.shape[1]):

        # use frauds separately, as they are too few to affect the quantiles of all the transactions
        fraud = np.quantile(X[y == 1, feature], q)
        normal = np.quantile(X[y == 0, feature], q)
        cutoffs.append(np.unique(np.concat([fraud, normal])))

    return cutoffs

def to_bins(X, cutoffs):
    """Replace each value by its bin, which is the number of cut-offs below the value"""
    bins = np.zeros(X.shape, dtype = int)
    for feature in range(X.shape[1]):
        bins[:, feature] = np.searchsorted(cutoffs[feature], X[:, feature])

    return bins

def best_error_question(bins, error, min_leaf):
    """Return the feature and the bin that separate positive and negative errors the best"""

    n = len(error)
    total = error.sum()

    # score without any cut, so a cut needs to beat it
    best_gain = total**2 / n + 1e-12
    best_feature = None
    best_bin = None

    # try every feature
    for feature in range(bins.shape[1]):

        # number of transactions and sum of errors in each bin
        n_bin = np.bincount(bins[:, feature])
        error_bin = np.bincount(bins[:, feature], weights = error)

        # add up the bins to get the left part of each cut, the last one is dropped as its right part is empty
        n_left = np.cumsum(n_bin)[:-1]
        n_right = n - n_left
        error_left = np.cumsum(error_bin)[:-1]
        error_right = total - error_left

        # find cuts with enough transactions on both sides
        allowed = (n_left >= min_leaf) & (n_right >= min_leaf)
        if not allowed.any():
            continue

        # calculate the gain only on the allowed cuts
        gain = np.full(len(n_left), -np.inf)
        gain[allowed] = error_left[allowed]**2 / n_left[allowed] + error_right[allowed]**2 / n_right[allowed]

        # get the position of the largest gain
        i = np.argmax(gain)

        if gain[i] > best_gain:
            best_gain = gain[i]
            best_feature = feature
            best_bin = i

    return best_feature, best_bin

class Error_tree:
    """Same as Decision_tree, but it predicts the mean error of the group instead of the share of frauds"""

    def __init__(self, max_depth = 3, min_leaf = 20):
        self.max_depth = max_depth
        self.min_leaf = min_leaf

    def fit(self, bins, error, depth = 0):
        """take bins and errors to split the group until it becomes a leaf"""
        # start as a leaf with the mean error
        node = {'leaf': True, 'value': error.mean()}

        # split only if we are above max depth
        if depth < self.max_depth:
            feature, cut = best_error_question(bins, error, self.min_leaf)

            # stay as a leaf if no cut helps
            if feature is not None:
                left = bins[:, feature] <= cut

                # save the question and do the same on both parts
                node = {'leaf': False, 'feature': feature, 'cut': cut}
                node['left'] = self.fit(bins[left], error[left], depth+1)
                node['right'] = self.fit(bins[~left], error[~left], depth+1)

        # keep the first group as it has the whole tree
        if depth == 0:
            self.root = node

        return node

    def predict(self, bins, node = None):
        """return the mean error of the leaf of each transaction"""
        # start from the first group
        if node is None:
            node = self.root

        if node['leaf']:
            return np.full(len(bins), node['value'])

        # get the predictions from both parts
        left = bins[:, node['feature']] <= node['cut']
        prediction = np.zeros(len(bins))
        prediction[left] = self.predict(bins[left], node['left'])
        prediction[~left] = self.predict(bins[~left], node['right'])

        return prediction

class Boosting:
    """Add small trees one by one, each one corrects the errors of the previous ones"""

    def __init__(self, n_trees = 100, learning_rate = 1, max_depth = 3, min_leaf = 20):
        """set the number of trees and how much of each tree is added (learning_rate)"""
        self.n_trees = n_trees
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_leaf = min_leaf

    def fit(self, X, y):
        """take features X and classes y to fit the trees"""
        # prepare the bins once, as all the trees use the same ones
        self.cutoffs = get_cutoffs(X, y)
        bins = to_bins(X, self.cutoffs)

        # start from the log odds of the share of frauds
        self.start = np.log(y.mean() / (1 - y.mean()))
        z = np.full(len(y), self.start)
        self.trees = []

        for m in range(self.n_trees):

            # error between the class and the current probability of fraud
            p = 1 / (1 + np.exp(-z))
            error = y - p

            # fit a small tree to the errors
            tree = Error_tree(self.max_depth, self.min_leaf)
            tree.fit(bins, error)
            self.trees.append(tree)

            # update
            z = z + self.learning_rate * tree.predict(bins)

        return self

    def decision_function(self, X):
        """return the score of each transaction
        the higher the score is, the more likely to be fraud the transaction is"""
        bins = to_bins(X, self.cutoffs)

        # add all the corrections to the starting score
        z = np.full(len(X), self.start)
        for tree in self.trees:
            z = z + self.learning_rate * tree.predict(bins)

        return z

# test
# only when we run this file, so importing Boosting elsewhere does not start the training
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
        z = Boosting().fit(X[train], y[train]).decision_function(X[test])
        ap.append(average_precision(y[test], z))

    print(np.round(ap, 4))
    print(np.mean(ap))