import numpy as np

def best_question(X, y, min_leaf):
    """Return the feature and the cut-off that give the least mixed groups"""

    n = len(y)
    best_impurity = np.inf
    best_feature = None
    best_cutoff = None

    # try every feature
    for feature in range(X.shape[1]):

        # sort by the feature, so the cut-off splits the list to left and right parts
        order = np.argsort(X[:, feature])
        values = X[order, feature]
        labels = y[order]

        # size of the left and right part for each of the n-1 possible cuts
        n_left = np.arange(1, n)
        n_right = n - n_left

        # count frauds in each part, then make them to probability, which will be used for impurity
        frauds_left = np.cumsum(labels)[: -1]
        frauds_right = labels.sum() - frauds_left
        p_left = frauds_left / n_left
        p_right = frauds_right / n_right

        # calculate impurity on both parts
        impurity_left = 2 * p_left * (1 - p_left)
        impurity_right = 2 * p_right * (1 - p_right)

        # take werghted average of the impurity
        impurity = (n_left * impurity_left + n_right * impurity_right) / n

        # the cut needs to be done so equal values of impurity is not allowed and we need to take into account the minimum leaf
        allowed = (values[:-1] < values[1:]) & (n_left >= min_leaf) & (n_right >= min_leaf)

        # make the disallowed impurity infinit to make it unavailable
        impurity[~allowed] = np.inf

        # get the position of the smallest inpurity
        i = np.argmin(impurity)

        if impurity[i] < best_impurity:
            best_impurity = impurity[i]
            best_feature = feature
            best_cutoff = (values[i] + values[i+1]) / 2

    return best_feature, best_cutoff

class Decision_tree:
    """Split the transactions into groups by asking one question at a time.
    the score of a new transaction is the share of frauds in the group it ends in"""

    def __init__(self, max_depth = 5, min_leaf = 20):
        """set the maximum number of questions (max_depth) and the minimum group size (min_leaf)"""
        self.max_depth = max_depth
        self.min_leaf = min_leaf

    def fit(self, X, y, depth = 0):
        """take features X and classes y to split the group until it becomes a leaf"""
        # start as a leaf with the share of frauds as its score
        node = {'leaf': True, 'value': y.mean()}

        # split only if we are above max depth and the group has both fraud and normal
        if depth < self.max_depth and 0 < y.mean() < 1:
            feature, cutoff = best_question(X, y, self.min_leaf)

            # stay as a leaf if there is no allowed cut
            if feature is not None:

                # find transactions going to the left
                left = X[:, feature] <= cutoff

                # save the question and do the same on both parts
                node = {'leaf': False, 'feature': feature, 'cutoff': cutoff}
                node['left'] = self.fit(X[left], y[left], depth+1)
                node['right'] = self.fit(X[~left], y[~left], depth+1)

        # keep the first group as it has the whole tree
        if depth == 0:
            self.root = node

        return node

    def decision_function(self, X, node = None):
        """return the score of each transaction
        the higher the score is, the more likely to be fraud the transaction is"""

        # start from the first group
        if node is None:
            node = self.root

        # give the same score to all the transactions in a leaf
        if node['leaf']:
            return np.full(len(X), node['value'])

        # find transactions going to the left
        left = X[:, node['feature']] <= node['cutoff']

        # get the scores from both parts
        z = np.zeros(len(X))
        z[left] = self.decision_function(X[left], node['left'])
        z[~left] = self.decision_function(X[~left], node['right'])

        return z

# test
# only when we run this file, so importing Decision_tree elsewhere does not start the training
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
        tree = Decision_tree()
        tree.fit(X[train], y[train])
        z = tree.decision_function(X[test])
        ap.append(average_precision(y[test], z))

    print(np.round(ap, 4))
    print(np.mean(ap))