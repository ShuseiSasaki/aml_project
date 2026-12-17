import numpy as np

def stratified_kfold(y, k=5, seed=42):
    """Return a list of k(train_idx, test_idx) pairs."""
    rng = np.random.default_rng(seed)
    all_idx = np.arange(len(y))

    # get the positions of fraud and normal
    fraud_idx = np.where(y == 1)[0]
    normal_idx = np.where(y == 0)[0]

    # shuffle
    shuffled_fraud_idx = rng.permutation(fraud_idx)
    shuffled_normal_idx = rng.permutation(normal_idx)

    # split into k pieces
    split_fraud_idx = np.array_split(shuffled_fraud_idx, k)
    split_normal_idx = np.array_split(shuffled_normal_idx, k)

    # empty list for the splits
    train_test_split = []

    # add (train, test) to the list k times
    for i in range(k):
        test = np.concat([split_fraud_idx[i], split_normal_idx[i]])
        train = np.setdiff1d(all_idx, test)
        train_test_split.append((test, train))

    return train_test_split

if __name__ == "__main__":
    y = np.array([1, 0, 0, 1, 0, 0, 1, 0, 1, 0])
    for train, test in stratified_kfold(y, k=2):
        print(test, y[test].sum())                  # 2 frauds
        print(train, y[train].sum())
        print(len(np.intersect1d(train, test)))     # 0: no overlap, so no leakage
        print(len(train) + len(test))               # 10: nothing lost