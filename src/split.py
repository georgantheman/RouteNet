"""Label encoding and reproducible sample or group splits."""

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import OneHotEncoder


def encoder(Y, *, return_encoder=False):
    """One-hot encode labels, optionally returning the fitted class vocabulary."""
    label_encoder = OneHotEncoder(sparse_output=False)
    Y_oh = label_encoder.fit_transform(np.asarray(Y).reshape(-1, 1))
    return (Y_oh, label_encoder) if return_encoder else Y_oh


def _split_indices(indices, groups, test_size, random_state):
    if groups is None:
        return train_test_split(indices, test_size=test_size, random_state=random_state)
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train, test = next(splitter.split(indices, groups=groups[indices]))
    return indices[train], indices[test]


def _groups_array(groups, n_samples):
    if groups is None:
        return None
    groups = np.asarray(groups)
    if groups.shape != (n_samples,):
        raise ValueError("groups must contain one game or play group ID per sample.")
    return groups


def train_dev_test_split(X, Y_oh, *, groups=None, random_state=42):
    """Return train/Y, test/Y, dev/Y with an 80/10/10 sample or group split.

    Supply game IDs (recommended) or unique play group IDs to keep related
    receivers together. Group ratios refer to groups, not exact sample counts.
    The historical return order is preserved for existing notebooks.
    """
    X, Y_oh = np.asarray(X), np.asarray(Y_oh)
    if len(X) != len(Y_oh):
        raise ValueError("X and labels must have the same number of samples.")
    groups = _groups_array(groups, len(X))
    train, remaining = _split_indices(np.arange(len(X)), groups, 0.2, random_state)
    test, dev = _split_indices(remaining, groups, 0.5, random_state)
    return X[train], Y_oh[train], X[test], Y_oh[test], X[dev], Y_oh[dev]

