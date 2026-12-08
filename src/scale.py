"""Fit feature scaling on training frames and reuse it on test sequences."""

import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_sequence_scaler(X_train, s_idx, a_idx, *, lengths=None):
    """Fit on real training frames
    """
    X_train = np.asarray(X_train)
    if X_train.ndim != 3:
        raise ValueError("Expected sequences with shape (samples, steps, features).")
    if lengths is None:
        mask = (X_train[:, :, s_idx] != 0) | (X_train[:, :, a_idx] != 0)
    else:
        lengths = np.asarray(lengths)
        if (
            lengths.shape != (len(X_train),)
            or not np.issubdtype(lengths.dtype, np.integer)
            or np.any((lengths < 1) | (lengths > X_train.shape[1]))
        ):
            raise ValueError("Supply one integer length in [1, steps] per sequence.")
        mask = np.arange(X_train.shape[1])[None, :] < lengths[:, None]
    if not mask.any():
        raise ValueError("No real training frames available to fit the scaler.")
    return StandardScaler().fit(X_train[mask])


def transform_sequences(X, scaler):
    """Apply a fitted scaler without changing sequence shape or input values."""
    X = np.asarray(X)
    if X.ndim != 3:
        raise ValueError("Expected sequences with shape (samples, steps, features).")
    if X.shape[0] == 0:
        return X.astype(float, copy=True)
    return scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)


def normalize_with_dev(X_train, X_dev, X_test, s_idx, a_idx, *, train_lengths=None):
    """Return normalized train/dev/test arrays and their fitted scaler."""
    scaler = fit_sequence_scaler(X_train, s_idx, a_idx, lengths=train_lengths)
    return (
        transform_sequences(X_train, scaler),
        transform_sequences(X_dev, scaler),
        transform_sequences(X_test, scaler),
        scaler,
    )



