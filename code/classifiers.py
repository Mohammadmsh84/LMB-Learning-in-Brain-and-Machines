"""Four classifiers implemented from first principles using NumPy only.
scikit-learn classifiers are deliberately NOT used in this module.
Class priors are empirical. Ties are resolved by sorted class order.
"""
from __future__ import annotations
import numpy as np
def squared_distances(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :]
                      - 2 * a @ b.T, 0.0)
def logsumexp(a, axis=1):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(a - m), axis=axis,
                                       keepdims=True)), axis=axis)
class Standardizer:
    """Population standard deviation; fitted exclusively on training data."""
    def fit(self, x):
        self.mean_ = np.mean(x, axis=0)
        self.scale_ = np.std(x, axis=0, ddof=0)
        self.scale_ = np.where(self.scale_ > 1e-12, self.scale_, 1.0)
        return self
    def transform(self, x):
        return (np.asarray(x) - self.mean_) / self.scale_
    def fit_transform(self, x):
        return self.fit(x).transform(x)
class KNN:
    def __init__(self, k=5):
        self.k = int(k)
    def fit(self, x, y):
        self.x_ = np.asarray(x, float).copy()
        self.classes_, self.y_ = np.unique(y, return_inverse=True)
        if not 1 <= self.k <= len(y):
            raise ValueError("k must be between one and the training size")
        return self
    def predict(self, x):
        order = np.argsort(squared_distances(x, self.x_), axis=1,
                           kind="stable")[:, :self.k]
        votes = np.stack([(self.y_[order] == c).sum(1)
                          for c in range(len(self.classes_))], axis=1)
        return self.classes_[votes.argmax(1)]
class NearestMean:
    def fit(self, x, y):
        self.classes_ = np.unique(y)
        self.means_ = np.stack([np.mean(x[y == c], axis=0)
                                for c in self.classes_])
        return self
    def predict(self, x):
        return self.classes_[squared_distances(x, self.means_).argmin(1)]
class GaussianNaiveBayes:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
    def fit(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y)
        self.classes_, n = np.unique(y, return_counts=True)
        self.log_prior_ = np.log(n / len(y))
        self.mean_ = np.stack([x[y == c].mean(0) for c in self.classes_])
        eps = max(self.var_smoothing * np.var(x, axis=0).max(), 1e-15)
        self.var_ = np.stack([np.var(x[y == c], axis=0, ddof=0)
                              for c in self.classes_]) + eps
        return self
    def predict(self, x):
        delta = np.asarray(x)[:, None, :] - self.mean_[None, :, :]
        score = self.log_prior_[None, :] - 0.5 * (
            np.log(2 * np.pi * self.var_)[None, :, :]
            + delta ** 2 / self.var_[None, :, :]).sum(2)
        return self.classes_[score.argmax(1)]
class ParzenWindow:
    """Isotropic Gaussian KDE per class with stable log likelihoods."""
    def __init__(self, bandwidth=0.7):
        self.bandwidth = float(bandwidth)
        if self.bandwidth <= 0:
            raise ValueError("bandwidth must be positive")
    def fit(self, x, y):
        self.x_ = np.asarray(x, float).copy()
        self.y_ = np.asarray(y).copy()
        self.classes_, self.counts_ = np.unique(y, return_counts=True)
        self.log_prior_ = np.log(self.counts_ / len(y))
        return self
    def decision_function(self, x):
        dist = squared_distances(x, self.x_)
        h, d = self.bandwidth, self.x_.shape[1]
        const = -d * np.log(h) - 0.5 * d * np.log(2 * np.pi)
        return np.stack([
            logsumexp(-dist[:, self.y_ == c] / (2 * h * h), axis=1)
            - np.log(n) + const + prior
            for c, n, prior in zip(self.classes_, self.counts_,
                                    self.log_prior_)], axis=1)
    def predict(self, x):
        return self.classes_[self.decision_function(x).argmax(1)]
def make_classifiers(k=5, bandwidth=0.7):
    return {"KNN": KNN(k), "NearestMean": NearestMean(),
            "NaiveBayes": GaussianNaiveBayes(),
            "Parzen": ParzenWindow(bandwidth)}