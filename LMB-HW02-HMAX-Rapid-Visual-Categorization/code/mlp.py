"""Small NumPy MLP with two explicit output logits, softmax, and Adam."""
from __future__ import annotations

import copy
import numpy as np


def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


class SoftmaxMLP:
    def __init__(self, hidden=(64,), alpha=0.001, learning_rate=0.001, seed=25749,
                 max_epochs=300, patience=35, batch_size=64):
        self.hidden = tuple(hidden)
        self.alpha, self.learning_rate, self.seed = alpha, learning_rate, seed
        self.max_epochs, self.patience, self.batch_size = max_epochs, patience, batch_size

    def _forward(self, x):
        activations = [x]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = activations[-1] @ w + b
            activations.append(np.maximum(z, 0) if i < len(self.weights)-1 else softmax(z))
        return activations

    def fit(self, x, y, x_valid, y_valid):
        x, x_valid = np.asarray(x, np.float32), np.asarray(x_valid, np.float32)
        rng = np.random.default_rng(self.seed)
        layers = (x.shape[1],) + self.hidden + (2,)
        self.weights = [(rng.normal(size=(a, b)) * np.sqrt(2/a)).astype(np.float32)
                        for a, b in zip(layers[:-1], layers[1:])]
        self.biases = [np.zeros(b, np.float32) for b in layers[1:]]
        params = self.weights + self.biases
        first_moment = [np.zeros_like(p) for p in params]
        second_moment = [np.zeros_like(p) for p in params]
        best, stalled, step = np.inf, 0, 0
        best_state = (copy.deepcopy(self.weights), copy.deepcopy(self.biases))
        self.history = []
        for epoch in range(self.max_epochs):
            permutation = rng.permutation(len(y))
            for start in range(0, len(y), self.batch_size):
                idx = permutation[start:start+self.batch_size]
                a = self._forward(x[idx])
                delta = a[-1].copy()
                delta[np.arange(len(idx)), y[idx]] -= 1
                delta /= len(idx)
                grad_w, grad_b = [], []
                for layer in range(len(self.weights)-1, -1, -1):
                    grad_w.insert(0, a[layer].T @ delta + self.alpha * self.weights[layer] / len(y))
                    grad_b.insert(0, delta.sum(axis=0))
                    if layer:
                        delta = (delta @ self.weights[layer].T) * (a[layer] > 0)
                step += 1
                for j, (parameter, gradient) in enumerate(zip(params, grad_w + grad_b)):
                    first_moment[j] *= 0.9
                    first_moment[j] += 0.1 * gradient
                    second_moment[j] *= 0.999
                    second_moment[j] += 0.001 * gradient**2
                    m = first_moment[j] / (1 - 0.9**step)
                    v = second_moment[j] / (1 - 0.999**step)
                    parameter -= self.learning_rate * m / (np.sqrt(v) + 1e-8)
            p = self.predict_proba(x_valid)
            loss = float(-np.log(np.clip(p[np.arange(len(y_valid)), y_valid], 1e-8, 1)).mean())
            self.history.append({"epoch": epoch+1, "validation_cross_entropy": loss,
                                 "validation_accuracy": float((p.argmax(axis=1) == y_valid).mean())})
            if loss < best - 1e-5:
                best, stalled = loss, 0
                self.best_epoch = epoch + 1
                best_state = (copy.deepcopy(self.weights), copy.deepcopy(self.biases))
            else:
                stalled += 1
            if stalled >= self.patience:
                break
        self.weights, self.biases = best_state
        return self

    def predict_proba(self, x):
        return self._forward(np.asarray(x, np.float32))[-1]

