import numpy as np

from utils.train import predict_labels


class StruRW:
    """StruRW (Liu et al., 2023): ratio of target (pseudo-labeled) to source class-pair
    edge densities."""

    def __init__(self):
        self.R_joint = None

    @staticmethod
    def _edge_density(A, y, L):
        y = np.asarray(y, dtype=np.int64)
        counts = np.bincount(y, minlength=L).astype(np.float64)
        rows, cols = np.nonzero(np.asarray(A))
        B = np.zeros((L, L), dtype=np.float64)
        np.add.at(B, (y[rows], y[cols]), 1)
        return B / np.maximum(np.outer(counts, counts), 1e-12)

    def fit(self, A_src, y_src, A_tar, X_tar, model, device):
        L = int(np.max(y_src) + 1)
        B_S = self._edge_density(A_src, y_src, L)
        B_T = self._edge_density(A_tar, predict_labels(model, X_tar, device), L)
        R = B_T / np.maximum(B_S, 1e-12)
        R[~np.isfinite(R)] = 1.0
        self.R_joint = 0.5 * (R + R.T)
        return self

    def get_weights(self):
        return self.R_joint
