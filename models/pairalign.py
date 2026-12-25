import cvxpy as cp
import numpy as np

from utils.graph import edge_rate_uppertri, upper_tri_edges
from utils.train import predict_labels


def both_directions(u, v):
    return np.concatenate([u, v]), np.concatenate([v, u])


class PairAlign:
    """Pair-Align (Liu et al., 2024): moment matching of the predicted label pairs on
    target edges, solved as a constrained least-squares problem."""

    def __init__(self, lam=0.0, solver="CLARABEL"):
        self.lam = float(lam)
        self.solver = solver
        self.status = None
        self.W_hat = None
        self.R_joint = None

    def _solve(self, M, p, q):
        w = cp.Variable(M.shape[1])
        obj = cp.sum_squares(M @ w - p) + self.lam * cp.sum_squares(w - 1)
        prob = cp.Problem(cp.Minimize(obj), [w >= 0, q @ w == 1])
        prob.solve(solver=self.solver, verbose=False)
        if w.value is None:
            raise RuntimeError(f"CVX solve failed: status={prob.status}")
        return np.array(w.value, dtype=float), prob.status

    def fit(self, A_src, y_src, A_tar, X_src, X_tar, model, device):
        L = int(np.max(y_src) + 1)
        y_src = np.asarray(y_src, dtype=np.int64)
        pred_src = predict_labels(model, X_src, device)
        pred_tar = predict_labels(model, X_tar, device)

        u, v = both_directions(*upper_tri_edges(A_tar))
        p = np.zeros((L, L))
        np.add.at(p, (pred_tar[u], pred_tar[v]), 1.0)
        p /= len(u)

        u, v = both_directions(*upper_tri_edges(A_src))
        M = np.zeros((L, L, L, L))
        np.add.at(M, (pred_src[u], pred_src[v], y_src[u], y_src[v]), 1.0)
        M /= len(u)
        Q = np.zeros((L, L))
        np.add.at(Q, (y_src[u], y_src[v]), 1.0)
        Q /= len(u)

        w, self.status = self._solve(M.reshape(L * L, L * L), p.reshape(L * L), Q.reshape(L * L))
        W = w.reshape(L, L)
        self.W_hat = 0.5 * (W + W.T)
        scale = edge_rate_uppertri(A_tar) / (edge_rate_uppertri(A_src) + 1e-12)
        self.R_joint = self.W_hat * scale
        return self

    def get_weights(self):
        return self.R_joint
