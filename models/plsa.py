import numpy as np
import torch

from utils.graph import edge_rate_uppertri, upper_tri_edges


class PLSA:
    """Edge-conditioned pairwise likelihood estimator of the CSS weights."""

    def __init__(self, lam=0.0, max_steps=3000, lr=5e-2, init_noise=1e-3, laplace=1.0,
                 es_check_every=None, es_tol=1e-8, es_patience=5, min_steps=50):
        self.lam = float(lam)
        self.max_steps = int(max_steps)
        self.lr = float(lr)
        self.init_noise = float(init_noise)
        self.laplace = float(laplace)
        self.es_check_every = es_check_every
        self.es_tol = float(es_tol)
        self.es_patience = int(es_patience)
        self.min_steps = int(min_steps)
        self.W_hat = None
        self.R_joint = None

    @staticmethod
    def _source_pair_dist(A_src, y_src, L, laplace):
        A = np.asarray(A_src) != 0
        A = np.logical_or(A, A.T)
        np.fill_diagonal(A, False)
        u, v = upper_tri_edges(A.astype(np.uint8))
        y = np.asarray(y_src, dtype=int)
        counts = np.zeros((L, L), dtype=np.float64)
        np.add.at(counts, (y[u], y[v]), 1.0)
        np.add.at(counts, (y[v], y[u]), 1.0)
        counts = counts + laplace
        c0 = counts / counts.sum()
        c0 = np.clip(0.5 * (c0 + c0.T), 1e-12, None)
        return c0 / c0.sum()

    def fit(self, A_src, y_src, A_tar, F_tar, device=None):
        F = torch.as_tensor(F_tar, dtype=torch.float32, device=device)
        L = F.shape[1]

        A = torch.as_tensor(A_tar, dtype=torch.bool, device=F.device)
        A = A | A.T
        A.fill_diagonal_(False)
        iu, iv = torch.where(torch.triu(A, diagonal=1))
        if iu.numel() == 0:
            raise ValueError("No target edges.")
        Fu, Fv = F[iu], F[iv]

        p0 = np.clip(np.bincount(np.asarray(y_src, dtype=int), minlength=L) / len(y_src), 1e-12, None)
        p0 = torch.as_tensor(p0 / p0.sum(), dtype=F.dtype, device=F.device)
        p0_yy = torch.outer(p0, p0).clamp(min=1e-12)
        c0 = torch.as_tensor(self._source_pair_dist(A_src, y_src, L, self.laplace),
                             dtype=F.dtype, device=F.device).clamp(min=1e-12)

        theta = torch.ones(L, L, dtype=F.dtype, device=F.device)
        if self.init_noise > 0:
            theta = torch.clamp(theta + self.init_noise * torch.randn_like(theta), min=1e-12)
        theta = theta / theta.sum()

        losses, best_loss, best_theta, stalls = [], np.inf, None, 0
        for step in range(1, self.max_steps + 1):
            with torch.no_grad():
                theta.copy_(0.5 * (theta + theta.T))
                theta.clamp_(min=1e-18)
                theta.div_(theta.sum())
            theta.requires_grad_(True)

            S = torch.clamp(((Fu @ (theta / p0_yy)) * Fv).sum(dim=1), min=1e-9)
            loss = -torch.log(S).mean()
            if self.lam > 0.0:
                loss = loss + self.lam * ((theta / c0 - 1.0) ** 2).sum()

            cur = float(loss.item())
            losses.append(cur)
            if cur < best_loss - 1e-12 * max(1.0, abs(best_loss)):
                best_loss = cur
                best_theta = theta.detach().cpu().clone()

            loss.backward()
            with torch.no_grad():
                theta.mul_(torch.exp(torch.clamp(-self.lr * theta.grad, min=-50.0, max=50.0)))
                theta.clamp_(min=1e-18)
                theta.div_(theta.sum())
                theta.grad.zero_()

            k = self.es_check_every
            if k is not None and step >= self.min_steps and step % k == 0 and len(losses) > k:
                prev = losses[-1 - k]
                stalls = stalls + 1 if abs(prev - cur) / (abs(prev) + 1e-12) < self.es_tol else 0
                if stalls >= self.es_patience:
                    break

        if best_theta is not None:
            theta = best_theta.to(F.device)
        with torch.no_grad():
            theta = torch.clamp(0.5 * (theta + theta.T), min=1e-18)
            theta = theta / theta.sum()
            W = theta / c0
            W = (0.5 * (W + W.T)).cpu().numpy()

        self.W_hat = W
        e_S, e_T = edge_rate_uppertri(np.asarray(A_src)), edge_rate_uppertri(np.asarray(A_tar))
        self.R_joint = W * (float(e_T) / max(float(e_S), 1e-12))
        return self

    def get_weights(self):
        return self.R_joint
