from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureAligner(nn.Module):

    def __init__(self, in_dim, out_dim, hidden_dims=(128,)):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU()])
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _mmd_rbf(x, y, kernel_mul=2.0, kernel_num=5, max_n=512):
    if x.size(0) > max_n:
        x = x[torch.randperm(x.size(0), device=x.device)[:max_n]]
    if y.size(0) > max_n:
        y = y[torch.randperm(y.size(0), device=y.device)[:max_n]]

    n_x, n_y = x.size(0), y.size(0)
    total = torch.cat([x, y], dim=0)
    sq_norms = (total ** 2).sum(dim=1, keepdim=True)
    l2 = (sq_norms + sq_norms.t() - 2.0 * (total @ total.t())).clamp_min(0.0)

    bw = (l2.sum() / max((n_x + n_y) ** 2 - (n_x + n_y), 1)).clamp_min(1e-6)
    bw /= kernel_mul ** (kernel_num // 2)
    kern = sum(torch.exp(-l2 / (bw * kernel_mul ** i)) for i in range(kernel_num))

    XX = kern[:n_x, :n_x].mean()
    YY = kern[n_x:, n_x:].mean()
    XY = kern[:n_x, n_x:].mean()
    return XX + YY - 2 * XY


def train_feature_aligner(X_src, y_src, X_tgt, num_classes, device, lam, src_weights=None,
                          out_dim=128, hidden_dims=(128,), lr=1e-3, epochs=200, batch_size=512):
    """Map g trained with source cross-entropy + lam * MMD(g(X_src), g(X_tgt))."""

    x_s = torch.tensor(X_src, dtype=torch.float32, device=device)
    y_s = torch.tensor(y_src, dtype=torch.long, device=device)
    x_t = torch.tensor(X_tgt, dtype=torch.float32, device=device)

    w_src = None
    if src_weights is not None:
        w = np.clip(np.asarray(src_weights, dtype=np.float64), 1e-12, None)
        w_src = torch.tensor(w / w.sum(), dtype=torch.float32, device=device)

    g = FeatureAligner(X_src.shape[1], out_dim, hidden_dims).to(device)
    cls_head = nn.Linear(out_dim, num_classes).to(device)
    optimizer = torch.optim.Adam(list(g.parameters()) + list(cls_head.parameters()), lr=lr)
    n_src, n_tgt = x_s.size(0), x_t.size(0)

    for _ in range(epochs):
        g.train()
        cls_head.train()
        z_s = g(x_s)
        loss_ce = F.cross_entropy(cls_head(z_s), y_s)

        if w_src is not None:
            idx_s = torch.multinomial(w_src, batch_size, replacement=True)
        else:
            idx_s = torch.randint(n_src, (batch_size,), device=device)
        idx_t = torch.randint(n_tgt, (batch_size,), device=device)
        loss = loss_ce + lam * _mmd_rbf(z_s[idx_s], g(x_t[idx_t]))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    g.eval()
    g.cpu()
    return g


@torch.no_grad()
def transform_features(g, X, device, batch_size=2048):
    g.eval().to(device)
    parts = []
    for i in range(0, X.shape[0], batch_size):
        xb = torch.tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        parts.append(g(xb).cpu().numpy())
    g.cpu()
    return np.concatenate(parts, axis=0).astype(np.float32)
