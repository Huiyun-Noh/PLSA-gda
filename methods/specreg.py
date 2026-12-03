from math import exp

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing

from models.backbone import GDABackbone


class _GradReverse(torch.autograd.Function):
    rate = 0.0

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * _GradReverse.rate


class _LaplacianSmoother(MessagePassing):
    def __init__(self):
        super().__init__(aggr="add")

    def forward(self, h, edge_index):
        n = h.size(0)
        edge_weight = torch.ones(edge_index.size(1), device=h.device, dtype=h.dtype)
        row, col = edge_index[0], edge_index[1]
        deg = torch.zeros(n, dtype=h.dtype, device=h.device).scatter_add_(0, col, edge_weight)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0
        norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
        return self.propagate(edge_index, x=h, norm=norm, size=None)

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


_lap_smoother = _LaplacianSmoother()


def _laplacian_filtered(h, edge_index):
    return h - _lap_smoother(h, edge_index)


def _entropy_loss(logits):
    probs = torch.clamp(F.softmax(logits, dim=1), min=1e-9, max=1.0)
    return torch.mean(torch.sum(-probs * torch.log(probs), dim=1))


def _mmd_loss(x, y, sample_n=512, times=3):
    n_x, n_y = x.size(0), y.size(0)
    k = min(sample_n, n_x, n_y)
    total = torch.tensor(0.0, device=x.device)
    for _ in range(times):
        xi = x[torch.randint(n_x, (k,), device=x.device)]
        yi = y[torch.randint(n_y, (k,), device=y.device)]
        all_ = torch.cat([xi, yi], dim=0)
        sq = (all_ ** 2).sum(dim=1, keepdim=True)
        l2 = (sq + sq.t() - 2.0 * (all_ @ all_.t())).clamp_min(0.0)
        bw = (l2.sum() / max((2 * k) ** 2 - 2 * k, 1)).clamp_min(1e-6)
        kern = torch.exp(-l2 / bw)
        total = total + (kern[:k, :k].mean() + kern[k:, k:].mean() - 2 * kern[:k, k:].mean())
    return total / times


def train_specreg(source, target, num_features, num_classes, device, *,
                  hidden=32, lr=1e-3, epochs=50, adv_weight=0.1, spec_weight=0.01,
                  ent_weight=0.01, class_weights=None):
    model = GDABackbone(num_features, hidden, num_classes).to(device)
    domain_disc = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2)).to(device)
    _lap_smoother.to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(domain_disc.parameters()), lr=lr)

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(epochs):
        model.train()
        domain_disc.train()
        h_s = model.encode(source.x, source.edge_index)
        h_t = model.encode(target.x, target.edge_index)
        loss_cls = F.cross_entropy(model.classify(h_s), source.y, weight=class_weights)

        loss_spec = _mmd_loss(_laplacian_filtered(h_s, source.edge_index),
                              _laplacian_filtered(h_t, target.edge_index))

        p = float(epoch) / max(epochs, 1)
        _GradReverse.rate = 2.0 / (1.0 + exp(-10.0 * p)) - 1.0
        d_s = domain_disc(_GradReverse.apply(h_s))
        d_t = domain_disc(_GradReverse.apply(h_t))
        domain_labels = torch.cat([torch.zeros(d_s.size(0), dtype=torch.long, device=device),
                                   torch.ones(d_t.size(0), dtype=torch.long, device=device)])
        loss_adv = F.cross_entropy(torch.cat([d_s, d_t], 0), domain_labels)

        loss_ent = _entropy_loss(model.classify(h_t))
        ent_scale = epoch / max(epochs, 1) * ent_weight

        loss = loss_cls + adv_weight * loss_adv + spec_weight * loss_spec + ent_scale * loss_ent
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if loss_cls.item() < best_loss:
            best_loss = loss_cls.item()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(target.x, target.edge_index)
