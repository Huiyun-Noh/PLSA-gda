from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.inits import glorot
from torch_geometric.utils import add_remaining_self_loops

from models.backbone import GDABackbone


def _sym_norm(edge_index, ew, N):
    edge_index, ew = add_remaining_self_loops(edge_index, ew, 1, N)
    row, col = edge_index
    deg = torch.zeros(N, dtype=ew.dtype, device=ew.device).scatter_add_(0, row, ew)
    inv = deg.pow(-0.5)
    inv[inv == float("inf")] = 0
    return edge_index, inv[row] * ew * inv[col]


class _PPMIConv(MessagePassing):
    """GCN layer on the PPMI graph of random-walk co-occurrences (computed once and cached)."""

    def __init__(self, in_ch, out_ch, path_len=10):
        super().__init__(aggr="add")
        self.path_len = path_len
        self.cache = None
        self.weight = Parameter(torch.Tensor(in_ch, out_ch).float())
        glorot(self.weight)
        self.bias = Parameter(torch.zeros(out_ch, dtype=torch.float32))

    def _ppmi_graph(self, edge_index, N):
        adj = {}
        for a, b in edge_index.t().cpu().numpy():
            a, b = int(a), int(b)
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)

        wc = {}
        for _ in range(40):
            for a in adj:
                cur = a
                for _ in range(np.random.randint(1, self.path_len + 1)):
                    b = adj[cur][np.random.randint(len(adj[cur]))]
                    wc.setdefault(a, Counter())[b] += 1
                    cur = b

        normed = {}
        for a, ctr in wc.items():
            s = sum(ctr.values())
            normed[a] = {b: c / s for b, c in ctr.items()}
        psums = Counter()
        for d in normed.values():
            for b, p in d.items():
                psums[b] += p
        rows, cols, vals = [], [], []
        nv = len(psums)
        for a, d in normed.items():
            for b, p in d.items():
                v = max(np.log(p / psums[b] * nv / self.path_len), 0.0)
                if v > 0:
                    rows.append(a)
                    cols.append(b)
                    vals.append(v)
        dev = edge_index.device
        ei = torch.tensor([rows, cols], dtype=torch.long, device=dev)
        ew = torch.tensor(vals, dtype=torch.float32, device=dev)
        ei, norm = _sym_norm(ei, ew, N)
        return ei, norm.float()

    def forward(self, x, edge_index):
        x = x @ self.weight
        if self.cache is None:
            self.cache = self._ppmi_graph(edge_index, x.size(0))
        ei, norm = self.cache
        return self.propagate(ei, x=x, norm=norm) + self.bias

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


class _Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = nn.Linear(dim, 1)

    def forward(self, views):
        stacked = torch.stack(views, dim=1)
        return (stacked * F.softmax(self.w(stacked), dim=1)).sum(dim=1)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad.neg() * ctx.alpha, None


def train_sagda(source, target, num_features, num_classes, device, *,
                hidden=32, lr=4e-3, epochs=50, weight_decay=3e-3, adv_dim=40,
                ppmi_path_len=10, class_weights=None):
    model = GDABackbone(num_features, hidden, num_classes).to(device)
    ppmi_layer = _PPMIConv(hidden, hidden, path_len=ppmi_path_len).to(device)
    att = _Attention(hidden).to(device)
    domain_disc = nn.Sequential(nn.Linear(hidden, adv_dim), nn.ReLU(), nn.Dropout(0.1),
                                nn.Linear(adv_dim, 2)).to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(ppmi_layer.parameters())
                                 + list(att.parameters()) + list(domain_disc.parameters()),
                                 lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(epochs):
        model.train()
        ppmi_layer.train()
        att.train()
        domain_disc.train()
        alpha = min((epoch + 1) / max(epochs, 1), 0.05)

        h_s = model.encode(source.x, source.edge_index)
        h_t_gcn = model.encode(target.x, target.edge_index)
        h_t = att([h_t_gcn, ppmi_layer(h_t_gcn, target.edge_index)])
        loss_cls = F.cross_entropy(model.classify(h_s), source.y, weight=class_weights)

        d_s = domain_disc(_GradReverse.apply(h_s, alpha))
        d_t = domain_disc(_GradReverse.apply(h_t, alpha))
        loss_adv = (loss_fn(d_s, torch.zeros(d_s.size(0), dtype=torch.long, device=device))
                    + loss_fn(d_t, torch.ones(d_t.size(0), dtype=torch.long, device=device)))

        probs_t = F.softmax(model.classify(h_t), dim=1).clamp(min=1e-9)
        loss_ent = torch.mean(torch.sum(-probs_t * torch.log(probs_t), dim=1))
        ent_scale = epoch / max(epochs, 1) * 0.01

        loss = loss_cls + loss_adv + ent_scale * loss_ent
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if loss_cls.item() < best_loss:
            best_loss = loss_cls.item()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    ppmi_layer.eval()
    att.eval()
    with torch.no_grad():
        h_t_gcn = model.encode(target.x, target.edge_index)
        return model.classify(att([h_t_gcn, ppmi_layer(h_t_gcn, target.edge_index)]))
