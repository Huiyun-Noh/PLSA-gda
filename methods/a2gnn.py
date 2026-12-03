from math import exp

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import GDABackbone


class _GradReverse(torch.autograd.Function):
    rate = 0.0

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * _GradReverse.rate


def train_a2gnn(source, target, num_features, num_classes, device, *,
                hidden=32, lr=1e-3, epochs=50, adv_weight=1e-3, class_weights=None):
    model = GDABackbone(num_features, hidden, num_classes).to(device)
    domain_disc = nn.Linear(hidden, 2).to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(domain_disc.parameters()), lr=lr)

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(epochs):
        model.train()
        domain_disc.train()
        h_s = model.encode(source.x, source.edge_index)
        h_t = model.encode(target.x, target.edge_index)
        loss_cls = F.cross_entropy(model.classify(h_s), source.y, weight=class_weights)

        p = float(epoch) / max(epochs, 1)
        _GradReverse.rate = 2.0 / (1.0 + exp(-10.0 * p)) - 1.0
        d_s = domain_disc(_GradReverse.apply(h_s))
        d_t = domain_disc(_GradReverse.apply(h_t))
        domain_labels = torch.cat([torch.zeros(d_s.size(0), dtype=torch.long, device=device),
                                   torch.ones(d_t.size(0), dtype=torch.long, device=device)])
        loss_adv = F.cross_entropy(torch.cat([d_s, d_t], 0), domain_labels)

        loss = loss_cls + adv_weight * loss_adv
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
