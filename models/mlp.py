import torch.nn as nn


class MLP(nn.Module):
    """Linear softmax classifier if hidden is None, otherwise one hidden ReLU layer."""

    def __init__(self, in_dim, n_classes, hidden=None):
        super().__init__()
        if hidden is None:
            self.net = nn.Sequential(nn.Linear(in_dim, n_classes))
        else:
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                     nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)
