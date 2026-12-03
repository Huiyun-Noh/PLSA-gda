import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv


class GDABackbone(nn.Module):
    """3-layer GCN encoder and 2-layer MLP classifier shared by all GDA methods."""

    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.conv3 = GCNConv(hidden, hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def encode(self, x, edge_index):
        h = torch.relu(self.conv1(x, edge_index))
        h = torch.relu(self.conv2(h, edge_index))
        return torch.relu(self.conv3(h, edge_index))

    def classify(self, h):
        return self.mlp(h)

    def forward(self, x, edge_index):
        return self.classify(self.encode(x, edge_index))
