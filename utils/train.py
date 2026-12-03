import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def to_tensors(X, y):
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def make_loader(X, y, batch_size=128, shuffle=True):
    return DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=shuffle, drop_last=False)


class Trainer:
    def __init__(self, model, device, lr=1e-3):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def train(self, loader, n_epochs=50):
        for _ in range(n_epochs):
            self.model.train()
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                loss = self.criterion(self.model(Xb), yb)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()


@torch.no_grad()
def predict_labels(model, X, device, batch_size=256):
    model.eval()
    out = np.empty(X.shape[0], dtype=np.int64)
    for s in range(0, X.shape[0], batch_size):
        Xb = torch.as_tensor(X[s:s + batch_size], dtype=torch.float32, device=device)
        out[s:s + batch_size] = model(Xb).argmax(dim=1).cpu().numpy()
    return out
