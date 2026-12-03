import numpy as np
import torch
import torch.nn as nn


class BCTS(nn.Module):
    """Bias-corrected temperature scaling: softmax(z / T + b)."""

    def __init__(self, num_classes, init_T=1.0):
        super().__init__()
        self.log_T = nn.Parameter(torch.tensor([np.log(np.exp(init_T) - 1.0)], dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(num_classes, dtype=torch.float32))

    def temperature(self):
        return nn.functional.softplus(self.log_T) + 1e-6

    def forward(self, logits):
        return logits / self.temperature() + self.bias


@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    logits, labels = [], []
    for Xb, yb in loader:
        logits.append(model(Xb.to(device)).cpu())
        labels.append(yb.cpu())
    return torch.cat(logits), torch.cat(labels)


def fit_bcts(logits, labels, max_iter=100, lr=0.05):
    bcts = BCTS(num_classes=logits.shape[1])
    nll = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS(list(bcts.parameters()), lr=lr, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = nll(bcts(logits), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return float(bcts.temperature().item()), bcts.bias.detach().cpu().numpy()


@torch.no_grad()
def predict_probs_calibrated(model, X, device, batch_size=256, T=1.0, bias=None):
    model.eval()
    outs = []
    for s in range(0, X.shape[0], batch_size):
        Xb = torch.as_tensor(X[s:s + batch_size], dtype=torch.float32, device=device)
        logits = model(Xb) / float(T)
        if bias is not None:
            logits = logits + torch.as_tensor(bias, dtype=logits.dtype, device=logits.device)
        outs.append(torch.softmax(logits, dim=1))
    return torch.cat(outs, dim=0)
