import numpy as np
import torch
import torch.nn.functional as F

from models.mlp import MLP
from utils.data import set_seed


@torch.no_grad()
def mlls(F_tar, y_src, lam_w=0.0, max_iters=400, tol=1e-8, lr_w=1e-3, eps=1e-12):
    """MLLS label-shift weights beta_y = p_T(y) / p_S(y) from calibrated target probabilities."""

    Fm = torch.as_tensor(F_tar, dtype=torch.float64)
    L = Fm.shape[1]
    counts = np.bincount(np.asarray(y_src), minlength=L).astype(np.float64)
    p_s = torch.clamp(torch.as_tensor(counts / counts.sum(), dtype=Fm.dtype), min=eps)

    w = torch.ones(L, dtype=Fm.dtype)
    best_w, best_obj = w.clone(), -np.inf
    lr, min_lr, no_improve = float(lr_w), float(lr_w) * 1e-4, 0

    for _ in range(max_iters):
        num = Fm * w.view(1, -1)
        r_mean = (num / torch.clamp(num.sum(dim=1, keepdim=True), min=eps)).mean(dim=0)
        if lam_w == 0.0:
            w_new = r_mean / p_s
        else:
            grad = r_mean / torch.clamp(w, min=eps) - lam_w * (w - 1.0)
            w_new = w * torch.exp(lr * grad)
        w_new = torch.clamp(w_new, min=eps)
        w_new = w_new / torch.clamp(torch.sum(p_s * w_new), min=eps)

        if lam_w > 0.0:
            log_lik = torch.log(torch.clamp(Fm @ w_new, min=eps)).mean()
            reg = -0.5 * lam_w * ((w_new - 1.0) ** 2).sum()
            obj = (log_lik + reg).item()
            if obj > best_obj:
                best_obj, best_w, no_improve = obj, w_new.clone(), 0
            else:
                no_improve += 1
                if no_improve >= 3 and lr > min_lr:
                    lr *= 0.5
                    w = best_w.clone()
                    no_improve = 0
                    continue

        delta = torch.sum(torch.abs(w_new - w)).item()
        w = w_new
        if delta < tol:
            break

    if lam_w > 0.0:
        w = best_w
    return w.numpy().astype(np.float64)


def _log_softmax_np(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return np.log(np.clip(E / E.sum(1, keepdims=True), 1e-300, None))


def _softmax_np(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def estimate_label_shift(bundle, seed, device, lr=5e-3, weight_decay=5e-4, max_epochs=600,
                         patience=50, em_iters=20000, em_tol=1e-12):
    """Label-shift weights used in the joint LS + CSS correction (Appendix C.6)."""

    L = bundle.num_classes
    Xtr, ytr = bundle.src_train.X, bundle.src_train.y
    Xva, yva = bundle.src_val.X, bundle.src_val.y
    p_s = np.bincount(ytr, minlength=L) / len(ytr)

    set_seed(seed)
    model = MLP(Xtr.shape[1], L).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    gX, gY = torch.as_tensor(Xtr, device=device), torch.as_tensor(ytr, device=device)
    vX, vY = torch.as_tensor(Xva, device=device), torch.as_tensor(yva, device=device)
    best, state, bad = np.inf, None, 0
    for _ in range(max_epochs):
        model.train()
        opt.zero_grad()
        F.cross_entropy(model(gX), gY).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = F.cross_entropy(model(vX), vY).item()
        if vl < best - 1e-7:
            best, bad = vl, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        Xs = torch.as_tensor(np.concatenate([Xtr, Xva]), device=device)
        Zv = _log_softmax_np(model(Xs).double().cpu().numpy())[len(ytr):]
        Zt = _log_softmax_np(model(torch.as_tensor(bundle.target.X, device=device)).double().cpu().numpy())

    Zv_t, yv_t = torch.as_tensor(Zv), torch.as_tensor(yva)
    a = torch.zeros(L, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(L, dtype=torch.float64, requires_grad=True)
    lbfgs = torch.optim.LBFGS([a, b], lr=0.5, max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        loss = F.cross_entropy(Zv_t * torch.exp(a) + b, yv_t)
        loss.backward()
        return loss

    lbfgs.step(closure)
    scale, shift = np.exp(a.detach().numpy()), b.detach().numpy()
    Ft = _softmax_np(Zt * scale + shift)

    w = np.ones(L)
    for _ in range(em_iters):
        num = Ft * w
        w_new = (num / np.clip(num.sum(1, keepdims=True), 1e-300, None)).mean(0) / p_s
        w_new /= (p_s * w_new).sum()
        if np.abs(w_new - w).sum() < em_tol:
            break
        w = w_new
    q = p_s * w_new
    q = q / q.sum()
    return q / p_s
