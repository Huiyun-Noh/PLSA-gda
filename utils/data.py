from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.utils import remove_self_loops, to_undirected


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class DomainData:
    y: np.ndarray
    A: sp.csr_matrix
    X: np.ndarray


@dataclass
class DomainBundle:
    src_train: DomainData
    src_val: DomainData
    target: DomainData
    num_features: int
    num_classes: int


def csr_from_edge_index(edge_index, n, undirected=True):
    row = np.asarray(edge_index[0])
    col = np.asarray(edge_index[1])
    dat = np.ones_like(row, dtype=np.float32)
    A = sp.coo_matrix((dat, (row, col)), shape=(n, n)).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    if undirected:
        A = A.maximum(A.T)
        A.setdiag(0)
        A.eliminate_zeros()
    return A


def stratified_split(y, train_ratio=0.7):
    y = np.asarray(y).reshape(-1)
    idx_tr, idx_va = [], []
    for c in np.unique(y):
        idx_c = np.where(y == c)[0]
        np.random.shuffle(idx_c)
        k = max(1, int(len(idx_c) * train_ratio))
        idx_tr.append(idx_c[:k])
        idx_va.append(idx_c[k:])
    return np.concatenate(idx_tr), np.concatenate(idx_va)


def _summarize(name, d):
    deg = np.asarray(d.A.sum(axis=1)).ravel()
    print(f"{name:<10} | N={d.X.shape[0]:,} d={d.X.shape[1]} "
          f"nnz={d.A.nnz:,} avg_deg={deg.mean():.2f} "
          f"y_counts={np.bincount(d.y)}")


def _bundle(src_train, src_val, target, num_classes=None):
    for name, d in (("src_train", src_train), ("src_val", src_val), ("target", target)):
        _summarize(name, d)
    if num_classes is None:
        num_classes = int(np.max(src_train.y) + 1)
    return DomainBundle(src_train=src_train, src_val=src_val, target=target,
                        num_features=src_train.X.shape[1], num_classes=num_classes)


def _split_source(A, X, y, train_ratio):
    out = []
    for idx in stratified_split(y, train_ratio):
        A_s = sp.csr_matrix(A[idx, :][:, idx])
        A_s.setdiag(0)
        A_s.eliminate_zeros()
        out.append(DomainData(y=y[idx], A=A_s, X=X[idx].astype(np.float32)))
    return out


def _load_acm_dblp_domain(root, name):
    raw = os.path.join(root, name, "raw")
    X = np.loadtxt(os.path.join(raw, f"{name}_docs.txt"), delimiter=",", dtype=np.float32)
    y = np.loadtxt(os.path.join(raw, f"{name}_labels.txt"), dtype=np.int64).reshape(-1)
    if y.shape[0] != X.shape[0]:
        raise ValueError(f"#labels ({y.shape[0]}) != #nodes ({X.shape[0]}) for {name}")

    edges = np.loadtxt(os.path.join(raw, f"{name}_edgelist.txt"), delimiter=",", dtype=np.int64)
    edge_index = torch.from_numpy(edges.reshape(-1, 2).T)
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = to_undirected(edge_index, num_nodes=X.shape[0]).numpy()
    return X, y, edge_index


def _induced_subgraph(X, y, edge_index, idx):
    keep = np.zeros(X.shape[0], dtype=bool)
    keep[idx] = True
    row, col = edge_index
    mask = keep[row] & keep[col]
    inv = -np.ones(X.shape[0], dtype=np.int64)
    inv[idx] = np.arange(idx.size, dtype=np.int64)
    ei = np.vstack([inv[row[mask]], inv[col[mask]]])
    A = csr_from_edge_index(ei, n=idx.size)
    return DomainData(y=y[idx], A=A, X=X[idx])


def load_acm_dblp(root, src, tar, train_ratio=0.7):
    Xs, ys, eis = _load_acm_dblp_domain(root, src)
    Xt, yt, eit = _load_acm_dblp_domain(root, tar)
    idx_tr, idx_va = stratified_split(ys, train_ratio)
    return _bundle(_induced_subgraph(Xs, ys, eis, idx_tr),
                   _induced_subgraph(Xs, ys, eis, idx_va),
                   _induced_subgraph(Xt, yt, eit, np.arange(Xt.shape[0])))


def _filter_labels(X, y, A, labels):
    idx = np.where(np.isin(y, labels))[0]
    remap = {old: i for i, old in enumerate(labels)}
    y_new = np.array([remap[int(c)] for c in y[idx]], dtype=np.int64)
    A_new = sp.csr_matrix(A[idx, :][:, idx])
    A_new.setdiag(0)
    A_new.eliminate_zeros()
    return X[idx], y_new, A_new


def load_cora(root, k_labels=6, train_ratio=0.7, prefix="good_cora"):
    def _read(part):
        d = np.load(os.path.join(root, f"{prefix}_{part}_data.npz"))
        A = sp.load_npz(os.path.join(root, f"{prefix}_{part}_adj.npz"))
        return d["X"].astype(np.float32), d["y"], A

    Xs, ys, As = _read("src")
    Xt, yt, At = _read("tar")
    labels, counts = np.unique(ys, return_counts=True)
    top = labels[np.argsort(-counts)[:k_labels]].tolist()

    Xs, ys, As = _filter_labels(Xs, ys, As, top)
    Xt, yt, At = _filter_labels(Xt, yt, At, top)
    src_train, src_val = _split_source(As, Xs, ys, train_ratio)
    return _bundle(src_train, src_val, DomainData(y=yt, A=At, X=Xt))


def _load_twitch_domain(root, lang):
    d = os.path.join(root, lang)
    with open(os.path.join(d, f"musae_{lang}_edges.csv")) as f:
        edges = [(int(r["from"]), int(r["to"])) for r in csv.DictReader(f)]
    with open(os.path.join(d, f"musae_{lang}_target.csv")) as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    label = {int(r["new_id"]): int(r["mature"] == "True") for r in rows}
    y = np.array([label[i] for i in range(n)], dtype=np.int64)

    feat_path = os.path.join(d, f"musae_{lang}_features.json")
    if not os.path.exists(feat_path):
        feat_path = os.path.join(d, f"musae_{lang}.json")
    with open(feat_path) as f:
        feats = json.load(f)
    dim = max(max(v) for v in feats.values() if v) + 1
    X = np.zeros((n, dim), dtype=np.float32)
    for node, fids in feats.items():
        if int(node) < n:
            X[int(node), fids] = 1.0

    e = np.asarray(edges, dtype=np.int64)
    row = np.concatenate([e[:, 0], e[:, 1]])
    col = np.concatenate([e[:, 1], e[:, 0]])
    A = sp.csr_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(n, n))
    A.setdiag(0)
    A.eliminate_zeros()
    return X, y, A


def load_twitch(root, src, tar, train_ratio=0.7):
    Xs, ys, As = _load_twitch_domain(root, src)
    Xt, yt, At = _load_twitch_domain(root, tar)
    dim = max(Xs.shape[1], Xt.shape[1])
    Xs = np.pad(Xs, ((0, 0), (0, dim - Xs.shape[1])))
    Xt = np.pad(Xt, ((0, 0), (0, dim - Xt.shape[1])))
    src_train, src_val = _split_source(As, Xs, ys, train_ratio)
    return _bundle(src_train, src_val, DomainData(y=yt, A=At, X=Xt))


AIRPORT_FEAT_DIM = 32
AIRPORT_CLASS_MEANS = (-0.5, 0.0, 0.5, 1.0)


def _load_airport_domain(root, name):
    edges = []
    with open(os.path.join(root, f"{name}-airports.edgelist")) as f:
        for line in f:
            if line.strip():
                a, b = line.split()[:2]
                edges.append((int(a), int(b)))
    labels = {}
    with open(os.path.join(root, f"labels-{name}-airports.txt")) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0].lstrip("-").isdigit() and parts[1].lstrip("-").isdigit():
                labels[int(parts[0])] = int(parts[1])

    nodes = sorted({a for e in edges for a in e} | set(labels))
    id_map = {nid: i for i, nid in enumerate(nodes)}
    n = len(nodes)
    ei = np.array([[id_map[a] for a, _ in edges], [id_map[b] for _, b in edges]], dtype=np.int64)
    y = np.zeros(n, dtype=np.int64)
    for old, c in labels.items():
        y[id_map[old]] = c
    A = csr_from_edge_index(ei, n)

    y_t = torch.from_numpy(y)
    X = torch.empty(n, AIRPORT_FEAT_DIM)
    for c in torch.unique(y_t).tolist():
        idx = (y_t == c).nonzero(as_tuple=False).view(-1)
        X[idx] = torch.randn(idx.numel(), AIRPORT_FEAT_DIM) + AIRPORT_CLASS_MEANS[c]
    return X.numpy().astype(np.float32), y, A


def load_airport(root, src, tar, train_ratio=0.7):
    Xs, ys, As = _load_airport_domain(root, src)
    Xt, yt, At = _load_airport_domain(root, tar)
    src_train, src_val = _split_source(As, Xs, ys, train_ratio)
    num_classes = int(max(np.max(src_train.y), np.max(yt)) + 1)
    return _bundle(src_train, src_val, DomainData(y=yt, A=At, X=Xt), num_classes)


def generate_csbm(n, prior, P_edge, d, sigma, mus):
    """Sample (y, A, X) from a CSBM with nodes sorted by class."""
    P = np.asarray(P_edge, dtype=float)
    P = 0.5 * (P + P.T)
    L = P.shape[0]
    counts = np.random.multinomial(n, np.asarray(prior, dtype=float))
    y = np.concatenate([np.full(c, k, dtype=int) for k, c in enumerate(counts)])
    starts = np.cumsum(np.r_[0, counts[:-1]])
    ends = starts + counts

    A = np.zeros((n, n), dtype=np.uint8)
    for a in range(L):
        if counts[a] > 1:
            upper = np.triu(np.random.binomial(1, P[a, a], size=(counts[a], counts[a])), k=1)
            A[starts[a]:ends[a], starts[a]:ends[a]] = (upper + upper.T).astype(np.uint8)
    for a in range(L):
        for b in range(a + 1, L):
            if counts[a] == 0 or counts[b] == 0:
                continue
            block = np.random.binomial(1, P[a, b], size=(counts[a], counts[b])).astype(np.uint8)
            A[starts[a]:ends[a], starts[b]:ends[b]] = block
            A[starts[b]:ends[b], starts[a]:ends[a]] = block.T
    np.fill_diagonal(A, 0)

    cov = (sigma ** 2) * np.eye(d)
    X = np.vstack([np.random.multivariate_normal(mean=mus[a], cov=cov, size=counts[a])
                   for a in range(L) if counts[a] > 0])
    return y, A, X