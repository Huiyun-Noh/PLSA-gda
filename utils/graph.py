import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data


def upper_tri_edges(A):
    iu, iv = np.triu_indices(A.shape[0], k=1)
    mask = (A[iu, iv] == 1)
    return iu[mask], iv[mask]


def edge_rate_uppertri(A):
    iu, iv = np.triu_indices(A.shape[0], k=1)
    if iu.size == 0:
        return np.nan
    return float((A[iu, iv] == 1).sum()) / float(iu.size)


def adjust_source_graph(A_src, y_src, R, eps_w=0.05):
    """Resample the source edges so that the class-pair edge probabilities are scaled by R."""
    A = A_src.toarray() if sp.issparse(A_src) else np.asarray(A_src)
    A = (A > 0).astype(np.uint8)
    np.fill_diagonal(A, 0)
    A = ((A + A.T) > 0).astype(np.uint8)

    y = np.asarray(y_src, dtype=int)
    L = R.shape[0]
    idx_by = [np.flatnonzero(y == k) for k in range(L)]
    B = np.zeros_like(A, dtype=np.uint8)

    for k in range(L):
        idx_k = idx_by[k]
        nk = len(idx_k)
        for l in range(k, L):
            idx_l = idx_by[l]
            nl = len(idx_l)
            if nk == 0 or nl == 0:
                continue
            w = float(R[k, l])
            if k == l:
                if nk < 2:
                    continue
                rows, cols = np.triu_indices(nk, k=1)
                u, v = idx_k[rows], idx_k[cols]
            else:
                u, v = np.repeat(idx_k, nl), np.tile(idx_l, nk)

            a_block = A[u, v]
            if a_block.size == 0:
                continue
            p_src = a_block.mean()
            p_tilde = np.clip(w * p_src, 0.0, 1.0)

            if abs(w - 1.0) <= eps_w or p_src == p_tilde:
                b_block = a_block.copy()
            elif w < 1.0 - eps_w:
                b_block = np.zeros_like(a_block, dtype=np.uint8)
                is_edge = (a_block == 1)
                n_edge = is_edge.sum()
                if n_edge > 0:
                    b_block[is_edge] = (np.random.rand(n_edge) < w).astype(np.uint8)
            else:
                b_block = a_block.copy()
                if p_src < 1.0:
                    is_non = (a_block == 0)
                    n_non = is_non.sum()
                    if n_non > 0:
                        q = float(np.clip((p_tilde - p_src) / (1.0 - p_src), 0.0, 1.0))
                        b_block[is_non] = (np.random.rand(n_non) < q).astype(np.uint8)

            B[u, v] = b_block
            B[v, u] = b_block

    np.fill_diagonal(B, 0)
    return sp.csr_matrix(B)


def to_pyg_data(A, X, y):
    if not sp.isspmatrix_csr(A):
        A = sp.csr_matrix(A)
    A = A.copy()
    A.setdiag(0)
    A.eliminate_zeros()
    if (A != A.T).nnz != 0:
        A = A.maximum(A.T)
        A.setdiag(0)
        A.eliminate_zeros()
    coo = A.tocoo()
    edge_index = torch.stack([torch.from_numpy(coo.row.astype(np.int64)),
                              torch.from_numpy(coo.col.astype(np.int64))], dim=0)
    return Data(x=torch.from_numpy(X).float(), edge_index=edge_index,
                y=torch.from_numpy(y).long())
