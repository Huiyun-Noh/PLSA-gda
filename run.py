from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import gc
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from methods.a2gnn import train_a2gnn
from methods.dgsda import train_dgsda
from methods.sagda import train_sagda
from methods.specreg import train_specreg
from models.feature_align import train_feature_aligner, transform_features
from models.label_shift import estimate_label_shift, mlls
from models.mlp import MLP
from models.pairalign import PairAlign
from models.plsa import PLSA
from models.strurw import StruRW
from utils.calibration import collect_logits, fit_bcts, predict_probs_calibrated
from utils.data import (generate_csbm, load_acm_dblp, load_airport, load_cora,
                        load_twitch, set_seed)
from utils.graph import adjust_source_graph, to_pyg_data
from utils.train import Trainer, make_loader, to_tensors

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

MLP_HIDDEN = 16
MLP_TRAIN = dict(batch_size=64, n_epochs=50, lr=1e-3)
BCTS_FIT = dict(max_iter=500, lr=1e-3)
MLLS_FIT = dict(max_iters=400, tol=1e-8, lr_w=1e-3)
R_CLIP = (0.1, 10.0)
TARGET_VAL_RATIO = 0.2

BACKBONES = {
    "a2gnn": train_a2gnn,
    "specreg": train_specreg,
    "dgsda": train_dgsda,
    "sagda": train_sagda,
}

GRID = {
    "mmd_lam": [0.01, 0.1, 1.0],
    "lam_w": [0.0, 0.1, 1.0],
    "lam_plsa": [0.0, 0.01, 0.1, 0.5],
    "smooth_T": [0.1, 0.5, 1.0, 2.5],
    "lam_pair": [0.0, 0.1, 1.0, 10.0],
    "lam_blend": [0.2, 0.6, 1.0],
}
METHOD_HPS = {
    "plain": ["mmd_lam"],
    "plsa": ["mmd_lam", "lam_w", "lam_plsa", "smooth_T", "lam_blend"],
    "pairalign": ["mmd_lam", "lam_w", "lam_pair", "lam_blend"],
    "strurw": ["mmd_lam", "lam_blend"],
}


def align_features(bundle, mmd_lam, seed, device, src_weights=None):
    set_seed(seed)
    g = train_feature_aligner(bundle.src_train.X, bundle.src_train.y, bundle.target.X,
                              bundle.num_classes, device, lam=float(mmd_lam),
                              src_weights=src_weights)
    for d in (bundle.src_train, bundle.src_val, bundle.target):
        d.X = transform_features(g, d.X, device)
    bundle.num_features = bundle.src_train.X.shape[1]
    return bundle


def train_source_classifier(bundle, seed, device):
    """Source MLP calibrated by BCTS on the source validation split."""
    set_seed(seed)
    model = MLP(bundle.num_features, bundle.num_classes, hidden=MLP_HIDDEN)
    X, y = to_tensors(bundle.src_train.X, bundle.src_train.y)
    Trainer(model, device, lr=MLP_TRAIN["lr"]).train(
        make_loader(X, y, batch_size=MLP_TRAIN["batch_size"], shuffle=True),
        n_epochs=MLP_TRAIN["n_epochs"])

    X, y = to_tensors(bundle.src_val.X, bundle.src_val.y)
    T, bias = fit_bcts(*collect_logits(model, make_loader(X, y, batch_size=256, shuffle=False), device),
                       **BCTS_FIT)
    F_tar = predict_probs_calibrated(model, bundle.target.X, device, T=T, bias=bias).cpu().numpy()
    return dict(model=model, F_tar=F_tar)


def sharpen(F, smooth_T):
    if smooth_T == 1.0:
        return F
    F = np.clip(F, 1e-12, 1.0) ** (1.0 / float(smooth_T))
    return F / F.sum(axis=1, keepdims=True)


def fit_plsa(bundle, clf, seed, device, lam_plsa, smooth_T):
    F = sharpen(clf["F_tar"], smooth_T)
    set_seed(seed)
    est = PLSA(lam=lam_plsa).fit(bundle.src_train.A.toarray(), bundle.src_train.y,
                                 bundle.target.A.toarray(), F, device)
    return est.get_weights()


def fit_pairalign(bundle, clf, device, lam_pair):
    est = PairAlign(lam=lam_pair, solver="CLARABEL").fit(
        bundle.src_train.A.toarray(), bundle.src_train.y, bundle.target.A.toarray(),
        bundle.src_train.X, bundle.target.X, clf["model"], device)
    return est.get_weights()


def fit_strurw(bundle, clf, device):
    est = StruRW().fit(bundle.src_train.A.toarray(), bundle.src_train.y,
                       bundle.target.A.toarray(), bundle.target.X, clf["model"], device)
    return est.get_weights()


def target_val_test_masks(y, val_ratio, seed):
    y_np = y.view(-1).cpu().numpy()
    rng = np.random.RandomState(int(seed))
    val_idx, test_idx = [], []
    for c in np.unique(y_np):
        idx_c = np.where(y_np == c)[0].copy()
        rng.shuffle(idx_c)
        k = max(1, int(len(idx_c) * val_ratio))
        val_idx.append(idx_c[:k])
        test_idx.append(idx_c[k:])
    val = torch.zeros(len(y_np), dtype=torch.bool, device=y.device)
    test = torch.zeros(len(y_np), dtype=torch.bool, device=y.device)
    val[np.concatenate(val_idx)] = True
    test[np.concatenate(test_idx)] = True
    return val, test


def _accuracy(logits, y):
    return float((logits.argmax(dim=1) == y).float().mean().item())


def run_downstream(bundle, R, backbone, seed, device, class_weights=None):
    A_src = csr_matrix(bundle.src_train.A)
    if R is not None:
        set_seed(seed)
        A_src = adjust_source_graph(A_src, bundle.src_train.y, R)
    source = to_pyg_data(A_src, bundle.src_train.X, bundle.src_train.y).to(device)
    target = to_pyg_data(csr_matrix(bundle.target.A), bundle.target.X, bundle.target.y).to(device)
    if class_weights is not None:
        class_weights = torch.as_tensor(class_weights, dtype=torch.float32, device=device)

    set_seed(seed)
    logits = BACKBONES[backbone](source, target, bundle.num_features, bundle.num_classes,
                                 device, class_weights=class_weights)
    y = target.y
    val, test = target_val_test_masks(y, TARGET_VAL_RATIO, seed)
    return dict(acc=_accuracy(logits, y), val_acc=_accuracy(logits[val], y[val]),
                test_acc=_accuracy(logits[test], y[test]))


DATASETS = {
    "acm_dblp": lambda a: load_acm_dblp(str(DATA), a.src, a.tar),
    "cora": lambda a: load_cora(str(DATA / "cora_data"), k_labels=a.k_labels),
    "twitch": lambda a: load_twitch(str(DATA / "twitch"), a.src, a.tar),
    "airport": lambda a: load_airport(str(DATA / "airport_data"), a.src, a.tar),
}


class SeedRun:
    """Runs grid points for one seed, caching the source-side computations they share."""

    def __init__(self, args, seed, device):
        self.args = args
        self.seed = seed
        self.device = device
        self._cache = {}

    def _get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def _load(self):
        set_seed(self.seed)
        return DATASETS[self.args.dataset](self.args)

    def ls_beta(self):
        return self._get(("ls_beta",), lambda: estimate_label_shift(self._load(), self.seed, self.device))

    def bundle(self, mmd_lam, ls_align):
        def fn():
            w = self.ls_beta() if ls_align else None
            b = self._load()
            return align_features(b, mmd_lam, self.seed, self.device,
                                  src_weights=None if w is None else w[b.src_train.y])
        return self._get(("bundle", mmd_lam, ls_align), fn)

    def classifier(self, mmd_lam, ls_align):
        return self._get(("clf", mmd_lam, ls_align), lambda: train_source_classifier(
            self.bundle(mmd_lam, ls_align), self.seed, self.device))

    def mlls_beta(self, mmd_lam, lam_w):
        return self._get(("mlls", mmd_lam, lam_w), lambda: mlls(
            self.classifier(mmd_lam, False)["F_tar"], self.bundle(mmd_lam, False).src_train.y,
            lam_w=lam_w, **MLLS_FIT))

    def css_weights(self, method, hp, ls_align):
        mmd = hp["mmd_lam"]
        b, clf = self.bundle(mmd, ls_align), self.classifier(mmd, ls_align)
        if method == "plsa":
            return self._get(("plsa", mmd, ls_align, hp["lam_plsa"], hp["smooth_T"]), lambda: fit_plsa(
                b, clf, self.seed, self.device, hp["lam_plsa"], hp["smooth_T"]))
        if method == "pairalign":
            return self._get(("pairalign", mmd, ls_align, hp["lam_pair"]),
                             lambda: fit_pairalign(b, clf, self.device, hp["lam_pair"]))
        return self._get(("strurw", mmd, ls_align), lambda: fit_strurw(b, clf, self.device))

    def run(self, backbone, method, hp):
        ls = self.args.label_shift
        ls_align = bool(hp.get("ls_align", 0))
        mmd = hp["mmd_lam"]
        bundle = self.bundle(mmd, ls_align)

        R = None
        if method != "plain":
            R = self.css_weights(method, hp, ls_align)
            if method in ("plsa", "pairalign"):
                beta = self.ls_beta() if ls else self.mlls_beta(mmd, hp["lam_w"])
                R = R / np.outer(beta, beta)
            lb = hp["lam_blend"]
            R = np.clip((1.0 - lb) + lb * R, *R_CLIP)

        class_weights = self.ls_beta() if ls and hp["ls_loss"] else None
        return run_downstream(bundle, R, backbone, self.seed, self.device, class_weights)


def method_grid(method, args):
    names = list(METHOD_HPS[method])
    if args.label_shift:
        names = [n for n in names if n != "lam_w"] + ["ls_align", "ls_loss"]
    for values in itertools.product(*(getattr(args, n) for n in names)):
        yield dict(zip(names, values))


def _cli_real(args, device):
    label = f"cora_L{args.k_labels}" if args.dataset == "cora" else f"{args.src}->{args.tar}"
    if args.dataset != "cora" and not (args.src and args.tar):
        raise SystemExit(f"--src and --tar are required for {args.dataset}")
    if args.out is None:
        tag = f"cora_L{args.k_labels}" if args.dataset == "cora" else f"{args.dataset}_{args.src}_{args.tar}"
        args.out = str(ROOT / "real_results" / f"{tag}{'_ls' if args.label_shift else ''}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"{label}  backbones={args.backbones}  methods={args.methods}  seeds={args.seeds}  "
          f"label_shift={args.label_shift}\nOutput: {args.out}")

    with open(args.out, "w") as fout:
        for seed in args.seeds:
            run = SeedRun(args, seed, device)
            for backbone in args.backbones:
                for method in args.methods:
                    for hp in method_grid(method, args):
                        t0 = time.time()
                        try:
                            res, status = run.run(backbone, method, hp), "ok"
                        except Exception as e:
                            res, status = {}, f"error: {type(e).__name__}: {e}"
                        rec = dict(dataset=args.dataset, label=label, backbone=backbone, method=method,
                                   seed=int(seed), hp=hp, **res, status=status,
                                   runtime_s=round(time.time() - t0, 3))
                        fout.write(json.dumps(rec) + "\n")
                        fout.flush()
                        print(f"[seed {seed}] {backbone:7s} {method:9s} {hp}  "
                              f"val={res.get('val_acc', float('nan')):.4f}  "
                              f"test={res.get('test_acc', float('nan')):.4f}  {status}", flush=True)
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
            del run
    print(f"Done. Wrote {args.out}")


CSBM_DIM, CSBM_SIGMA = 20, 1.0
CSBM_MLP = dict(hidden=32, batch_size=256, lr=1e-3, n_epochs=60)
CSBM_BCTS = dict(max_iter=1000, lr=0.01)
CSBM_SOURCE_PRIOR = {2: [0.5, 0.5], 3: [1 / 3, 1 / 3, 1 / 3]}
CSBM_SOURCE_P = {
    2: [[0.02, 0.005], [0.005, 0.02]],
    3: [[0.02, 0.005, 0.005], [0.005, 0.02, 0.005], [0.005, 0.005, 0.02]],
}


def csbm_run_one(L, n, seed, prior, P_src, P_tar, methods, device):
    set_seed(seed)
    mus = np.random.default_rng(seed).standard_normal((L, CSBM_DIM)) / np.sqrt(CSBM_DIM)
    t0 = time.time()
    data = {}
    for tag, P in (("src_tr", P_src), ("src_te", P_src), ("src_va", P_src), ("tar", P_tar)):
        data[tag] = generate_csbm(n, prior, P, CSBM_DIM, CSBM_SIGMA, mus)
    y_tr, A_tr, X_tr = data["src_tr"]
    y_va, _, X_va = data["src_va"]
    _, A_tar, X_tar = data["tar"]

    model = MLP(CSBM_DIM, L, hidden=CSBM_MLP["hidden"]).to(device)
    X, y = to_tensors(X_tr, y_tr)
    Trainer(model, device, lr=CSBM_MLP["lr"]).train(
        make_loader(X.to(device), y.to(device), batch_size=CSBM_MLP["batch_size"], shuffle=True),
        n_epochs=CSBM_MLP["n_epochs"])
    X, y = to_tensors(X_va, y_va)
    T, bias = fit_bcts(*collect_logits(model, make_loader(X, y, batch_size=256, shuffle=False), device),
                       **CSBM_BCTS)
    print(f"  [{time.time() - t0:5.1f}s] source MLP trained and calibrated (T={T:.3f})", flush=True)

    R_true = np.asarray(P_tar, dtype=float) / np.clip(np.asarray(P_src, dtype=float), 1e-12, None)
    records = []
    for name in methods:
        t1 = time.time()
        try:
            if name in ("plsa", "plsa_cal", "plsa_uncal"):
                cal = name != "plsa_uncal"
                F = predict_probs_calibrated(model, X_tar, device, T=T if cal else 1.0,
                                             bias=bias if cal else None)
                R_est = PLSA(es_check_every=20).fit(A_tr, y_tr, A_tar, F, device).get_weights()
                status = "ok"
            elif name == "pairalign":
                est = PairAlign(lam=0.0, solver="SCS").fit(A_tr, y_tr, A_tar, X_tr, X_tar, model, device)
                R_est, status = est.get_weights(), est.status
            else:
                raise ValueError(f"unknown method {name}")
            err = float(np.linalg.norm(np.triu(R_true - R_est))
                        / (np.linalg.norm(np.triu(R_true)) + 1e-12))
        except Exception as e:
            err, status = None, f"error: {type(e).__name__}: {e}"
        rec = dict(seed=int(seed), method=name, rel_error=err, status=status,
                   runtime_s=round(time.time() - t1, 3))
        print(f"  {name:11s} rel_err={err if err is None else f'{err:.4e}'}  ({status})", flush=True)
        records.append(rec)
    return records


def csbm_settings(args):
    """(setting_id, extra record fields, L, n, prior, P_src, P_tar) for each CSBM setting."""
    if args.cmd == "csbm-calib":
        P_src = CSBM_SOURCE_P[2]
        rows = []
        for prior_label, prior, romans in (("uniform", [0.5, 0.5], ["I", "II", "III", "IV"]),
                                           ("imbalanced", [0.2, 0.8], ["V", "VI", "VII", "VIII"])):
            for roman, x in zip(romans, [0.01, 0.015, 0.02, 0.025]):
                if args.settings and roman not in args.settings:
                    continue
                rows.append((f"setting_{roman}", dict(setting_label=roman, prior_label=prior_label, x=x),
                             2, 5000, prior, P_src, [[x, 0.0025], [0.0025, 0.01]]))
        return rows

    L = args.L
    prior, P_src = CSBM_SOURCE_PRIOR[L], CSBM_SOURCE_P[L]
    if args.mode == "fig1":
        if L != 2:
            raise SystemExit("fig1 uses L=2")
        rows = []
        for panel, q, p2 in (("a", 0.0025, 0.010), ("b", 0.0025, 0.015),
                             ("c", 0.0075, 0.010), ("d", 0.0075, 0.015)):
            for x in [0.010, 0.015, 0.020, 0.025, 0.030]:
                rows.append((f"fig1_L2_panel{panel}_x{x}", dict(panel=f"{panel}_x{x}"),
                             2, args.n, prior, P_src, [[x, q], [q, p2]]))
        return rows
    P_tar = ([[0.03, 0.0075], [0.0075, 0.01]] if L == 2 else
             [[0.03, 0.005, 0.0025], [0.005, 0.015, 0.001], [0.0025, 0.001, 0.01]])
    return [(f"fig2_L{L}_n{n}", dict(panel="fig2"), L, n, prior, P_src, P_tar)
            for n in [3000, 5000, 7000, 10000, 13000, 15000]]


def _cli_csbm(args, device):
    if args.out is None:
        tag = "calib_ablation" if args.cmd == "csbm-calib" else f"{args.mode}_L{args.L}"
        args.out = str(ROOT / "csbm_results" / f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"methods={args.methods}  seeds={args.seeds}\nOutput: {args.out}")
    with open(args.out, "w") as fout:
        for setting_id, extra, L, n, prior, P_src, P_tar in csbm_settings(args):
            print(f"\n=== {setting_id}  prior={prior}  P_tar={P_tar}  n={n} ===")
            for seed in args.seeds:
                print(f"[seed {seed}]")
                for rec in csbm_run_one(L, n, seed, prior, P_src, P_tar, args.methods, device):
                    rec.update(setting_id=setting_id, L=L, n=n, **extra)
                    fout.write(json.dumps(rec) + "\n")
                fout.flush()
    print(f"Done. Wrote {args.out}")


def build_parser():
    p = argparse.ArgumentParser(description="PLSA experiments: csbm, csbm-calib, real.")
    p.add_argument("--device", default="cuda", help="cuda or cpu")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("csbm", help="CSBM estimation error (Figures 1 and 2)")
    c.add_argument("--mode", choices=["fig1", "fig2"], required=True)
    c.add_argument("--L", type=int, default=2, choices=[2, 3])
    c.add_argument("--n", type=int, default=5000, help="number of nodes (fig1)")
    c.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    c.add_argument("--methods", nargs="+", default=["pairalign", "plsa"])
    c.add_argument("--out", default=None, help="output JSONL path")

    c = sub.add_parser("csbm-calib", help="CSBM calibration ablation (Table 5)")
    c.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    c.add_argument("--methods", nargs="+", default=["plsa_cal", "plsa_uncal", "pairalign"])
    c.add_argument("--settings", nargs="+", default=None, help="subset of I..VIII")
    c.add_argument("--out", default=None, help="output JSONL path")

    r = sub.add_parser("real", help="real-data benchmarks (Tables 1-4 and 6)")
    r.add_argument("--dataset", required=True, choices=list(DATASETS))
    r.add_argument("--src", default=None, help="source domain (acm/dblp, DE/ENGB, usa)")
    r.add_argument("--tar", default=None, help="target domain")
    r.add_argument("--k-labels", type=int, default=6, help="cora: number of classes (6 or 8)")
    r.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=list(BACKBONES))
    r.add_argument("--methods", nargs="+", default=list(METHOD_HPS), choices=list(METHOD_HPS))
    r.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    for name, values in GRID.items():
        r.add_argument("--" + name.replace("_", "-"), dest=name, nargs="+", type=float, default=values)
    r.add_argument("--label-shift", action="store_true",
                   help="correct label shift jointly with CSS (Appendix C.6)")
    r.add_argument("--ls-align", nargs="+", type=int, choices=[0, 1], default=[0, 1],
                   help="with --label-shift: unweighted (0) / weighted (1) feature alignment")
    r.add_argument("--ls-loss", nargs="+", type=int, choices=[0, 1], default=[0, 1],
                   help="with --label-shift: unweighted (0) / weighted (1) source loss")
    r.add_argument("--out", default=None, help="output JSONL path")
    return p


def main():
    args = build_parser().parse_args()
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    if args.cmd == "real":
        _cli_real(args, device)
    else:
        _cli_csbm(args, device)


if __name__ == "__main__":
    main()
