import argparse
import json
from collections import defaultdict

import numpy as np

BACKBONES = ["a2gnn", "specreg", "dgsda", "sagda"]
METHODS = ["plain", "plsa", "pairalign", "strurw"]


def load(paths):
    recs = []
    for path in paths:
        with open(path) as f:
            recs.extend(json.loads(line) for line in f if line.strip())
    return recs


def _mean_std(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), (x.std(ddof=1) if len(x) > 1 else 0.0)


def summarize_real(recs):
    best = {}
    for r in recs:
        if r["status"] != "ok":
            continue
        key = (r["label"], r["backbone"], r["method"], r["seed"])
        if key not in best or r["val_acc"] > best[key]["val_acc"]:
            best[key] = r

    test = defaultdict(list)
    for (label, backbone, method, _), r in sorted(best.items(), key=lambda kv: kv[0]):
        test[(label, backbone, method)].append(100 * r["test_acc"])

    for label in sorted({k[0] for k in test}):
        print(f"\n{label}  (target test accuracy %, mean +- std over seeds)")
        print(f"{'':10s}" + "".join(f"{m:>18s}" for m in METHODS))
        for b in BACKBONES:
            cells = []
            for m in METHODS:
                v = test.get((label, b, m))
                cells.append("-" if not v else "%.2f +- %.1f (%d)" % (*_mean_std(v), len(v)))
            if any(c != "-" for c in cells):
                print(f"{b:10s}" + "".join(f"{c:>18s}" for c in cells))


def summarize_csbm(recs):
    err = defaultdict(list)
    for r in recs:
        if r.get("rel_error") is not None:
            err[(r["setting_id"], r["method"])].append(r["rel_error"])
    failed = sum(r.get("rel_error") is None for r in recs)
    print(f"{'setting':28s}{'method':>12s}{'rel. error':>22s}")
    for (setting, method), v in err.items():
        print(f"{setting:28s}{method:>12s}{'%.4f +- %.4f (%d)' % (*_mean_std(v), len(v)):>22s}")
    if failed:
        print(f"{failed} runs failed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    recs = load(p.parse_args().files)
    if any("rel_error" in r for r in recs):
        summarize_csbm(recs)
    else:
        summarize_real(recs)


if __name__ == "__main__":
    main()
