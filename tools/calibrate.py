import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import average_precision_score
from train_tiles import METHODS, Head, load, subset


def scores(heads, D):
    return {m: h.predict(D) for m, h in heads.items()}


def pick(p, y, objective, max_fpr=0.05):
    cands = np.unique(np.concatenate([p, [0.5]]))
    real, fake = p[y == 0], p[y == 1]
    best_t, best = 0.5, -1
    for t in cands:
        fpr = (real > t).mean()
        tpr = (fake > t).mean()
        if objective == "bal":
            v = (1 - fpr + tpr) / 2
        else:
            v = tpr if fpr <= max_fpr else -1
        if v > best:
            best, best_t = v, t
    return float(best_t)


def report(p, y, t):
    if len(set(y)) == 2:
        r, f = (p[y == 0] <= t).mean(), (p[y == 1] > t).mean()
        return f"real {r*100:5.1f}  fake {f*100:5.1f}  bal {(r+f)/2*100:5.1f}"
    return f"{'detected' if y[0] else 'correct'} {((p > t) == y[0]).mean()*100:5.1f}%"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", default="../datasets/openfake_tiles")
    ap.add_argument("--ckpt_dir", default="checkpoints/tiles")
    ap.add_argument("--methods", nargs="+", default=["tiles_mean"], choices=METHODS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--max_fpr", type=float, default=0.02, help="target false-positive rate for the 'fpr' objective")
    ap.add_argument("--extra_tests", nargs="*", default=[],
                    help="additional feature files to report on (skipped if missing)")
    opt = ap.parse_args()
    path = lambda n: os.path.join(opt.features_dir, f"{n}.pt")

    heads = {}
    for m in opt.methods:
        h = Head(m)
        h.load_state_dict(torch.load(os.path.join(opt.ckpt_dir, f"{m}.pth"), weights_only=True)["state"])
        heads[m] = h

    D = load(path("core_train"))
    idx = torch.randperm(len(D["y"]), generator=torch.Generator().manual_seed(opt.seed))
    Dval = subset(D, idx[:int(len(idx) * opt.val_frac)])
    del D
    R = load(path("reddit_test"))
    ridx = torch.randperm(len(R["y"]), generator=torch.Generator().manual_seed(123))
    Rcal, Rtest = subset(R, ridx[:len(ridx) // 2]), subset(R, ridx[len(ridx) // 2:])
    tests = {"core_test": load(path("core_test")), "reddit(other half)": Rtest}
    for t in opt.extra_tests:
        if os.path.exists(path(t)):
            tests[t] = load(path(t))

    cal = {"trainval": (scores(heads, Dval), Dval["y"].numpy()), "reddit_cal": (scores(heads, Rcal), Rcal["y"].numpy())}
    tsc = {t: (scores(heads, Dt), Dt["y"].numpy()) for t, Dt in tests.items()}

    for m in cal["trainval"][0]:
        print(f"\n===== {m}   (AP is threshold-free: " +
              ", ".join(f"{t} {average_precision_score(y, P[m])*100:.2f}" for t, (P, y) in tsc.items() if len(set(y)) == 2) + ")")
        rules = [("default 0.5", 0.5)]
        for src, (P, y) in cal.items():
            rules.append((f"{src}/bal", pick(P[m], y, "bal")))
            rules.append((f"{src}/fpr{opt.max_fpr*100:g}", pick(P[m], y, "fpr", opt.max_fpr)))
        for name, t in rules:
            print(f"  {name:<20} t={t:.3f}")
            for tn, (P, y) in tsc.items():
                print(f"      {tn:<20} {report(P[m], y, t)}")
