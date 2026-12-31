import argparse
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import load_fc
from train_tiles import METHODS, Head, load


def auc_ci(y, p, n=1000):
    rng, v = np.random.default_rng(0), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            v.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(v, [2.5, 97.5])
    return f"{roc_auc_score(y, p):.4f} [{lo:.3f}, {hi:.3f}]"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="../datasets/openfake_tiles/ntire_test.pt")
    ap.add_argument("--ckpt_dir", default="checkpoints/tiles")
    ap.add_argument("--paper_ckpt", default="pretrained_weights/fc_weights.pth")
    opt = ap.parse_args()

    raw, D = torch.load(opt.features, weights_only=True), load(opt.features)
    y, dist = D["y"].numpy().astype(int), np.array([m == "distorted" for m in D["model"]])
    P = {}
    with torch.no_grad():
        P["paper"] = torch.sigmoid(load_fc(opt.paper_ckpt)(raw["feats_raw"].float())).flatten().numpy()
    for m in METHODS:
        h = Head(m)
        h.load_state_dict(torch.load(os.path.join(opt.ckpt_dir, f"{m}.pth"), weights_only=True)["state"])
        P[m] = h.predict(D)

    print(f"{len(y)} images: clean real/fake {(~dist & (y == 0)).sum()}/{(~dist & (y == 1)).sum()}, "
          f"distorted {(dist & (y == 0)).sum()}/{(dist & (y == 1)).sum()}")
    print(f"\n{'ROC AUC':<12}{'clean':>26}{'robust (distorted)':>26}{'all':>26}")
    for m, p in P.items():
        print(f"{m:<12}{auc_ci(y[~dist], p[~dist]):>26}{auc_ci(y[dist], p[dist]):>26}{auc_ci(y, p):>26}")

    for t in (0.5, 0.77):
        print(f"\nthreshold {t}: % real correct / % fake detected / balanced acc")
        for m, p in P.items():
            cells = []
            for s in (~dist, dist):
                r, f = (p[s & (y == 0)] <= t).mean() * 100, (p[s & (y == 1)] > t).mean() * 100
                cells.append(f"{r:6.1f} /{f:6.1f} /{(r + f) / 2:6.1f}")
            print(f"{m:<12} clean {cells[0]}    distorted {cells[1]}")

    show = ["center", "both", "tiles_mean", "tiles_drop"]
    print("\nAUC on images whose distortion chain contains X (chains mix 1-5 distortions, so effects overlap)")
    print(f"{'':<30}{'real/fake':>10}" + "".join(f"{m:>12}" for m in show))
    names = sorted({d for ds in raw["distortions"] for d in ds})
    for d in sorted(names, key=lambda d: -sum(d in ds for ds in raw["distortions"])):
        s = np.array([d in ds for ds in raw["distortions"]])
        if min((y[s] == 0).sum(), (y[s] == 1).sum()) >= 15:
            print(f"{d:<30}{f'{(y[s] == 0).sum()}/{(y[s] == 1).sum()}':>10}" +
                  "".join(f"{roc_auc_score(y[s], P[m][s]):12.3f}" for m in show))
