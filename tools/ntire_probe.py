import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_tiles import load

D = load("../datasets/openfake_tiles/ntire_test.pt")
y, dist = D["y"].numpy().astype(int), np.array([m == "distorted" for m in D["model"]])
mean = (D["tiles"].sum(1) / D["mask"].sum(1, keepdim=True)).numpy()
c, g = D["center"].numpy(), D["glob"].numpy()
for name, X in dict(center=c, both=np.hstack([c, g]), tiles_mean=np.hstack([mean, g])).items():
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y * 2 + dist):
        p[te] = LogisticRegression(C=10, max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    print(f"{name:<12} clean {roc_auc_score(y[~dist], p[~dist]):.3f}  distorted {roc_auc_score(y[dist], p[dist]):.3f}")

path = "../datasets/openfake_tiles/ntire_train.pt"
if os.path.exists(path):
    T = load(path)
    yt, tm, tc, tg = T["y"].numpy().astype(int), (T["tiles"].sum(1) / T["mask"].sum(1, keepdim=True)).numpy(), T["center"].numpy(), T["glob"].numpy()
    aug = np.array([m.endswith("-aug") for m in T["model"]])
    print("\ntrained on ntire_train (10,000 images), scored on the test set | 5-fold CV inside ntire_train")
    for name, X, Xt in (("center", tc, c), ("both", np.hstack([tc, tg]), np.hstack([c, g])),
                        ("tiles_mean", np.hstack([tm, tg]), np.hstack([mean, g]))):
        fit = lambda a, b: LogisticRegression(C=10, max_iter=2000).fit(a, b)
        p, q = fit(X, yt).predict_proba(Xt)[:, 1], np.zeros(len(yt))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, yt * 2 + aug):
            q[te] = fit(X[tr], yt[tr]).predict_proba(X[te])[:, 1]
        print(f"{name:<12} clean {roc_auc_score(y[~dist], p[~dist]):.3f}  distorted {roc_auc_score(y[dist], p[dist]):.3f}"
              f"   |   clean {roc_auc_score(yt[~aug], q[~aug]):.3f}  distorted {roc_auc_score(yt[aug], q[aug]):.3f}")
