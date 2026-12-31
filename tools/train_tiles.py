import argparse
import collections
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import metrics

METHODS = ["center", "both", "tiles_mean", "tiles_drop", "tiles_vote"]


def load(path):
    d = torch.load(path, weights_only=True)
    norm = lambda x: F.normalize(x.float(), dim=-1)
    tiles = norm(d["feats_tiles"])
    n = d["n_tiles"]
    mask = torch.arange(tiles.shape[1])[None] < n[:, None]
    tiles = tiles * mask[..., None]
    return dict(center=norm(d["feats_raw"]), glob=norm(d["feats_norm"]), tiles=tiles, mask=mask,
                y=d["label"].float(), model=list(d["model"]), row_id=list(d["row_id"]))


def subset(D, idx):
    return {k: (v[idx] if torch.is_tensor(v) else [v[i] for i in idx.tolist()]) for k, v in D.items()}


def cat(Ds):
    return {k: (torch.cat([D[k] for D in Ds]) if torch.is_tensor(Ds[0][k]) else sum((D[k] for D in Ds), []))
            for k in Ds[0]}


class Head(nn.Module):
    def __init__(self, method, dim=768, dropout=0.1):
        super().__init__()
        self.method = method
        n_in = {"center": 1, "both": 2, "tiles_mean": 2, "tiles_drop": 2, "tiles_vote": 1}[method]
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(dim * n_in, 1)

    def forward(self, B):
        if self.method == "center":
            return self.fc(self.drop(B["center"])).squeeze(-1)
        if self.method == "both":
            return self.fc(self.drop(torch.cat([B["center"], B["glob"]], 1))).squeeze(-1)
        if self.method in ("tiles_mean", "tiles_drop"):
            mask = B["mask"]
            if self.method == "tiles_drop" and self.training:
                n = mask.sum(1)
                keep = (torch.rand(len(n)) * n).ceil().clamp(min=1)
                rank = torch.rand(mask.shape).masked_fill(~mask, 2.0).argsort(1).argsort(1)
                mask = mask & (rank < keep[:, None])
            m = (B["tiles"] * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
            return self.fc(self.drop(torch.cat([m, B["glob"]], 1))).squeeze(-1)
        return self.fc(self.drop(B["tiles"])).squeeze(-1)

    @torch.no_grad()
    def predict(self, B):
        self.eval()
        out = self(B)
        if self.method == "tiles_vote":
            p = torch.sigmoid(out) * B["mask"]
            return (p.sum(1) / B["mask"].sum(1).clamp(min=1)).numpy()
        return torch.sigmoid(out).numpy()


def train(method, Dtr, Dva, epochs, lr, wd, bs, seed):
    torch.manual_seed(seed)
    head = Head(method)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    y = Dtr["y"]
    pos_weight = (y == 0).sum() / (y == 1).sum()
    best, best_state, best_ep = -1, None, 0
    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(len(y))
        for i in range(0, len(perm), bs):
            B = subset(Dtr, perm[i:i + bs])
            out = head(B)
            if method == "tiles_vote":
                yy = B["y"][:, None].expand_as(out)
                loss = (F.binary_cross_entropy_with_logits(out, yy, pos_weight=pos_weight, reduction="none")
                        * B["mask"]).sum() / B["mask"].sum()
            else:
                loss = F.binary_cross_entropy_with_logits(out, B["y"], pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m = metrics(Dva["y"].numpy(), head.predict(Dva))
        bal = (m["acc_real"] + m["acc_fake"]) / 2
        if bal > best:
            best, best_ep = bal, ep
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, best, best_ep


def evaluate(head, D, per_model=False):
    p, y = head.predict(D), D["y"].numpy()
    row = dict(n=len(y))
    if len(set(y)) == 2:
        m = metrics(y, p)
        row.update(ap=m["ap"], real_ok=m["acc_real"], fake_ok=m["acc_fake"], bal=(m["acc_real"] + m["acc_fake"]) / 2)
    else:
        row.update(correct=((p > .5) == y).mean())
    if per_model:
        g = collections.defaultdict(list)
        for i, mo in enumerate(D["model"]):
            g[mo].append(i)
        row["per_model"] = {mo: (int(y[idx[0]]), len(idx), ((p[idx] > .5) == y[idx[0]]).mean()) for mo, idx in g.items()}
    row["p"] = p
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", default="../datasets/openfake_tiles")
    ap.add_argument("--train", nargs="+", default=["core_train"], help="one or more feature files")
    ap.add_argument("--tests", nargs="+", default=["core_test", "reddit_test"])
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="checkpoints/tiles")
    ap.add_argument("--show_images", type=int, default=20, help="print per-image scores for test sets up to this size")
    opt = ap.parse_args()

    path = lambda n: os.path.join(opt.features_dir, f"{n}.pt")
    D = cat([load(path(t)) for t in opt.train])
    idx = torch.randperm(len(D["y"]), generator=torch.Generator().manual_seed(opt.seed))
    k = int(len(idx) * opt.val_frac)
    Dva, Dtr = subset(D, idx[:k]), subset(D, idx[k:])
    print(f"train {len(Dtr['y'])} (real {int((Dtr['y']==0).sum())}, fake {int((Dtr['y']==1).sum())})  val {len(Dva['y'])}")
    tests = {t: load(path(t)) for t in opt.tests if os.path.exists(path(t))}
    os.makedirs(opt.out_dir, exist_ok=True)

    results = {}
    for method in opt.methods:
        head, val_bal, ep = train(method, Dtr, Dva, opt.epochs, opt.lr, opt.weight_decay, opt.batch_size, opt.seed)
        torch.save(dict(method=method, state=head.state_dict()), os.path.join(opt.out_dir, f"{method}.pth"))
        results[method] = {t: evaluate(head, Dt, per_model=True) for t, Dt in tests.items()}
        print(f"[{method}] best val balanced acc {val_bal*100:.2f} at epoch {ep}")

    print(f"\n{'method':<12}" + "".join(f"{t + ' AP/bal':>22}" if "bal" in results[opt.methods[0]][t] else f"{t + ' correct':>22}"
                                   for t in tests))
    for method in opt.methods:
        cells = []
        for t in tests:
            r = results[method][t]
            cells.append(f"{r['ap']*100:9.2f} / {r['bal']*100:6.2f}" if "bal" in r else f"{r['correct']*100:16.2f}")
        print(f"{method:<12}" + "".join(f"{c:>22}" for c in cells))

    print("\nreal_ok / fake_ok at threshold 0.5")
    for method in opt.methods:
        print(f"{method:<12}" + "".join(f"{t:>14} {r['real_ok']*100:5.1f}/{r['fake_ok']*100:5.1f}" for t, r in results[method].items() if "bal" in r))

    for t in tests:
        pm = results[opt.methods[0]][t]["per_model"]
        print(f"\n{t}: % correct per source{'':<6}" + "".join(f"{m:>12}" for m in opt.methods))
        for mo, (lab, n, _) in sorted(pm.items(), key=lambda kv: (kv[1][0], -kv[1][1])):
            print(f"  {('fake ' if lab else 'real ') + mo[:24] + f' ({n})':<38}" +
                  "".join(f"{results[m][t]['per_model'][mo][2]*100:12.1f}" for m in opt.methods))
        if len(tests[t]["y"]) <= opt.show_images:
            for i, rid in enumerate(tests[t]["row_id"]):
                lab = "fake" if tests[t]["y"][i] else "real"
                print(f"    {os.path.basename(rid)[:28]:<29}{lab:<6}" +
                      "".join(f"{results[m][t]['p'][i]:12.3f}" for m in opt.methods))
