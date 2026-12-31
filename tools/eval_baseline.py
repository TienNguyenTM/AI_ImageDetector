import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import load_fc, metrics

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", default="../datasets/openfake_tiles")
    ap.add_argument("--ckpt", default="pretrained_weights/fc_weights.pth")
    ap.add_argument("--tests", nargs="+", default=["core_test", "reddit_test"])
    opt = ap.parse_args()

    fc = load_fc(opt.ckpt)
    for t in opt.tests:
        d = torch.load(os.path.join(opt.features_dir, f"{t}.pt"), weights_only=True)
        with torch.no_grad():
            p = torch.sigmoid(fc(d["feats_raw"].float())).flatten().numpy()
        m = metrics(d["label"].numpy(), p)
        print(f"{t:<12} AP {m['ap']*100:.1f}  Acc {(m['acc_real'] + m['acc_fake'])/2*100:.1f}")
