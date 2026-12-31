import argparse
import ast
import csv
import os
import random
import sys
import time
import zipfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "kaggle"), os.path.join(ROOT, "tools")]
from features import DEVICE, get_backbone
from openfake_extract import Extractor


def save(data, path, max_tiles):
    tiles = torch.zeros(len(data["label"]), max_tiles, 768, dtype=torch.half)
    for i, t in enumerate(data["tiles"]):
        tiles[i, :len(t)] = t
    torch.save(dict(feats_raw=torch.stack(data["raw"]), feats_norm=torch.stack(data["norm"]), feats_tiles=tiles,
                    n_tiles=torch.tensor([len(t) for t in data["tiles"]]), label=torch.tensor(data["label"]),
                    model=data["model"], row_id=data["row_id"], distortions=data["distortions"]), path + ".tmp")
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../datasets/ntire2026_test")
    ap.add_argument("--out", default="../datasets/openfake_tiles/ntire_test.pt")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_tiles", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="only this many images (random order)")
    opt = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(opt.data_dir, "test_labels.csv"), encoding="utf8")))
    random.Random(0).shuffle(rows)
    rows = rows[:opt.limit]
    data = {k: [] for k in ("raw", "norm", "tiles", "label", "model", "row_id", "distortions")}
    if os.path.exists(opt.out):
        d = torch.load(opt.out, weights_only=True)
        data = dict(raw=list(d["feats_raw"]), norm=list(d["feats_norm"]),
                    tiles=[t[:n] for t, n in zip(d["feats_tiles"], d["n_tiles"].tolist())], label=d["label"].tolist(),
                    model=d["model"], row_id=d["row_id"], distortions=d["distortions"])
    have = set(data["row_id"])
    todo = [r for r in rows if r["image_name"] not in have]
    print(f"{len(have)} done, {len(todo)} to do on {DEVICE}", flush=True)

    ex = Extractor(get_backbone().model, device=DEVICE, fp16=DEVICE == "cuda", batch_size=opt.batch_size, workers=2,
                   max_tiles=opt.max_tiles)
    z, t0 = zipfile.ZipFile(os.path.join(opt.data_dir, "test_images.zip")), time.time()
    for i in range(0, len(todo), 8):
        chunk = todo[i:i + 8]
        feats, ok = ex([(z.read("test_images/" + r["image_name"]), r["image_name"]) for r in chunk])
        for r, (raw, norm, tiles) in zip([r for r, good in zip(chunk, ok) if good], feats):
            data["raw"].append(raw.half())
            data["norm"].append(norm.half())
            data["tiles"].append(tiles.half())
            data["label"].append(int(r["label"]))
            data["model"].append("distorted" if r["is_distorted"] == "1" else "clean")
            data["row_id"].append(r["image_name"])
            data["distortions"].append([str(x) for x in ast.literal_eval(r["distortions"])])
        n = i + len(chunk)
        if n % 100 < 8 or n == len(todo):
            save(data, opt.out, opt.max_tiles)
            el = time.time() - t0
            print(f"{n}/{len(todo)}  {el/60:.1f} min, about {el/n*(len(todo)-n)/60:.0f} min left", flush=True)
