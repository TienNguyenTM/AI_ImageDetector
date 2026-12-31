import ast
import csv
import io
import os
import random
import time
import zipfile

import numpy as np
import torch
from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image, ImageEnhance, ImageFilter

REPO = "deepfakesMSU/NTIRE-RobustAIGenDetection-"
KEYS = ("raw", "norm", "tiles", "label", "model", "row_id", "distortions")


def distort(img_bytes, rng):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    names = rng.sample(["downscale", "jpeg", "blur", "noise", "brightness", "color", "crop"], rng.randint(1, 3))
    for n in names:
        w, h = img.size
        if n == "downscale":
            s = rng.uniform(0.3, 0.9)
            img = img.resize((max(64, int(w * s)), max(64, int(h * s))), Image.BICUBIC)
        elif n == "jpeg":
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=rng.randint(30, 90))
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        elif n == "blur":
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 2.5)))
        elif n == "noise":
            a = np.asarray(img, dtype=np.float32)
            a = a + np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(3, 20), a.shape)
            img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        elif n == "brightness":
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.6, 1.5))
        elif n == "color":
            img = ImageEnhance.Color(img).enhance(rng.uniform(0.4, 1.8))
        elif n == "crop":
            s = rng.uniform(0.5, 0.9)
            cw, ch = int(w * s), int(h * s)
            x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
            img = img.crop((x, y, x + cw, y + ch))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue(), names


def load_data(path):
    if not os.path.exists(path):
        return {k: [] for k in KEYS}
    d = torch.load(path, weights_only=True)
    return dict(raw=list(d["feats_raw"].unbind(0)), norm=list(d["feats_norm"].unbind(0)),
                tiles=[t[:n] for t, n in zip(d["feats_tiles"].unbind(0), d["n_tiles"].tolist())],
                label=d["label"].tolist(), model=d["model"], row_id=d["row_id"], distortions=d["distortions"])


def save_data(data, path, max_tiles):
    tiles = torch.zeros(len(data["label"]), max_tiles, 768, dtype=torch.half)
    for i, t in enumerate(data["tiles"]):
        tiles[i, :len(t)] = t
    torch.save(dict(feats_raw=torch.stack(data["raw"]), feats_norm=torch.stack(data["norm"]), feats_tiles=tiles,
                    n_tiles=torch.tensor([len(t) for t in data["tiles"]]), label=torch.tensor(data["label"]),
                    model=data["model"], row_id=data["row_id"], distortions=data["distortions"]), path + ".tmp")
    os.replace(path + ".tmp", path)


def run(z, todo, prefix, extractor, out, save_every=1000, chunk=32, aug_frac=0.0):
    data = load_data(out)
    have = set(data["row_id"])
    todo = [t for t in todo if t[0] not in have]
    print(f"[{os.path.basename(out)}] {len(have)} done, {len(todo)} to do", flush=True)
    t0, last = time.time(), 0
    for i in range(0, len(todo), chunk):
        part, items, info = todo[i:i + chunk], [], []
        for name, label, model, dist in part:
            b, rng = z.read(prefix + name), random.Random(name)
            if rng.random() < aug_frac:
                b, dist = distort(b, rng)
                model += "-aug"
            items.append((b, name))
            info.append((name, label, model, dist))
        feats, ok = extractor(items)
        for (name, label, model, dist), (raw, norm, tiles) in zip([x for x, good in zip(info, ok) if good], feats):
            for k, v in zip(KEYS, (raw.half(), norm.half(), tiles.half(), label, model, name, list(dist))):
                data[k].append(v)
        n = i + len(part)
        if n - last >= save_every or n == len(todo):
            save_data(data, out, extractor.max_tiles)
            last, el = n, time.time() - t0
            print(f"  {n}/{len(todo)}  {el / 60:.1f} min, about {el / n * (len(todo) - n) / 60:.0f} min left", flush=True)
    return out


def run_test(extractor, out_dir, limit=None):
    repo = REPO + "test-public"
    rows = list(csv.DictReader(open(hf_hub_download(repo, "test_labels.csv", repo_type="dataset"), encoding="utf8")))
    todo = [(r["image_name"], int(r["label"]), "distorted" if r["is_distorted"] == "1" else "clean",
             [str(x) for x in ast.literal_eval(r["distortions"])]) for r in rows][:limit]
    z = zipfile.ZipFile(hf_hub_download(repo, "test_images.zip", repo_type="dataset"))
    return run(z, todo, "test_images/", extractor, os.path.join(out_dir, "ntire_test.pt"))


def run_train(extractor, out_dir, per_class=5000, shard=0, aug_frac=0.5):
    f = HfFileSystem().open(f"datasets/{REPO}train/shard_{shard}.zip", block_size=32 << 20, cache_type="readahead")
    z = zipfile.ZipFile(f)
    prefix = f"shard_{shard}/images/"
    label = {r["image_name"]: int(r["label"])
             for r in csv.DictReader(io.TextIOWrapper(z.open(f"shard_{shard}/labels.csv"), encoding="utf8"))}
    left, todo = {0: per_class, 1: per_class}, []
    for m in sorted(z.infolist(), key=lambda m: m.header_offset):
        name = m.filename[len(prefix):] if m.filename.startswith(prefix) else ""
        if name in label and left[label[name]] > 0:
            left[label[name]] -= 1
            todo.append((name, label[name], "ntire-fake" if label[name] else "ntire-real", []))
    print(f"shard {shard}: {len(label)} images, using {len(todo)}")
    return run(z, todo, prefix, extractor, os.path.join(out_dir, "ntire_train.pt"), aug_frac=aug_frac)
