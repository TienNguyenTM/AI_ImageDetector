import hashlib
import io
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
import torch
import torchvision.transforms as T
from huggingface_hub import HfFileSystem
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None

REPO = "datasets/ComplexDataLab/OpenFake"
MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]
TO_TENSOR = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
CROP = T.CenterCrop(224)
RESIZE = T.Resize(256, interpolation=T.InterpolationMode.BICUBIC, antialias=True)


def jpeg_quality(row_id):
    return 75 + int(hashlib.md5(row_id.encode()).hexdigest(), 16) % 21


def tile_boxes(W, H, max_tiles=16, size=224):
    xs, ys = list(range(0, W - size + 1, size)), list(range(0, H - size + 1, size))
    if not xs or not ys:
        return []
    nx = min(len(xs), max(1, round((max_tiles * len(xs) / len(ys)) ** 0.5)))
    ny = min(len(ys), max(1, max_tiles // nx))
    nx = min(len(xs), max(1, max_tiles // ny))
    pick = lambda vals, n: [vals[round(i * (len(vals) - 1) / max(n - 1, 1))] for i in range(n)]
    return [(x, y) for y in pick(ys, ny) for x in pick(xs, nx)]


def preprocess(img_bytes, row_id, max_tiles=0):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(img_bytes))).convert("RGB")
    raw = TO_TENSOR(CROP(img))
    small = RESIZE(img)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=jpeg_quality(row_id))
    norm = TO_TENSOR(CROP(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")))
    if max_tiles <= 0:
        return raw, norm, None
    boxes = tile_boxes(*img.size, max_tiles=max_tiles)
    tiles = torch.stack([TO_TENSOR(img.crop((x, y, x + 224, y + 224))) for x, y in boxes]) if boxes \
        else raw[None]
    return raw, norm, tiles


class Extractor:
    def __init__(self, model, device="cuda", fp16=True, batch_size=32, workers=4, max_tiles=0):
        self.model, self.device, self.fp16, self.max_tiles = model, device, fp16, max_tiles
        self.batch_size, self.pool = batch_size, ThreadPoolExecutor(workers)

    @torch.no_grad()
    def encode(self, x):
        out = []
        for b in torch.split(x, self.batch_size):
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16 and self.device == "cuda"):
                out.append(self.model.encode_image(b.to(self.device)).float().cpu())
        return torch.cat(out)

    def __call__(self, items):
        prepped = list(self.pool.map(lambda it: self._safe(*it), items))
        ok = [p is not None for p in prepped]
        prepped = [p for p in prepped if p is not None]
        if not prepped:
            return [], ok
        crops, spans = [], []
        for raw, norm, tiles in prepped:
            parts = [raw[None], norm[None]] + ([tiles] if tiles is not None else [])
            spans.append(sum(len(p) for p in parts))
            crops += parts
        feats = self.encode(torch.cat(crops)).split(spans)
        return [(f[0], f[1], f[2:] if self.max_tiles > 0 else None) for f in feats], ok

    def _safe(self, img_bytes, row_id):
        try:
            return preprocess(img_bytes, row_id, self.max_tiles)
        except Exception as e:
            print(f"  skip {row_id}: {e}")
            return None


def cap_key(model, caps):
    """Match a model name to its key in caps (exact name or longest 'prefix*')."""
    if model in caps:
        return model
    hits = [k for k in caps if k.endswith("*") and model.startswith(k[:-1])]
    return max(hits, key=len) if hits else model


def wanted(label, model, caps, counts, default_fake, default_real):
    key = cap_key(model, caps)
    cap = caps.get(key, default_fake if label == "fake" else default_real)
    return counts[key] < cap


def run_job(name, config, split, caps, extractor, out_dir, default_fake=0, default_real=0,
            max_gb=50.0, min_rows_per_rg=1, seed=0, max_shards=None, save_every=500,
            split_model_by_label=False):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}.pt")
    state_path = os.path.join(out_dir, f"{name}.state.json")

    data = dict(feats_raw=[], feats_norm=[], feats_tiles=[], label=[], model=[], row_id=[])
    if os.path.exists(out_path):
        old = torch.load(out_path, weights_only=True)
        data["feats_raw"], data["feats_norm"] = list(old["feats_raw"].unbind(0)), list(old["feats_norm"].unbind(0))
        if "feats_tiles" in old:
            data["feats_tiles"] = [t[:n] for t, n in zip(old["feats_tiles"].unbind(0), old["n_tiles"].tolist())]
        data["label"], data["model"], data["row_id"] = old["label"].tolist(), list(old["model"]), list(old["row_id"])
    state = json.load(open(state_path)) if os.path.exists(state_path) else dict(done=[], gb=0.0)
    done = set(state["done"])
    counts = Counter(cap_key(m, caps) for m in data["model"])
    have = set(data["row_id"])

    fs = HfFileSystem()
    shards = sorted(fs.glob(f"{REPO}/{config}/{split}-*.parquet"))
    random.Random(seed).shuffle(shards)
    if max_shards:
        shards = shards[:max_shards]
    print(f"[{name}] {len(shards)} shards, already have {len(data['row_id'])} images")

    def save():
        out = {k: data[k] for k in ("model", "row_id")}
        if data["feats_raw"]:
            out["feats_raw"] = torch.stack(data["feats_raw"]).half()
            out["feats_norm"] = torch.stack(data["feats_norm"]).half()
        if data["feats_tiles"]:
            k = max(len(t) for t in data["feats_tiles"])
            tiles = torch.zeros(len(data["feats_tiles"]), k, 768, dtype=torch.half)
            for i, t in enumerate(data["feats_tiles"]):
                tiles[i, :len(t)] = t.half()
            out["feats_tiles"] = tiles
            out["n_tiles"] = torch.tensor([len(t) for t in data["feats_tiles"]])
        out["label"] = torch.tensor(data["label"], dtype=torch.long)
        torch.save(out, out_path)
        json.dump(dict(done=sorted(done), gb=state["gb"]), open(state_path, "w"))

    def all_full():
        listed_full = all(counts[m] >= c for m, c in caps.items())
        return listed_full and default_fake == 0 and default_real == 0

    t0, since_save = time.time(), 0
    for shard in shards:
        if all_full() or state["gb"] >= max_gb:
            break
        f = fs.open(shard, block_size=2 << 20)
        pf = pq.ParquetFile(f)
        meta = pf.metadata
        cols = pf.read(columns=["label", "model"])
        labels, models = cols.column("label").to_pylist(), cols.column("model").to_pylist()
        if split_model_by_label:
            models = [f"{m}-{l}" for m, l in zip(models, labels)]
        start = 0
        for rg in range(meta.num_row_groups):
            n = meta.row_group(rg).num_rows
            key = f"{shard}#{rg}"
            idx = [i for i in range(start, start + n)
                   if wanted(labels[i], models[i], caps, counts, default_fake, default_real)]
            start += n
            if key in done or len(idx) < min_rows_per_rg:
                continue
            tab = pf.read_row_group(rg, columns=["image", "label", "model", "row_id"])
            state["gb"] += sum(meta.row_group(rg).column(c).total_compressed_size
                               for c in range(meta.row_group(rg).num_columns)) / 1e9
            items, info = [], []
            base = start - n
            imgs, rids = tab.column("image").to_pylist(), tab.column("row_id").to_pylist()
            for i in idx:
                j = i - base
                if rids[j] in have or not wanted(labels[i], models[i], caps, counts, default_fake, default_real):
                    continue
                counts[cap_key(models[i], caps)] += 1
                items.append((imgs[j]["bytes"], rids[j]))
                info.append((labels[i], models[i], rids[j]))
            feats, ok = extractor(items)
            k = 0
            for (lab, mod, rid), good in zip(info, ok):
                if not good:
                    counts[cap_key(mod, caps)] -= 1
                    continue
                fr, fn, ft = feats[k]
                data["feats_raw"].append(fr)
                data["feats_norm"].append(fn)
                if ft is not None:
                    data["feats_tiles"].append(ft)
                data["label"].append(int(lab == "fake"))
                data["model"].append(mod)
                data["row_id"].append(rid)
                have.add(rid)
                k += 1
            done.add(key)
            since_save += len(items)
            if since_save >= save_every:
                save()
                since_save = 0
            el = time.time() - t0
            print(f"[{name}] {os.path.basename(shard)} rg{rg}: +{len(items)}  total {len(data['row_id'])}"
                  f"  fetched {state['gb']:.1f}GB  {el/60:.1f}min", flush=True)
            if all_full() or state["gb"] >= max_gb:
                break
    save()
    print(f"[{name}] DONE: {len(data['row_id'])} images, fetched {state['gb']:.1f}GB")
    for m, c in Counter(data["model"]).most_common():
        print(f"   {c:6d}  {m}")
    return out_path
