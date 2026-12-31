import argparse
import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools"), os.path.join(ROOT, "kaggle")]
from features import DEVICE, EVAL_TRANSFORM, get_backbone, list_images, load_fc
from openfake_extract import Extractor, tile_boxes
from train_tiles import Head


def tile_batch(raw, norm, tiles):
    n = lambda x: F.normalize(x.float(), dim=-1)
    return dict(center=n(raw)[None], glob=n(norm)[None], tiles=n(tiles)[None],
                mask=torch.ones(1, len(tiles), dtype=torch.bool))


def tile_probs(head, B):
    k = B["tiles"].shape[1]
    one = dict(center=B["center"].expand(k, -1), glob=B["glob"].expand(k, -1), tiles=B["tiles"][0][:, None],
               mask=torch.ones(k, 1, dtype=torch.bool))
    return head.predict(one)


def draw_heatmap(img, probs, max_tiles, path):
    boxes = tile_boxes(*img.size, max_tiles=max_tiles)
    if not boxes:
        return False
    layer = Image.new("RGBA", img.size)
    d = ImageDraw.Draw(layer)
    for (x, y), p in zip(boxes, probs):
        color = (int(255 * p), int(255 * (1 - p)), 0)
        d.rectangle([x, y, x + 223, y + 223], fill=color + (80,), outline=color + (255,), width=4)
        d.text((x + 10, y + 10), f"{p:.2f}", fill=(255, 255, 255, 255), font_size=36, stroke_width=3,
               stroke_fill=(0, 0, 0, 255))
    Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB").save(path, quality=90)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="image files or folders")
    parser.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "tiles", "tiles_mean.pth"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--heatmap", metavar="DIR", help="save the image with per-tile scores here "
                                                         "(red = AI, green = real; tiles_mean, tiles_drop, tiles_vote)")
    parser.add_argument("--max_tiles", type=int, default=16)
    opt = parser.parse_args()

    ck = torch.load(opt.ckpt, map_location="cpu", weights_only=True)
    head = None
    if "method" in ck:
        head = Head(ck["method"])
        head.load_state_dict(ck["state"])
        head.eval()
    else:
        fc = load_fc(opt.ckpt)
    if opt.heatmap:
        if head is None or head.method not in ("tiles_mean", "tiles_drop", "tiles_vote"):
            parser.error("--heatmap needs a tiles_mean, tiles_drop or tiles_vote checkpoint")
        os.makedirs(opt.heatmap, exist_ok=True)

    backbone = get_backbone()
    ex = Extractor(backbone.model, device=DEVICE, fp16=False, batch_size=8, workers=1, max_tiles=opt.max_tiles)
    images = [p for path in opt.paths for p in ([path] if os.path.isfile(path) else list_images(path))]
    print(f"{'prob_fake':>9}  {'label':<5}  path")
    for p in images:
        if head is None:
            with torch.no_grad():
                x = EVAL_TRANSFORM(Image.open(p).convert("RGB"))[None].to(DEVICE)
                prob = torch.sigmoid(fc(backbone(x, return_feature=True).float().cpu())).item()
        else:
            with open(p, "rb") as f:
                feats, ok = ex([(f.read(), os.path.abspath(p))])
            if not ok[0]:
                continue
            B = tile_batch(*feats[0])
            prob = float(head.predict(B)[0])
            if opt.heatmap:
                img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                out = os.path.join(opt.heatmap, os.path.splitext(os.path.basename(p))[0] + "_heatmap.jpg")
                if not draw_heatmap(img, tile_probs(head, B), opt.max_tiles, out):
                    print(f"  {p}: smaller than 224 px, no heatmap")
        print(f"{prob:9.4f}  {'FAKE' if prob > opt.threshold else 'REAL':<5}  {p}", flush=True)
