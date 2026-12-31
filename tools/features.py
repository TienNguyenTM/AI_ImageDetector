import os
import sys

import numpy as np
import torch
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import get_model

MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EXTS = (".png", ".jpg", ".jpeg", ".jfif", ".bmp", ".webp")

EVAL_TRANSFORM = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


def list_images(folder):
    out = []
    for r, _, files in os.walk(folder):
        out += [os.path.join(r, f) for f in sorted(files) if f.lower().endswith(EXTS)]
    return out


_backbone = None


def get_backbone(arch="CLIP:ViT-L/14"):
    global _backbone
    if _backbone is None:
        _backbone = get_model(arch).float().eval().to(DEVICE)
    return _backbone


def load_fc(ckpt):
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    fc = torch.nn.Linear(state["weight"].shape[1], 1)
    fc.load_state_dict(state)
    return fc.eval()


def metrics(y_true, y_pred):
    from sklearn.metrics import average_precision_score
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ap = average_precision_score(y_true, y_pred)
    r = ((y_pred[y_true == 0] <= 0.5).mean())
    f = ((y_pred[y_true == 1] > 0.5).mean())
    return dict(ap=ap, acc_real=r, acc_fake=f)
