import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
read = lambda n: open(os.path.join(HERE, n), encoding="utf8").read()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


setup = [c for c in json.loads(read("openfake_tiles.ipynb"))["cells"] if c["cell_type"] == "code"][:3]
cells = [
    md("""
# Trích đặc trưng CLIP từ NTIRE 2026
"""),
    *setup,
    code("%%writefile openfake_extract.py\n" + read("openfake_extract.py")),
    code("%%writefile ntire_extract.py\n" + read("ntire_extract.py")),
    code("""
import clip, torch
from openfake_extract import Extractor
from ntire_extract import run_test, run_train

PER_CLASS = 5000
AUG_FRAC = 0.5

model, _ = clip.load("ViT-L/14", device="cpu")
model = model.float().eval().cuda()
extractor = Extractor(model, device="cuda", fp16=True, batch_size=128, workers=4, max_tiles=16)
OUT = "/kaggle/working/ntire_features"
os.makedirs(OUT, exist_ok=True)
"""),
    code("run_test(extractor, OUT)"),
    code("run_train(extractor, OUT, per_class=PER_CLASS, aug_frac=AUG_FRAC)"),
    code("""
import collections
for n in ("ntire_test", "ntire_train"):
    d = torch.load(f"{OUT}/{n}.pt")
    print(n, len(d["label"]), collections.Counter(zip(d["model"], d["label"].tolist())),
          "| tiles/image", round(d["n_tiles"].float().mean().item(), 1))
!cd /kaggle/working && zip -qr -0 ntire_features.zip ntire_features && ls -lh ntire_features.zip
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"},
                                   "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "ntire_features.ipynb")
json.dump(nb, open(out, "w", encoding="utf8"), indent=1, ensure_ascii=False)
print("wrote", out)
