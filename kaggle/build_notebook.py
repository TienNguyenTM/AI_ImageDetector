import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
module_src = open(os.path.join(HERE, "openfake_extract.py"), encoding="utf8").read()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# Trích đặc trưng CLIP từ OpenFake v2
"""),
    code("""
import subprocess, sys
probe = subprocess.run([sys.executable, "-c",
    "import torch; cc = torch.cuda.get_device_capability(0); "
    "print(f'sm_{cc[0]}{cc[1]}', torch.__version__, ' '.join(torch.cuda.get_arch_list()))"],
    capture_output=True, text=True)
print(probe.stdout or probe.stderr)
arch, *rest = (probe.stdout or "none").split()
if arch.startswith("sm_") and arch not in probe.stdout.split(maxsplit=2)[-1]:
    print(f"PyTorch has no kernels for {arch}; installing torch 2.4.1 (cu118) ...")
    !pip install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
else:
    print("PyTorch supports this GPU")
"""),
    code("""
!pip install -q ftfy regex git+https://github.com/openai/CLIP.git
!pip install -q -U "huggingface_hub>=0.25" pyarrow
"""),
    code("""
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded from Kaggle secrets")
except Exception as e:
    print("No HF_TOKEN secret (continuing anonymously):", e)

import torch
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
"""),
    code("%%writefile openfake_extract.py\n" + module_src),
    code("""
import clip, torch
from openfake_extract import Extractor, run_job

MAX_TILES = 16

model, _ = clip.load("ViT-L/14", device="cpu")
model = model.float().eval().cuda()
extractor = Extractor(model, device="cuda", fp16=True, batch_size=128, workers=4, max_tiles=MAX_TILES)
OUT = "/kaggle/working/features_tiles"
"""),
    code("""
JOBS = [
    dict(name="reddit_test", config="reddit", split="test",
         caps={"reddit-real": 1500, "reddit-fake": 1500}, split_model_by_label=True, max_gb=30),
    dict(name="core_test", config="core", split="test",
         caps={"docci": 1500, "imagenet": 1500,
               "gpt-image*": 700, "nano-banana*": 500, "midjourney*": 300},
         default_fake=100, default_real=0, max_gb=70),
    dict(name="core_train", config="core", split="train",
         caps={"pexels": 3750, "laion": 3750,
               "gpt-image*": 1500, "nano-banana*": 1500, "imagen*": 1000,
               "midjourney*": 600, "dalle*": 600, "flux*": 600, "ideogram*": 400,
               "grok*": 250, "sd-3.5": 250, "sdxl": 200, "sd-2.1": 200, "sd-1.5": 200},
         default_fake=25, default_real=0, max_gb=250, save_every=1500),
]
"""),
    code("""
for job in JOBS:
    run_job(extractor=extractor, out_dir=OUT, **job)
"""),
    code("""
import torch, glob, collections
for p in sorted(glob.glob(f"{OUT}/*.pt")):
    d = torch.load(p)
    c = collections.Counter(d["model"])
    print(f"{os.path.basename(p)}: {len(d['model'])} images, real={int((d['label']==0).sum())} fake={int((d['label']==1).sum())}")
    print("   ", dict(c.most_common(12)))
    if "n_tiles" in d:
        print(f"    tiles/image: mean {d['n_tiles'].float().mean():.1f}, min {int(d['n_tiles'].min())}, max {int(d['n_tiles'].max())}")
!cd /kaggle/working && zip -qr -0 openfake_tiles.zip features_tiles && ls -lh openfake_tiles.zip
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"},
                                   "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "openfake_tiles.ipynb")
json.dump(nb, open(out, "w", encoding="utf8"), indent=1, ensure_ascii=False)
print("wrote", out)
