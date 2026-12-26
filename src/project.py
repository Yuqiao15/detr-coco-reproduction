"""Project paths, portable runtime settings and validated data access."""

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime-detr"
CACHE = RUNTIME / "cache"
for variable, directory in {
    "MPLCONFIGDIR": "mpl",
    "TORCH_HOME": "torch",
    "CUDA_CACHE_PATH": "cuda",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "TRITON_CACHE_DIR": "triton",
    "PIP_CACHE_DIR": "pip",
    "XDG_CACHE_HOME": "xdg",
    "TMPDIR": "temp",
    "TMP": "temp",
    "TEMP": "temp",
}.items():
    target = CACHE / directory
    target.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(target)
for v in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "2"
os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True

REV = "29901c51d7fe8712168b8d0d64351170bc0f83e0"
SOURCE = RUNTIME / "upstream" / ("detr-" + REV)
WEIGHTS = RUNTIME / "weights" / "detr-r50-e632da11.pth"
COCO = RUNTIME / "coco"
ANNOTATIONS = COCO / "annotations" / "instances_val2017.json"
IMAGES = COCO / "val2017"
RESULTS = ROOT / "results"
EVIDENCE = ROOT / "evidence"
for d in (RESULTS, EVIDENCE):
    d.mkdir(parents=True, exist_ok=True)
PAPER = [42.0, 62.4, 44.2, 20.5, 45.8, 61.1]
METRICS = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
WEIGHT_HASH = "e632da11ec76ae67bac2f8579fbed3724e08dead7d200ca13e019b197784eadc"


def timestamp():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(out, value):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(out)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def log(message):
    print(f"[{timestamp()[11:19]}] {message}", flush=True)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_source():
    require((SOURCE / "models/detr.py").is_file(), "Run prepare.py first")
    require(digest(WEIGHTS) == WEIGHT_HASH, "Checkpoint differs from the DETR-R50 release")
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))


def load_model(device, args=None):
    """Disable only the redundant ImageNet download, then require all parameters."""
    verify_source()
    import torch
    from unittest.mock import patch
    from torchvision.models import resnet50
    from hubconf import detr_resnet50

    def offline_resnet50(*args, **kwargs):
        kwargs.pop("pretrained", None)
        return resnet50(*args, weights=None, **kwargs)

    with patch("torchvision.models.resnet50", offline_resnet50):
        if args is None:
            model, post = detr_resnet50(pretrained=False, return_postprocessor=True)
        else:
            from models import build_model

            model, criterion, processors = build_model(args)
    state = torch.load(WEIGHTS, weights_only=True, map_location="cpu")["model"]
    keys = model.load_state_dict(state, strict=True)
    require(not keys.missing_keys and not keys.unexpected_keys, "Incomplete model")
    model = model.eval().to(device)
    return (model, post) if args is None else (model, criterion, processors)


def load_metadata():
    data = read_json(ANNOTATIONS)
    images = {i["id"]: i for i in data["images"]}
    cats = {c["id"]: c["name"] for c in data["categories"]}
    require(len(images) == len(data["images"]) == 5000, "Expected 5,000 distinct val2017 image IDs")
    require(len(cats) == 80 and max(cats) == 90, "Unexpected COCO category IDs")
    return data, images, cats
