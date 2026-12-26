"""Read-only dependency audit and strict model warm-up. No COCO scores here."""

import sys
from project import timestamp, REV, WEIGHTS, RESULTS, log, digest, load_model, require, save_json
import importlib.metadata as meta
import platform
import subprocess
import torch


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = {
        "time": timestamp(),
        "python": platform.python_version(),
        "os": platform.system(),
        "machine": platform.machine(),
        "venv": sys.prefix != sys.base_prefix,
        "packages": {
            name: meta.version(name)
            for name in (
                "torch",
                "torchvision",
                "numpy",
                "scipy",
                "pycocotools",
                "Pillow",
                "packaging",
                "matplotlib",
            )
        },
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "source_commit": REV,
        "weight_sha256": digest(WEIGHTS),
    }
    log(f"Python {info['python']} · virtual environment = {info['venv']}")
    for name, version in info["packages"].items():
        log(f"{name:<14} {version}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu=props.name,
            gpu_mib=props.total_memory // 2**20,
            compute_capability=list(torch.cuda.get_device_capability()),
        )
        try:
            info["driver"] = (
                subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
                )
                .strip()
                .splitlines()[0]
            )
        except (OSError, subprocess.SubprocessError):
            info["driver"] = None
        log(f"{props.name} · {info['gpu_mib']} MiB · CUDA runtime {torch.version.cuda}")
    log("Checking DETR-R50 weight SHA-256: " + info["weight_sha256"][:16])
    model, _ = load_model(device)
    info["parameters"] = sum(x.numel() for x in model.parameters())
    log(f"Strict state_dict load OK · {info['parameters']:,} parameters")
    with torch.inference_mode():
        output = model([torch.zeros((3, 224, 320), device=device)])
        shapes = {k: list(v.shape) for k, v in output.items()}
        require(
            shapes == {"pred_logits": [1, 100, 92], "pred_boxes": [1, 100, 4]},
            f"Unexpected model outputs {shapes}",
        )
        require(all(torch.isfinite(t).all().item() for t in output.values()), "Non-finite values")
    info["warmup_zero_input"] = shapes
    log("Zero input for compatibility check only: " + str(shapes))
    save_json(RESULTS / "environment.json", info)


if __name__ == "__main__":
    main()
