"""Call the original DETR evaluation entry point. Observe and save its output."""

from project import (
    COCO,
    RESULTS,
    REV,
    WEIGHT_HASH,
    load_model,
    verify_source,
    log,
    require,
    save_json,
    timestamp,
    digest,
    ANNOTATIONS,
)
import argparse
import random
import time
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=5000, help="First N validation IDs, sorted")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=2, choices=(1, 2))
    opt = ap.parse_args()
    require(1 <= opt.limit <= 5000, "Invalid number of images")
    verify_source()
    from main import get_args_parser
    from datasets import build_dataset
    from engine import evaluate
    from util.misc import collate_fn

    random.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(2)
    device = torch.device(opt.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats(device)
    opts = get_args_parser().parse_args(
        [
            "--eval",
            "--no_aux_loss",
            "--batch_size",
            str(opt.batch),
            "--device",
            str(device),
            "--coco_path",
            str(COCO),
            "--num_workers",
            "0",
        ]
    )
    model, criterion, processors = load_model(device, opts)
    ds = build_dataset("val", opts)
    require(len(ds) == 5000 and ds.ids == sorted(ds.ids), "Unexpected COCO data")
    directory = RESULTS / ("full" if opt.limit == 5000 else f"pilot_{opt.limit}")
    raw = directory / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    run = {
        "started_at": timestamp(),
        "settings": {
            "device": str(device),
            "batch": opt.batch,
            "count": opt.limit,
            "commit": REV,
            "weights_sha256": WEIGHT_HASH,
            "annotations_sha256": digest(ANNOTATIONS),
            "precision": "float32",
            "resize": [800, 1333],
            "seed": 0,
            "model": "detr_resnet50",
            "torch": torch.__version__,
            "input_order": "ascending image_id",
            "shard_size": 100,
            "entry": "facebookresearch/detr:engine.evaluate",
            "aux_loss": opts.aux_loss,
        },
        "parts": [],
    }
    log(f"DETR-R50  device={device}  eval FP32  batch={opt.batch}  images={opt.limit}")
    log(
        f"Stock engine.evaluate · val2017 · {len(ds.coco.cats)} categories · aux_loss={opts.aux_loss}"
    )
    batch_ids, arrays, first = [], {}, {}

    def observe_inputs(batch):
        samples, targets = collate_fn(batch)
        batch_ids[:] = [t["image_id"].item() for t in targets]
        if not first:
            first.update(
                image_ids=batch_ids.copy(),
                padded_input=list(samples.tensors.shape),
                transformed_hw=[t["size"].tolist() for t in targets],
            )
        return samples, targets

    def projection(_, inputs, output):
        if "projected" not in first:
            first.update(backbone=list(inputs[0].shape), projected=list(output.shape))

    def attention(_, inputs, output):
        if "attention" not in first:
            weights = output[1].detach().cpu().numpy()
            first["attention"] = list(weights.shape)
            np.savez_compressed(directory / "attention.npz", weights=weights)

    offset = 0

    def record(_, args, official):
        nonlocal offset
        output, hw = args
        logits, boxes = output["pred_logits"], output["pred_boxes"]
        require(
            logits.shape == (len(official), 100, 92) and boxes.shape == (len(official), 100, 4),
            "Unexpected DETR tensor shape",
        )
        require(batch_ids == ds.ids[offset : offset + len(official)], "Input ordering changed")
        # Never replace PostProcess. Only save its returned values and the switch for B.
        values = {
            key: torch.stack([r[source] for r in official])
            for key, source in (("scores", "scores"), ("labels", "labels"), ("xyxy", "boxes"))
        }
        values.update(
            ids=torch.tensor(batch_ids),
            hw=hw,
            logits=logits,
            boxes=boxes,
            p_empty=logits.softmax(-1)[..., -1],
            keep=logits.argmax(-1) != logits.shape[-1] - 1,
        )
        if not offset:
            first.update(
                hw=hw.tolist(),
                logits=list(logits.shape),
                boxes=list(boxes.shape),
                kept_by_B=values["keep"].sum(-1).tolist(),
            )
            save_json(directory / "first_batch.json", first)
            for k, v in first.items():
                log(f"{k:>15}: {v}")
        offset += len(official)
        for key, t in values.items():
            arrays.setdefault(key, []).append(t.detach().cpu().numpy())
        if offset % 100 and offset != opt.limit:
            return
        data = {k: np.concatenate(v) for k, v in arrays.items()}
        arrays.clear()
        require(
            np.isfinite(data["logits"]).all() and np.isfinite(data["xyxy"]).all(),
            "Non-finite model outputs",
        )
        path = raw / f"queries_{offset - len(data['ids']):04d}.npz"
        np.savez_compressed(path, **data)
        part = {
            "file": path.name,
            "sha256": digest(path),
            "n": len(data["ids"]),
            "n_A": int(data["keep"].size),
            "n_B": int(data["keep"].sum()),
        }
        run["parts"].append(part)
        save_json(directory / "run.json", run)
        log(
            f"{offset:4}/{opt.limit} images · {part['n_A']} queries · B kept {part['n_B']} in block"
        )

    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, range(opt.limit)),
        batch_size=opt.batch,
        shuffle=False,
        num_workers=0,
        collate_fn=observe_inputs,
    )
    hooks = [
        processors["bbox"].register_forward_hook(record),
        model.input_proj.register_forward_hook(projection),
        model.transformer.decoder.layers[-1].multihead_attn.register_forward_hook(attention),
    ]
    start = time.perf_counter()
    try:
        stats, _ = evaluate(model, criterion, processors, loader, ds.coco, device, directory)
    finally:
        for hook in hooks:
            hook.remove()
    require(offset == opt.limit, "Incomplete run")
    run.update(
        finished_at=timestamp(),
        wall_s=round(time.perf_counter() - start, 3),
        predictions={g: sum(p["n_" + g] for p in run["parts"]) for g in ("A", "B")},
        reference_coco_stats=stats["coco_eval_bbox"],
        peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        if device.type == "cuda"
        else None,
    )
    save_json(directory / "run.json", run)
    log(
        f"Finished {offset} images in {run['wall_s']} s, peak allocated={run['peak_allocated_mib']} MiB"
    )
    log(f"Recorded A={run['predictions']['A']}, B={run['predictions']['B']} · no extra NMS")


if __name__ == "__main__":
    main()
