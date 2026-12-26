"""Evaluate either strategy with the unchanged DETR CocoEvaluator and COCOeval.
Reads recorded predictions only. Scores are never recomputed from partial classes.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path
import sys
import time
from project import (
    RESULTS,
    SOURCE,
    ANNOTATIONS,
    METRICS,
    read_json,
    save_json,
    require,
    digest,
    log,
    timestamp,
)
import numpy as np
import torch


def extract_matches(evaluator, index_map, trace):
    """Retain COCOeval's all-area, maxDets=100 assignment for IoU 0.50 and 0.75."""
    events = evaluator.eval_imgs["bbox"][-1][:, 0, :].flat
    for entry in events:
        if entry is None or not entry["dtIds"]:
            continue
        # COCO.loadRes IDs start at one for each invocation, in input order.
        positions = index_map[np.asarray(entry["dtIds"]) - 1]
        for k, thr in enumerate([0, 5]):
            trace[k, positions] = np.where(
                entry["dtIgnore"][thr], -1, entry["dtMatches"][thr]
            ).astype(np.int64)


def evaluate(directory: Path, group: str, export: bool = True):
    sys.path.insert(0, str(SOURCE))
    from datasets.coco_eval import CocoEvaluator
    from pycocotools.coco import COCO

    run = read_json(directory / "run.json")
    require("finished_at" in run, "Incomplete inference")
    require(run["settings"]["annotations_sha256"] == digest(ANNOTATIONS), "Wrong annotations")
    gt = COCO(str(ANNOTATIONS))
    evaluator = CocoEvaluator(gt, ["bbox"])
    n = run["settings"]["count"]
    expected_ids = sorted(gt.getImgIds())[:n]
    trace = np.full((2, n * 100), -2, dtype=np.int64)  # removed or invalid category
    count = no_output = seen = 0
    start = time.perf_counter()
    output_path = directory / f"predictions_{group}.jsonl.gz"
    f = gzip.open(output_path, "wt", encoding="utf8", compresslevel=3) if export else None
    log(f"{group}: original DETR CocoEvaluator · bbox · {n} images")
    try:
        for part in run["parts"]:
            path = directory / "raw" / part["file"]
            require(digest(path) == part["sha256"], "Saved predictions changed")
            with np.load(path, allow_pickle=False) as z:
                ids = z["ids"].tolist()
                require(ids == expected_ids[seen : seen + len(ids)], "Wrong evaluation IDs")
                keep = z["keep"] if group == "B" else np.ones((len(ids), 100), dtype=bool)
                tensors = {
                    key: torch.from_numpy(z[name])
                    for key, name in [("boxes", "xyxy"), ("labels", "labels"), ("scores", "scores")]
                }
                batch = {
                    i: {k: t[j, keep[j]] for k, t in tensors.items()} for j, i in enumerate(ids)
                }
            no_output += int((~keep.any(axis=1)).sum())
            count += int(keep.sum())
            if f:
                # Same preparation method as in the original repository.
                f.writelines(
                    json.dumps(obj, separators=(",", ":")) + "\n"
                    for obj in evaluator.prepare(batch, "bbox")
                )
            evaluator.update(batch)
            extract_matches(evaluator, seen * 100 + np.flatnonzero(keep), trace)
            seen += len(ids)
            if seen % 1000 == 0 or seen == n:
                log(f"{group}: {seen}/{n} images, {count:,} predictions")
    finally:
        if f:
            f.close()
    require(seen == n and count == run["predictions"][group], "Count mismatch")
    evaluator.synchronize_between_processes()
    coco = evaluator.coco_eval["bbox"]
    require(list(coco.params.imgIds) == expected_ids, "Some evaluation images were dropped")
    evaluator.accumulate()
    evaluator.summarize()
    metrics = dict(
        zip(
            METRICS + ["AR1", "AR10", "AR100", "ARs", "ARm", "ARl"],
            [100 * float(x) if x >= 0 else None for x in coco.stats],
        )
    )
    summary = dict(
        group=group,
        time=timestamp(),
        images=n,
        detections=count,
        images_no_output=no_output,
        metrics=metrics,
        evaluation_seconds=round(time.perf_counter() - start, 3),
    )
    save_json(directory / f"metrics_{group}.json", summary)
    np.savez_compressed(
        directory / f"curves_{group}.npz",
        precision=coco.eval["precision"],
        recall=coco.eval["recall"],
        scores=coco.eval["scores"],
        category_ids=coco.params.catIds,
        iou=coco.params.iouThrs,
        recall_grid=coco.params.recThrs,
        image_ids=expected_ids,
        matches=trace.reshape(2, n, 100),
    )
    with (directory / f"categories_{group}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csv_out = csv.writer(f)
        csv_out.writerow(["id", "category", "AP", "AP50", "AP75"])
        for i, cat in enumerate(coco.params.catIds):
            prec = coco.eval["precision"][:, :, i, 0, -1]
            csv_out.writerow(
                [cat, gt.cats[cat]["name"]]
                + [
                    float(100 * p[p >= 0].mean()) if (p >= 0).any() else None
                    for p in (prec, prec[0], prec[5])
                ]
            )
    log(
        group + "  " + "  ".join(f"{k}={metrics[k]:.3f}" for k in METRICS if metrics[k] is not None)
    )
    log(f"{group}: {no_output} images with no detections retained in evaluation")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group", choices=["A", "B"])
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--no-export", action="store_true", help="Skip writing gzip prediction files")
    args = ap.parse_args()
    torch.set_num_threads(2)
    target = RESULTS / ("full" if args.limit == 5000 else f"pilot_{args.limit}")
    evaluate(target, args.group, not args.no_export)
