"""Audit the two exports and the original DETR evaluation. No new metric implementation."""

from project import (
    RESULTS,
    METRICS,
    PAPER,
    require,
    read_json,
    save_json,
    load_metadata,
    log,
    timestamp,
    digest,
)
import argparse
import csv
import gzip
import numpy as np


def report(directory):
    run = read_json(directory / "run.json")
    n = run["settings"]["count"]
    meta, images, cats = load_metadata()
    a, b = [read_json(directory / f"metrics_{g}.json") for g in "AB"]
    ma, mb = a["metrics"], b["metrics"]
    ref = np.array(run["reference_coco_stats"])
    measured = np.array([v / 100 if v is not None else -1 for v in ma.values()])
    err = float(np.max(np.abs(measured - ref)))
    np.testing.assert_allclose(measured, ref, rtol=0, atol=1e-10)
    log(f"COCOeval · all 12 A statistics vs. engine.evaluate · max error = {err:.2g}")
    curves = [np.load(directory / f"curves_{g}.npz", allow_pickle=False) for g in "AB"]
    ids = curves[0]["image_ids"]
    np.testing.assert_array_equal(ids, curves[1]["image_ids"])
    require(ids.tolist() == sorted(images)[:n], "ID sequence differs from val2017")
    for curve in curves:
        np.testing.assert_array_equal(curve["category_ids"], sorted(cats))
        np.testing.assert_allclose(curve["iou"][[0, 5]], [0.5, 0.75])
    log(f"A and B share all {n} image IDs and 80 category IDs")
    raw = {k: [] for k in ("scores", "keep", "p_empty", "labels", "ids", "xyxy")}
    for part in run["parts"]:
        path = directory / "raw" / part["file"]
        require(digest(path) == part["sha256"], f"Changed raw data: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            for key in raw:
                raw[key].append(data[key])
            np.testing.assert_array_equal(data["logits"].argmax(-1) != 91, data["keep"])
    data = {k: np.concatenate(v, axis=0) for k, v in raw.items()}
    np.testing.assert_array_equal(data["ids"], ids)
    keep = data["keep"]
    require(a["detections"] == n * 100 and b["detections"] == int(keep.sum()), "Count mismatch")
    require(not (data["scores"][~keep] > 0.500001).any(), "A-only probability too high")
    # Check that the filtered export is an exact ordered subset, down to the stored floats.
    with (
        gzip.open(directory / "predictions_A.jsonl.gz", "rt", encoding="utf8") as fa,
        gzip.open(directory / "predictions_B.jsonl.gz", "rt", encoding="utf8") as fb,
    ):
        for flag in keep.ravel():
            line = next(fa)
            if flag:
                require(line == next(fb), "A retained query changed")
        require(not fa.readline() and not fb.readline(), "Surplus detection records")
    log(f"B is an exact ordered subset: {keep.sum():,} of {keep.size:,} queries")
    log(f"Images evaluated despite zero retained queries in B: {b['images_no_output']}")
    result = {
        "verified_at": timestamp(),
        "image_count": n,
        "A": a,
        "B": b,
        "max_error_reference": err,
        "extra": int((~keep).sum()),
        "delta_AP_points": {
            k: ma[k] - mb[k] if ma[k] is not None and mb[k] is not None else None for k in ma
        },
        "trace": {},
    }
    tA, tB = [c["matches"] for c in curves]
    no_b = ~keep.any(axis=1)
    no_b_ids = set(ids[no_b])
    no_b_gt = [a for a in meta["annotations"] if not a["iscrowd"] and a["image_id"] in no_b_ids]
    result["B_no_output"] = {
        "image_ids": ids[no_b].tolist(),
        "images_with_instances": len({a["image_id"] for a in no_b_gt}),
        "noncrowd_instances": len(no_b_gt),
        "A_hits_50": int((tA[0, no_b] > 0).sum()),
    }
    result["extra_score_max"] = float(data["scores"][~keep].max()) if not keep.all() else None
    result["B_below_half"] = int((data["scores"][keep] < 0.5).sum())
    with (directory / "mean_precision.csv").open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(["group", "iou", "recall", "mean_interpolated_precision"])
        for group, curve in zip("AB", curves):
            p = curve["precision"][:, :, :, 0, -1]
            mean = np.ma.masked_less(p, 0).mean(axis=2)
            for index in (0, 5):
                for r, v in zip(curve["recall_grid"], mean[index]):
                    w.writerow([group, curve["iou"][index], r, v])
    # Match IDs come directly from COCOeval. Do not re-match boxes with a different IoU rule.
    for j, thr in enumerate(("50", "75")):
        x, y = tA[j], tB[j]
        require(np.all(y[~keep] == -2), "Filtered detections found in B")
        ta, tb = set(x[x > 0]), set(y[y > 0])
        require(int((x > 0).sum()) == len(ta) and int((y > 0).sum()) == len(tb), "Non-unique match")
        extra = x[~keep]
        d = {
            "hit_A": len(ta),
            "hit_B": len(tb),
            "gt_A_only": len(ta - tb),
            "gt_B_only": len(tb - ta),
            "extra_match": int((extra > 0).sum()),
            "extra_FP": int((extra == 0).sum()),
            "extra_ignore": int((extra == -1).sum()),
            "extra_invalid_id": int((extra == -2).sum()),
        }
        require(
            sum(v for k, v in d.items() if k.startswith("extra_")) == result["extra"],
            "Missing query",
        )
        log(
            f"IoU {int(thr) / 100:.2f}: unique matches A={len(ta):,}, B={len(tb):,}, "
            f"GT recovered={len(ta - tb):,}, GT lost={len(tb - ta):,}"
        )
        result["trace"][thr] = d
    if n == 5000:
        result["paper_delta"] = {m: ma[m] - p for m, p in zip(METRICS, PAPER)}
    save_json(directory / "audit.json", result)
    with (directory / "metric_comparison.csv").open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(["metric", "paper", "A", "A-paper", "B", "A-B"])
        for k in ma:
            paper = PAPER[METRICS.index(k)] if n == 5000 and k in METRICS else None
            w.writerow(
                [
                    k,
                    paper,
                    ma[k],
                    ma[k] - paper if paper is not None else None,
                    mb[k],
                    result["delta_AP_points"][k],
                ]
            )
    log(f"AP A={ma['AP']:.4f}  B={mb['AP']:.4f}  delta={ma['AP'] - mb['AP']:+.4f} points")
    log("PASS: reference statistics, IDs, raw digests, query trace and subset checks.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=5000)
    limit = ap.parse_args().limit
    report(RESULTS / ("full" if limit == 5000 else f"pilot_{limit}"))
