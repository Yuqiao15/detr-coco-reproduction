"""Exploratory score cuts. Re-evaluate the same JSONL exports with stock COCOeval."""

import csv
import gzip
import json
from project import ANNOTATIONS, RESULTS, log, read_json, require
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

D = RESULTS / "full"
LEVELS = (0.01, 0.05, 0.10, 0.25, 0.50)


def measure(gt, group, cutoff):
    with gzip.open(D / f"predictions_{group}.jsonl.gz", "rt", encoding="utf-8") as rows:
        retained = [r for r in map(json.loads, rows) if r["score"] >= cutoff]
    ev = COCOeval(gt, gt.loadRes(retained), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    require(len(ev.params.imgIds) == 5000, "Evaluation universe changed")
    return len(retained), 100 * ev.stats[0], 100 * ev.stats[1], 100 * ev.stats[8]


def sweep():
    gt = COCO(str(ANNOTATIONS))
    audit = read_json(D / "audit.json")
    rows = []
    for g in "AB":
        q = audit[g]
        m = q["metrics"]
        rows.append((g, 0, q["detections"], m["AP"], m["AP50"], m["AR100"]))
        for cutoff in LEVELS:
            count, ap, ap50, ar = measure(gt, g, cutoff)
            log(f"{g}  min={cutoff:.2f}   n={count:,}   AP={ap:.4f}   AR100={ar:.4f}")
            rows.append((g, cutoff, count, ap, ap50, ar))
    a, b = (np.asarray([r[2:] for r in rows if r[0] == g]) for g in "AB")
    # B was verified to be a subset. Equal cardinality above 0.50 implies equality.
    np.testing.assert_allclose(a[-1], b[-1], rtol=0, atol=1e-10)
    require(np.all(a[:, 0] >= b[:, 0]), "Unexpected number of detections")
    with (D / "sensitivity.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "min_score", "predictions", "AP", "AP50", "AR100"])
        w.writerows(rows)
    log("PASS: same 5,000 IDs at each cut. A and B agree at 0.50.")
    return a, b


def plot(a, b):
    from plot_style import TEAL, BLUE, ORANGE, nice, finish
    import matplotlib.pyplot as plt

    x = np.arange(1 + len(LEVELS))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.95), layout="constrained")
    for data, label, color, marker in [(a, "A  保留", TEAL, "o-"), (b, "B  过滤", BLUE, "s--")]:
        axes[0].plot(x, data[:, 1], marker, color=color, label=label, lw=2, markersize=6)
    axes[0].set_ylabel("AP（点）")
    axes[0].legend(loc="upper right", ncol=2)
    nice(axes[0], "（a）各组 AP 随分数下限的变化")
    diff = a[:, 1] - b[:, 1]
    bars = axes[1].bar(x, diff, color=ORANGE, width=0.58)
    axes[1].set_ylabel("A 组 AP 减 B 组 AP（点）")
    axes[1].bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
    axes[1].set_ylim(min(0, diff.min()) - 0.06, diff.max() * 1.2)
    nice(axes[1], "（b）相同分数下限时的差值")
    for ax in axes:
        ax.set_xticks(x, ["不设"] + [f"{v:.2f}" for v in LEVELS])
        ax.set_xlabel("前景分数下限")
    finish(fig, RESULTS / "figures/10_sensitivity.png")


if __name__ == "__main__":
    plot(*sweep())
