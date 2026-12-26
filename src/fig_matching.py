"""Inspect one assignment made by the author's matcher on saved model outputs."""

from unittest.mock import patch
from project import RESULTS, COCO, verify_source, save_json, require, log
import numpy as np
import torch

D = RESULTS / "full"


def observe():
    verify_source()
    from main import get_args_parser
    from datasets import build_dataset
    from models import matcher

    opts = get_args_parser().parse_args(["--coco_path", str(COCO), "--device", "cpu"])
    ds = build_dataset("val", opts)
    first = ds[0][1]
    idx = int(first["image_id"].item())
    anns = [a for a in ds.coco.imgToAnns[idx] if not a["iscrowd"]]
    require([a["category_id"] for a in anns] == first["labels"].tolist(), "Check target order")
    with np.load(D / "raw/queries_0000.npz") as data:
        require(idx == data["ids"][0] == 139, "Check val2017 order")
        out = {
            k: torch.from_numpy(data[v][:1])
            for k, v in [("pred_logits", "logits"), ("pred_boxes", "boxes")]
        }
    # Record the matrix passed to SciPy. The original solver still runs normally.
    with patch.object(
        matcher, "linear_sum_assignment", wraps=matcher.linear_sum_assignment
    ) as solve:
        qs, ts = matcher.build_matcher(opts)(out, [first])[0]
        costs = np.asarray(solve.call_args.args[0])
    mapping = dict(zip(qs.tolist(), ts.tolist()))
    require(len(set(mapping.values())) == len(mapping) == len(anns), "Assignment is not one-to-one")
    names = [ds.coco.cats[t["category_id"]]["name"] for t in anns]
    record = dict(
        image=idx,
        queries=100,
        targets=len(anns),
        gt_ids=[a["id"] for a in anns],
        categories=names,
        assignment=mapping,
        cost_matrix=costs.tolist(),
        cost_weights=[opts.set_cost_class, opts.set_cost_bbox, opts.set_cost_giou],
    )
    save_json(D / "matching_139.json", record)
    log(f"ID {idx}: {len(anns)} actual targets, {100 - len(anns)} unmatched queries.")
    return names, mapping, costs


def plot(names, mapping, costs):
    from plot_style import TEAL, INK, GRAY, ORANGE, finish
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    rows = [98, 23, 10, 25, 82, 86]
    cols = [7, 14, 5, 11, 12]
    if [names[i] for i in cols] != ["person", "vase", "chair", "book", "book"]:
        log("Target order changed. Use matching_139.json instead.")
        return
    fig, ax = plt.subplots(figsize=(9.4, 4.1), layout="constrained")
    palette = LinearSegmentedColormap.from_list("cost", ["#96c2d9", "#f7fbfe", "#efebe4"])
    values = costs[rows][:, cols]
    ax.imshow(values, cmap=palette, aspect="auto", vmin=-3, vmax=6)
    ax.set_xticks(range(5), ["人  7", "花瓶  14", "椅子  5", "书  11", "书  12"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [f"查询 {i}" for i in rows])
    ax.tick_params(length=0, pad=8)
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            selected = mapping.get(row) == col
            if selected:
                ax.add_patch(
                    Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, lw=2.2, ec=TEAL, fc="none")
                )
            ax.text(
                j,
                i,
                f"{values[i, j]:.3f}",
                color=INK,
                fontweight="bold" if selected else "normal",
                ha="center",
                va="center",
                fontsize=11,
            )
        label = "未分配" if row not in mapping else f"标注 {mapping[row]}"
        ax.text(4.68, i, label, va="center", color=ORANGE if row not in mapping else TEAL)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel(
        "框线标出全矩阵的最优分配结果。数值为匹配代价，越小越优。", labelpad=11, color=GRAY
    )
    finish(fig, RESULTS / "figures/12_match.png")


if __name__ == "__main__":
    plot(*observe())
