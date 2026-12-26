"""Link actual A/B decisions to the annotation IDs returned by COCOeval."""

from project import IMAGES, RESULTS, load_metadata, save_json, require, log
from plot_style import TEAL, GRAY, LIGHT, BLUE, ORANGE, finish, hide_frame, nice
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Rectangle
from PIL import Image
from pycocotools.mask import iou as coco_iou

D = RESULTS / "full"
FIG = RESULTS / "figures"
MINT = "#43ffbf"
YELLOW = "#ffe255"
PINK = "#ff7898"


def frame(ax, box, color, dashed=False, width=2):
    x, y, w, h = box
    ax.add_patch(
        Rectangle((x, y), w, h, fill=False, ec=color, lw=width, ls="--" if dashed else "-")
    )


def case139():
    meta, images, cats = load_metadata()
    img_id = 139
    with Image.open(IMAGES / images[img_id]["file_name"]) as f:
        im = f.convert("RGB")
    with np.load(D / "raw/queries_0000.npz") as data:
        require(data["ids"][0] == img_id, "Check the COCO order")
        labels, probs, empty, keep = [data[k][0] for k in ("labels", "scores", "p_empty", "keep")]
        xywh = data["xyxy"][0].copy()
        xywh[:, 2:] -= xywh[:, :2]
    with np.load(D / "curves_A.npz") as a, np.load(D / "curves_B.npz") as b:
        ma, mb = a["matches"][:, 0], b["matches"][:, 0]
    gt = [t for t in meta["annotations"] if t["image_id"] == img_id and not t["iscrowd"]]
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.15), layout="constrained")
    note = []
    for r, (q, cn, region) in enumerate(
        [(23, "花瓶", (470, 253, 640, 423)), (25, "椅子", (307, 175, 477, 345))]
    ):
        ann = [t for t in gt if t["category_id"] == labels[q]]
        overlap = coco_iou(xywh[[q]].astype(float), [t["bbox"] for t in ann], [0] * len(ann))[0]
        best = ann[int(np.argmax(overlap))]
        row = {
            "image": img_id,
            "query": q,
            "label": cats[int(labels[q])],
            "score": float(probs[q]),
            "p_empty": float(empty[q]),
            "highest_gt_iou": float(overlap.max()),
            "gt_id": best["id"],
            "gt_xywh": best["bbox"],
            "pred_xywh": xywh[q].tolist(),
            "A_at_50": int(ma[0, q]),
            "A_at_75": int(ma[1, q]),
            "B_at_50": int(mb[0, q]),
            "same_gt_in_B": bool(best["id"] in mb[0]),
        }
        note.append(row)
        log(str(row))
        require(
            not keep[q] and mb[0, q] == -2 and int(labels[q]) == (86 if r == 0 else 62),
            "Selected query has changed; reselect the qualitative examples.",
        )
        x0, y0, x1, y1 = region
        for ax in axes[r]:
            ax.imshow(im)
            ax.set(xlim=(x0, x1), ylim=(y1, y0))
            hide_frame(ax)
        for t in ann:
            frame(axes[r, 0], t["bbox"], MINT)
        for j in (1, 2):
            for i in np.where((labels == labels[q]) & keep)[0]:
                frame(axes[r, j], xywh[i], MINT, False, 1.7)
        frame(axes[r, 1], xywh[q], YELLOW, True, 2.5)
        axes[r, 0].set_title(f"人工标注  ·  {cn}", fontsize=11)
        axes[r, 1].set_title(f"A  额外保留查询 {q}（{probs[q]:.3f}）", fontsize=11)
        axes[r, 2].set_title(f"B  过滤查询 {q}", fontsize=11)
    finish(fig, FIG / "08_scene.png")
    save_json(D / "case_139.json", note)
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 2.8), layout="constrained")
    for ax, ex, name in zip(axes, note, ["花瓶", "椅子"]):
        values = [ex["p_empty"], ex["score"], 1 - ex["p_empty"] - ex["score"]]
        bars = ax.barh([0, 1, 2], values, color=[GRAY, TEAL, LIGHT], height=0.55)
        ax.bar_label(bars, labels=[f"{v:.2%}" for v in values], padding=3, fontsize=10)
        ax.set(xlim=(0, 0.67), yticks=[0, 1, 2], yticklabels=["无目标", name, "其余类别合计"])
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        nice(ax, f"查询 {ex['query']}    最大同类 IoU = {ex['highest_gt_iou']:.3f}", "x")
    finish(fig, FIG / "09_query_probabilities.png")


def reassignment():
    """Inspect the one B match claimed by a different query in A at IoU 0.50."""
    with np.load(D / "curves_A.npz") as a, np.load(D / "curves_B.npz") as b:
        ma, mb = a["matches"], b["matches"]
        changed = np.argwhere((ma[0] != mb[0]) & (mb[0] > 0))
        if len(changed) != 1:
            log(f"Skip the single-case plot: {len(changed)} changed matches on this run")
            return
        i, qb = changed[0]
        img_id = int(a["image_ids"][i])
        target = mb[0, i, qb]
        qa = np.flatnonzero(ma[0, i] == target)[0]
    qs = [qa, qb]
    with np.load(D / "raw" / f"queries_{i // 100 * 100:04d}.npz") as z:
        require(z["ids"][i % 100] == img_id, "Unexpected image ID")
        boxes, scores, empty, keep = (
            z[k][i % 100, qs] for k in ("xyxy", "scores", "p_empty", "keep")
        )
    boxes[:, 2:] -= boxes[:, :2]
    meta, _, cats = load_metadata()
    gt = next(t for t in meta["annotations"] if t["id"] == target)
    ious = coco_iou(boxes.astype(float), [gt["bbox"]], [0])[:, 0]
    detail = dict(
        image=img_id,
        category=cats[gt["category_id"]],
        gt_id=int(target),
        gt_xywh=gt["bbox"],
        queries=[int(q) for q in qs],
        pred_xywh=boxes.tolist(),
        iou=ious.tolist(),
        scores=scores.tolist(),
        p_empty=empty.tolist(),
        keep_B=keep.tolist(),
        A_50_75=ma[:, i, qs].tolist(),
        B_50_75=mb[:, i, qs].tolist(),
    )
    save_json(D / "reassignment.json", detail)
    log(str(detail))
    if (img_id, int(target)) != (181753, 2098799):
        return
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.8), layout="constrained")
    from matplotlib.lines import Line2D

    for j, (ax, color) in enumerate(zip(axes, [TEAL, BLUE])):
        frame(ax, gt["bbox"], GRAY, width=1.9)
        frame(ax, boxes[j], color, True, width=2.3)
        ax.set(xlim=(351, 397), ylim=(389, 343), aspect="equal", xlabel="横坐标（像素）")
        if not j:
            ax.set_ylabel("纵坐标（像素）")
        nice(ax, f"{'AB'[j]}  查询 {qs[j]}   IoU = {ious[j]:.4f}", "both")
        ax.legend(
            [Line2D([], [], color=GRAY), Line2D([], [], color=color, ls="--")],
            ["标注", "预测"],
            ncol=2,
            loc="lower center",
            fontsize=9,
            borderpad=0.1,
            handlelength=1.5,
        )
    ax = axes[2]
    for i, (vals, label, color) in enumerate([(scores, "杯子", ORANGE), (empty, "无目标", GRAY)]):
        bars = ax.barh(np.arange(2) + (i - 0.5) * 0.33, vals, height=0.29, label=label, color=color)
        ax.bar_label(bars, fmt="%.5f", padding=3, fontsize=10)
    ax.set(
        xlim=(0, 0.71),
        ylim=(1.75, -0.5),
        yticks=[0, 1],
        yticklabels=[f"查询 {q}" for q in qs],
        xlabel="类别概率",
    )
    ax.legend(ncol=2, loc="lower left")
    nice(ax, "同一标注对应的两个查询", "x")
    finish(fig, FIG / "11_reassignment.png")


if __name__ == "__main__":
    case139()
    reassignment()
