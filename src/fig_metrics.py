"""Visualize official COCO precision grids, counts and per-class AP differences."""

import csv
from project import RESULTS, read_json, load_metadata, log
from plot_style import BLUE, TEAL, ORANGE, GRAY, finish, nice, percent
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, MaxNLocator

D = RESULTS / "full"
FIG = RESULTS / "figures"


def summary():
    q = read_json(D / "audit.json")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), layout="constrained")
    for ax, keys, title in zip(
        axes,
        [["AP", "AP50", "AP75"], ["APs", "APm", "APl"]],
        ["（a）按评价 IoU 比较", "（b）按目标面积比较"],
    ):
        a = np.array([q["A"]["metrics"][k] for k in keys])
        b = np.array([q["B"]["metrics"][k] for k in keys])
        pos = np.arange(3)
        for shift, values, color, label in [
            (-0.19, a, TEAL, "A  保留"),
            (0.19, b, BLUE, "B  过滤"),
        ]:
            bars = ax.bar(pos + shift, values, 0.35, color=color, label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=10, padding=3)
        ax.set_ylim(0, max(a.max(), b.max()) * 1.24)
        ax.set_ylabel("AP（点）")
        ax.set_xticks(
            pos, ["AP", "AP50", "AP75"] if "AP" in keys else ["小目标", "中目标", "大目标"]
        )
        ax.set_xlim(-0.56, 2.56)
        nice(ax, title)
        ax.legend(ncol=2, loc="upper right", handlelength=1.25, fontsize=9.5)
    finish(fig, FIG / "04_ap.png")


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
    for g, col, style in [("A", TEAL, "-"), ("B", BLUE, "--")]:
        with np.load(D / f"curves_{g}.npz") as data:
            for i, ax in enumerate(axes):
                prec = data["precision"][i * 5, :, :, 0, -1]
                p = np.ma.masked_less(prec, 0).mean(axis=1)
                ax.plot(
                    data["recall_grid"],
                    p,
                    style,
                    color=col,
                    lw=2.4,
                    label=("A  保留" if g == "A" else "B  过滤"),
                )
                ax.set(
                    xlim=(-0.01, 1.01),
                    ylim=(0, 1.03),
                    xlabel="召回率",
                    ylabel="各类插值精确率的均值",
                )
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                percent(ax)
                nice(ax, "（a）IoU = 0.50" if i == 0 else "（b）IoU = 0.75", "both")
    for ax in axes:
        ax.legend(loc="upper right")
    finish(fig, FIG / "05_pr.png")


def categories():
    meta, _, cats = load_metadata()
    from collections import Counter

    freq = Counter(a["category_id"] for a in meta["annotations"] if not a["iscrowd"])

    def rows(g):
        with (D / f"categories_{g}.csv").open(encoding="utf-8-sig") as f:
            return {int(i["id"]): float(i["AP"]) for i in csv.DictReader(f)}

    a, b = rows("A"), rows("B")
    diff = {k: a[k] - b[k] for k in a}
    ids = sorted(diff, key=diff.get, reverse=True)
    limits = [min(0, min(diff.values())), max(0, max(diff.values()))]
    with (D / "category_delta.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "class", "noncrowd", "AP_A", "AP_B", "A-B"])
        for k in ids:
            w.writerow([k, cats[k], freq[k], a[k], b[k], diff[k]])
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4), layout="constrained")
    for ax, group, title in zip(
        axs, [ids[:6], ids[-6:]], ["（a）AP 差值最高的 6 类", "（b）AP 差值最低的 6 类"]
    ):
        vals = [diff[k] for k in group]
        bars = ax.barh(
            np.arange(6), vals, color=[TEAL if v >= 0 else ORANGE for v in vals], height=0.55
        )
        ax.bar_label(bars, labels=[f"{v:+.2f}" for v in vals], padding=4, fontsize=10)
        ax.set_yticks(range(6), [f"{cats[k]} ({freq[k]})" for k in group])
        ax.axvline(0, color=GRAY, linewidth=0.8)
        lower, upper = limits
        span = max(0.1, upper - lower)
        ax.set_xlim(lower - (0.25 * span if lower < 0 else 0), upper + 0.27 * span)
        ax.set_xlabel("A 组 AP 减 B 组 AP（点）")
        ax.invert_yaxis()
        nice(ax, title, "x")
    log(
        f"Per-category: positive={sum(v > 1e-8 for v in diff.values())}, "
        f"negative={sum(v < -1e-8 for v in diff.values())}"
    )
    finish(fig, FIG / "06_categories.png")


def score_bins():
    with np.load(D / "curves_A.npz") as a:
        matches = a["matches"][0]
    with np.load(D / "curves_B.npz") as b:
        matched_b = b["matches"][0]
    extra, score = [], []
    for p in read_json(D / "run.json")["parts"]:
        with np.load(D / "raw" / p["file"]) as ar:
            extra.append(~ar["keep"])
            score.append(ar["scores"])
    extra = np.concatenate(extra)
    score = np.concatenate(score)[extra]
    x = matches[extra]
    new = (x > 0) & ~np.isin(x, matched_b[matched_b > 0])
    bins = np.array([0, 0.001, 0.01, 0.05, 0.10, 0.25, 0.500001])
    labels = ["0–0.001", "0.001–0.01", "0.01–0.05", "0.05–0.10", "0.10–0.25", "0.25–0.50"]
    data = np.stack(
        [
            np.histogram(score[which], bins=bins)[0]
            for which in [np.ones_like(new), x > 0, new, x == 0, x == -1, x == -2]
        ],
        axis=1,
    )
    with (D / "score_bins.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["interval", "extra", "match_A", "new_gt", "FP", "ignored", "invalid"])
        w.writerows([[label, *values] for label, values in zip(labels, data)])
    totals = data.sum(axis=0).tolist()
    log(f"Extra query counts: {totals}")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, metric, color, title in zip(
        axs, [0, 2], [BLUE, TEAL], ["（a）A 组额外保留的预测", "（b）其中新增命中的标注"]
    ):
        vals = data[:, metric]
        bars = ax.barh(range(6), vals, height=0.54, color=color)
        ax.set_yticks(range(6), labels)
        ax.invert_yaxis()
        ax.bar_label(bars, labels=[f"{v:,}" for v in vals], padding=3, fontsize=10)
        ax.set_xlim(0, max(vals) * 1.24)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.xaxis.set_major_formatter("{x:,.0f}")
        ax.set_xlabel("预测框数" if metric == 0 else "标注数（IoU = 0.50）")
        nice(ax, title, "x")
    finish(fig, FIG / "07_score_bins.png")


if __name__ == "__main__":
    summary()
    curves()
    categories()
    score_bins()
