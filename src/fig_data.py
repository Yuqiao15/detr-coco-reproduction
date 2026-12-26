"""Figures from COCO annotations and recorded first-batch activations."""

from collections import Counter
from project import load_metadata, RESULTS, read_json, save_json, IMAGES
from plot_style import BLUE, TEAL, ORANGE, GRAY, finish, hide_frame, nice
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.patches import Rectangle, FancyBboxPatch

FIG = RESULTS / "figures"


def distributions():
    raw, images, cats = load_metadata()
    clean = [a for a in raw["annotations"] if not a["iscrowd"]]
    areas = np.asarray([a["area"] for a in clean])
    sizes = np.histogram(areas, bins=[0, 32**2, 96**2, np.inf])[0].tolist()
    freq = Counter(cats[a["category_id"]] for a in clean)
    cnt = Counter(a["image_id"] for a in clean)
    counts = np.array([cnt[i] for i in images])
    groups = np.histogram(counts, bins=[0, 1, 3, 6, 11, 21, np.inf])[0]
    report = {
        "noncrowd": len(clean),
        "empty": len(images) - len(cnt),
        "size_counts": sizes,
        "class_frequency": dict(freq.most_common()),
        "max_instances": int(counts.max()),
        "n_images_by_instance_count": dict(
            zip(["0", "1-2", "3-5", "6-10", "11-20", "21+"], groups.tolist())
        ),
    }
    save_json(RESULTS / "distribution.json", report)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.65), layout="constrained")
    a, b = axs
    nice(a, "（a）非拥挤实例的面积分布")
    bars = a.bar(["小目标", "中目标", "大目标"], sizes, color=[BLUE, TEAL, "#7994a9"], width=0.56)
    a.set_ylabel("标注实例数")
    a.set_ylim(0, 19000)
    for bar, n in zip(bars, sizes):
        a.text(
            bar.get_x() + bar.get_width() / 2,
            n + 260,
            f"{n:,}（{n / len(clean):.1%}）",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    a.yaxis.set_major_formatter("{x:,.0f}")
    nice(b, "（b）单张图片包含的非拥挤实例数")
    bars = b.bar(
        ["0", "1–2", "3–5", "6–10", "11–20", "21+"], groups, width=0.67, color=[ORANGE] + [TEAL] * 5
    )
    b.bar_label(bars, labels=[f"{j:,}" for j in groups], padding=4, fontsize=10)
    b.set_ylim(0, max(groups) * 1.18)
    b.set_ylabel("图片数")
    b.set_xlabel("每图实例数")
    b.yaxis.set_major_formatter("{x:,.0f}")
    finish(fig, FIG / "01_data_distribution.png")
    fig, ax = plt.subplots(figsize=(9.6, 3.55), layout="constrained")
    ordered = freq.most_common()
    counts = np.array([n for _, n in ordered])
    rank = np.arange(1, len(counts) + 1)
    ax.bar(rank, counts, color=BLUE, width=.78)
    ax.set_yscale("log")
    ax.set(xlim=(-1, 82), ylim=(5, 25000), xlabel="类别序号（按实例数降序）",
           ylabel="非拥挤实例数（对数轴）")
    for pos, txt, x, y in [(1, "人", 6, 10500), (3, "椅子", 12, 3100),
                           (79, "吹风机", 54, 21), (80, "烤面包机", 61, 9)]:
        n = counts[pos - 1]
        ax.annotate(f"{txt}  {n:,}", (pos, n), (x, y), color=ORANGE,
                    arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.1),
                    bbox=dict(fc="white", ec="none", pad=1.0), va="center")
    ax.set_yticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"])
    ax.grid(visible=True, axis="y")
    finish(fig, FIG / "13_class_frequency.png")


def network(folder):
    f = read_json(folder / "first_batch.json")
    batch, _, h, w = f["padded_input"]
    _, c, fh, fw = f["backbone"]
    channels = f["projected"][1]
    fig, ax = plt.subplots(figsize=(10.6, 4.9))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set(xlim=(0, 108), ylim=(0, 50))
    hide_frame(ax)

    def block(x, y, wid, hei, title, sub, color=BLUE, pale="#e9f1fa"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                wid,
                hei,
                boxstyle="round,pad=0.12,rounding_size=0.9",
                linewidth=1,
                edgecolor=color,
                facecolor=pale,
            )
        )
        ax.text(
            x + wid / 2,
            y + hei * 0.665,
            title,
            color=color,
            weight="bold",
            ha="center",
            va="center",
            fontsize=12,
        )
        ax.text(x + wid / 2, y + hei * 0.285, sub, ha="center", va="center", fontsize=10.5)

    def arrow(x, y, xx, yy, c=GRAY):
        ax.annotate(
            "",
            xy=(xx, yy),
            xytext=(x, y),
            arrowprops=dict(
                arrowstyle="-|>", color=c, lw=1.5, shrinkA=0, shrinkB=1, mutation_scale=13
            ),
        )

    # Tensor sizes are observed by forward hooks. Position encoding and queries feed different blocks.
    block(1, 33, 21, 10, "图像与填充掩码", f"{batch} × 3 × {h} × {w}")
    block(27, 33, 21, 10, "ResNet-50", f"{batch} × {c} × {fh} × {fw}")
    block(53, 33, 20, 10, "1 × 1 卷积", f"{batch} × {channels} × {fh} × {fw}")
    block(79, 33, 28, 10, "编码器 × 6", f"{fh * fw:,} 个空间位置，8 个头", TEAL, "#e1f3ef")
    for x, xx in [(22, 27), (48, 53), (73, 79)]:
        arrow(x, 38, xx, 38)
    ax.text(93, 48, "二维位置编码", ha="center", va="center", color=TEAL, fontsize=11)
    arrow(93, 46, 93, 43, TEAL)
    arrow(93, 33, 93, 21, TEAL)
    ax.text(91, 27, "图像特征", ha="right", va="center", color=TEAL)
    block(79, 11, 28, 10, "解码器 × 6", "查询自注意力与交叉注意力", TEAL, "#e1f3ef")
    ax.text(93, 3, "100 个可学习的物体查询", ha="center", va="center", color=TEAL)
    arrow(93, 5.5, 93, 11, TEAL)
    block(50, 11, 22, 10, "查询表示", f"{batch} × 100 × {channels}")
    arrow(79, 16, 72, 16)
    block(17, 18, 23, 10, "类别分支", f"{batch} × 100 × 92", ORANGE, "#fff2e8")
    block(17, 3, 23, 10, "边界框分支", f"{batch} × 100 × 4", ORANGE, "#fff2e8")
    ax.plot([50, 45, 45], [16, 16, 23], color=GRAY, lw=1.5)
    ax.plot([45, 45], [16, 8], color=GRAY, lw=1.5)
    arrow(45, 23, 40, 23)
    arrow(45, 8, 40, 8)
    ax.text(8, 23, "含无目标类", ha="center", va="center", color=ORANGE, fontsize=10.5)
    ax.text(8, 8, "中心与宽高", ha="center", va="center", color=ORANGE, fontsize=10.5)
    finish(fig, FIG / "02_network.png")


def attention(folder):
    meta = read_json(folder / "first_batch.json")
    attn = np.load(folder / "attention.npz", allow_pickle=False)["weights"]
    with np.load(folder / "raw" / "queries_0000.npz", allow_pickle=False) as z:
        boxes = z["xyxy"][:2]
        scores = z["scores"][:2]
        labels = z["labels"][:2]
    _, images, cats = load_metadata()
    rows = min(2, len(meta["image_ids"]))
    fig, axes = plt.subplots(
        rows, 2, figsize=(8.8, 3.22 * rows), squeeze=False, layout="constrained"
    )
    for j, img_id in enumerate(meta["image_ids"][:rows]):
        with Image.open(IMAGES / images[img_id]["file_name"]) as f:
            rgb = f.convert("RGB")
        q = int(scores[j].argmax())
        x, y, x2, y2 = boxes[j, q]
        ah, aw = meta["projected"][-2:]
        heat = attn[j, q].reshape(ah, aw)
        ph, pw = meta["padded_input"][-2:]
        th, tw = meta["transformed_hw"][j]
        heat = np.asarray(Image.fromarray(heat).resize((pw, ph), Image.Resampling.BILINEAR))[
            :th, :tw
        ]
        heat = np.asarray(Image.fromarray(heat).resize(rgb.size, Image.Resampling.BILINEAR))
        for ax in axes[j]:
            ax.imshow(rgb)
            hide_frame(ax)
        a, b = axes[j]
        a.add_patch(Rectangle((x, y), x2 - x, y2 - y, fill=False, color="#fff264", lw=2))
        a.set_title(
            f"ID {img_id}    查询 {q}    {cats[int(labels[j, q])]}  {scores[j, q]:.4f}", fontsize=11
        )
        b.imshow(heat, cmap="magma", alpha=0.66, vmin=0, vmax=heat.max())
        b.set_title("末层交叉注意力（按图归一化）", fontsize=11)
    finish(fig, FIG / "03_attention.png")


if __name__ == "__main__":
    distributions()
    if (RESULTS / "full/first_batch.json").is_file():
        network(RESULTS / "full")
        attention(RESULTS / "full")
