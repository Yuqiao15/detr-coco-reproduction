"""Common Matplotlib defaults for printed experiment figures."""

import project  # noqa: F401 -- isolate caches before importing Matplotlib
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from pathlib import Path

CANDIDATES = (
    "Microsoft YaHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "SimHei",
    "PingFang SC",
    "WenQuanYi Micro Hei",
)
AVAILABLE = {f.name for f in fm.fontManager.ttflist}
CJK = next((font for font in CANDIDATES if font in AVAILABLE), None)
if not CJK:
    raise RuntimeError(
        "Install a CJK font such as Noto Sans CJK SC before plotting Chinese figures."
    )
BLUE, TEAL, ORANGE, RED, INK, GRAY, LIGHT = (
    "#205487",
    "#087c72",
    "#c45a1b",
    "#b23b45",
    "#192e43",
    "#4d6273",
    "#dae3ea",
)
plt.rcParams.update(
    {
        "font.family": CJK,
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a1b2bf",
        "axes.linewidth": 0.8,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "grid.color": LIGHT,
        "grid.linewidth": 0.7,
    }
)


def finish(fig, path):
    from matplotlib.text import Text
    from matplotlib.ft2font import FT2Font

    font = FT2Font(fm.findfont(CJK))
    missing = {
        c
        for t in fig.findobj(Text)
        for c in t.get_text()
        if ord(c) > 0x3000 and not font.get_char_index(ord(c))
    }
    if missing:
        raise ValueError(f"Missing Chinese glyphs: {missing}")
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=235, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(path.name, flush=True)


def hide_frame(ax):
    ax.set_axis_off()


def nice(ax, title, axis="y"):
    ax.grid(True, axis=axis)
    ax.set_title(title, pad=10, loc="left")


def percent(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
