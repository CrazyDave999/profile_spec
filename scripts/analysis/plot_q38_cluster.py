"""Draw Qwen3.8 capacity envelopes from q38_cluster_capacity.py CSVs."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from q38_cluster_capacity import OUT, SIZES

INK = "#102945"
SOFT = "#445972"
LENGTHS = (1, 4, 8, 16, 32)
plt.rcParams.update(
    {
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": INK,
        "font.size": 11,
        "legend.frameon": False,
        "figure.facecolor": "white",
    }
)


def read(name):
    with (OUT / name).open() as f:
        return [
            {k: float(v) if k != "limiter" else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def header(fig, title, sub):
    fig.text(0.05, 0.937, title, fontsize=22, weight="bold")
    fig.text(0.05, 0.89, sub, fontsize=12, color=SOFT)


def grid(ax, xs, lookup, scale, cm, allocation=False):
    ax.set_xlim(-0.5, len(xs) - 0.5)
    ax.set_ylim(4.5, -0.5)
    ax.set_yticks(range(5), labels=[f"{k}K" for k in LENGTHS], weight="bold")
    ax.set_xticks(range(len(xs)), labels=xs)
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.xaxis.tick_top()
    for i, L in enumerate(LENGTHS):
        for j, x in enumerate(xs):
            r = lookup(L, x)
            value = r["gain"]
            fill = cm(scale(value))
            c = (
                "white"
                if sum(w * v for w, v in zip([0.21, 0.72, 0.07], fill[:3], strict=True))
                < 0.56
                else INK
            )
            ax.add_patch(Rectangle((j - 0.49, i - 0.48), 0.98, 0.96, fc=fill))
            if not allocation and r["fraction_of_best"] > 0.999999:
                ax.add_patch(
                    Rectangle(
                        (j - 0.468, i - 0.431),
                        0.936,
                        0.862,
                        fill=False,
                        ec="#ffbc39",
                        lw=2.8,
                    )
                )
            one = f"{int(r['T'])}T + {int(r['D'])}D" if allocation else f"{value:.2f}×"
            two = (
                f"{value:.2f}×"
                if allocation
                else f"{r['token_s'] / 1000:.1f}k  ·  {r['limiter']}"
            )
            ax.text(
                j,
                i - 0.132,
                one,
                weight="bold",
                ha="center",
                va="center",
                color=c,
                fontsize=11.6 if allocation else 12,
            )
            ax.text(
                j,
                i + 0.198,
                two,
                ha="center",
                va="center",
                color=c,
                fontsize=11 if allocation else 9.4,
            )


def heatmaps():
    a = {(r["G"], r["context"] / 1024, r["D"]): r for r in read("ideal.csv")}
    opt = {(r["context"] / 1024, r["G"]): r for r in read("optimum.csv")}
    scale = Normalize(0, 2.16)
    cm = LinearSegmentedColormap.from_list(
        "sd", [(0, "#ac3939"), (1 / 2.16, "#f6f2e9"), (0.73, "#70caba"), (1, "#0a4063")]
    )
    fig, axs = plt.subplots(2, 1, figsize=(17.6, 10.7))
    fig.subplots_adjust(left=0.057, right=0.969, top=0.787, bottom=0.098, hspace=0.37)
    header(
        fig,
        "Ideal decode capacity   /   How many GPUs should draft?",
        "Qwen3.8-27B + DFlash2    •    RTX 5090 profiles    •    Each cell shows speedup over same-size serial SD, output tokens/s and limiting pool",
    )
    for ax, g, end in zip(axs, [8, 72], [7, 14], strict=True):
        ax.set_title(
            f"{g} GPUs     /     Number of draft GPUs",
            loc="left",
            fontweight="bold",
            pad=13,
            color=INK,
            fontsize=13,
        )
        ax.set_title(
            "All splits" if g == 8 else "First 14 splits shown   ·   All 71 searched",
            loc="right",
            pad=13,
            fontsize=11,
            color=SOFT,
        )
        grid(ax, list(range(1, end + 1)), lambda l, x, g=g: a[g, l, x], scale, cm)
        assert all(opt[l, g]["D"] <= end for l in LENGTHS)
    fig.text(
        0.05,
        0.042,
        "Gold outline = best integer split.    T = target limited    /    D = draft limited.    One draft per verify. Peak service rates, constant tokens per block, no communication or idle time.",
        color=SOFT,
    )
    fig.savefig(OUT / "heatmap.png", dpi=155)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(17.8, 6.4))
    fig.subplots_adjust(left=0.05, right=0.965, top=0.78, bottom=0.15)
    header(
        fig,
        "Best integer allocation   /   Target + draft GPUs",
        "Columns show total GPUs. Cell color and second line show modeled speedup over serial SD on the same number of GPUs.",
    )
    grid(
        ax,
        SIZES,
        lambda l, g: opt[l, g],
        Normalize(1, 2.15),
        LinearSegmentedColormap.from_list("opt", ["#f0f5fa", "#7bc9bb", "#104267"]),
        True,
    )
    fig.text(
        0.05,
        0.055,
        "Qwen3.8-27B + DFlash2    •    Independent single-GPU peaks    •    No capacity penalty for in-flight requests. All positive splits searched for 2–128 GPUs.",
        color=SOFT,
    )
    fig.savefig(OUT / "optimal_splits.png", dpi=155)
    plt.close(fig)


def gap():
    data = read("finite.csv")
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(15.8, 6.9), gridspec_kw={"width_ratios": [1, 1.6]}
    )
    fig.subplots_adjust(left=0.073, right=0.965, bottom=0.202, top=0.755, wspace=0.19)
    header(
        fig,
        "16K context   /   From peak rates to a closed decode loop",
        "Single-GPU profiles drive all three models. Persistent KV, one active round per request and zero transfer time in the finite cases.",
    )
    for axis, g, end in [(ax, 8, 7), (bx, 72, 14)]:
        rows = sorted(
            [
                r
                for r in data
                if r["G"] == g and r["context"] == 16384 and r["D"] <= end
            ],
            key=lambda x: x["D"],
        )
        assert len(rows) == end
        xs = [r["D"] for r in rows]
        for field, label, color, mark in [
            ("ideal_blocks_s", "Independent peak bound", "#215fac", "o"),
            ("finite_bound_blocks_s", "Finite-residency bound", "#078071", "s"),
            ("sim_blocks_s", "Immediate dispatch simulation", "#bb551f", "^"),
        ]:
            ys = [r[field] / 1000 for r in rows]
            axis.plot(xs, ys, c=color, label=label, lw=2.3, marker=mark, ms=5.5)
            if field == "sim_blocks_s":
                axis.fill_between(
                    xs,
                    [r["sim_min"] / 1000 for r in rows],
                    [r["sim_max"] / 1000 for r in rows],
                    color=color,
                    alpha=0.15,
                )
        axis.set_ylim(0, max(r["ideal_blocks_s"] for r in rows) / 1000 * 1.13)
        axis.set_xticks(xs)
        axis.set_xlabel("Draft GPUs")
        axis.set_ylabel("Thousand request-blocks/s")
        axis.set_title(f"{g} GPUs", loc="left", weight="bold", color=INK)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#d9e4ed")
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color("#cedae6")
    fig.legend(
        *ax.get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.853),
    )
    fig.text(
        0.05,
        0.062,
        "Shading spans three starting phases. All 71 splits simulated for 72 GPUs, first 14 shown. Both axes use block rates to remove acceptance length from the comparison.",
        color=SOFT,
        fontsize=10.8,
    )
    fig.savefig(OUT / "gap_16k.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    heatmaps()
    gap()
