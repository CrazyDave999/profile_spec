"""Audit and plot one warmed RTX 5090 sweep. Run with .venv-report/bin/python."""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import hybrid_refresh_audit as audit
import matplotlib.pyplot as plt
import numpy as np
from hybrid_refresh_checks import diagnostics
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

ROOT = audit.ROOT
D = ROOT / "logs/q38_fi_20261228"
P = ROOT / "profiles/q38_fi_20261228"
LAUNCH = "q38_flashinfer.py"
styles = {
    1024: ("#7348be", "v"),
    4096: ("#125fbc", "o"),
    8192: ("#ca5d0e", "s"),
    16384: ("#028470", "^"),
    32768: ("#b33164", "D"),
}
roles = {"AR": "AR decode", "SD": "Serial SD", "T": "Verify only", "D": "DFlash2 only"}
mpl.rcParams.update(
    {
        "font.size": 11,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ccd6df",
        "text.color": "#132c46",
        "axes.labelcolor": "#263e56",
        "xtick.color": "#45586b",
        "ytick.color": "#45586b",
        "legend.frameon": False,
        "figure.facecolor": "white",
    }
)


def dump(name, obj):
    (D / name).write_text(json.dumps(obj, indent=2) + "\n")


def provenance(memory, raw):
    home = Path.home() / "models"
    sources = {}
    for model in ("q38-nvfp4", "dflash2-q38"):
        folder = (home / model).resolve()
        c = audit.read(folder / "config.json")
        sources[model] = {
            "snapshot": str(folder),
            "config_sha": audit.sha(folder / "config.json"),
            "architecture": c["architectures"],
            "text": c.get("text_config", c),
            "weights": {f.name: f.resolve().name for f in folder.glob("*.safetensors")},
        }
    q = audit.read(home / "q38-nvfp4/config.json")["quantization_config"]
    sources["q38-nvfp4"]["quantized_projection_counts"] = Counter(
        k.split(".")[-1] + "_" + v["quant_algo"]
        for k, v in q["quantized_layers"].items()
        if k.startswith("model.language_model.layers.")
    )
    with next((home / "dflash2-q38").glob("*.safetensors")).open("rb") as f:
        meta = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    sizes = defaultdict(int)
    for key, tensor in meta.items():
        if "shape" not in tensor:
            continue
        assert tensor["dtype"] == "BF16"
        sizes[key.split(".")[0]] += math.prod(tensor["shape"])
    assert sum(sizes.values()) == 1924404480
    sources["dflash2-q38"].update(parameters=sizes, total=sum(sizes.values()))
    data = {}
    captures = []
    admission = []
    valid = {(r["tag"], r["context"], r["bs"]): r["n"] for r in raw}
    for mem in memory:
        tag = mem["tag"]
        log = (D / (tag + ".log")).read_text()
        meta = audit.read(D / (tag + ".done.json"))
        stages = dict(
            re.findall(
                r"Capture (target|draft) (?:decode|verify) CUDA graph end\. bs=.+?mem usage=([-\d.]+) GB",
                log,
            )
        )
        snap = (
            audit.read(D / (tag + ".alloc.json"))
            if mem["mode"] in ("AR", "SD")
            else meta["snapshots"]
        )
        before = "init_memory_pools" if "init_memory_pools" in snap else "cache"
        after = (
            "init_all_attention_backends"
            if "init_all_attention_backends" in snap
            else "attention"
        )
        captures.append(
            {
                "tag": tag,
                "max_requests": mem["max_requests"],
                "mode": mem["mode"],
                "backend_init_allocated_GiB": (
                    snap[after]["allocated"] - snap[before]["allocated"]
                )
                / 2**30,
                "target_capture_device_delta_GiB": stages.get("target"),
                "draft_capture_device_delta_GiB": stages.get("draft"),
                "all_capture_device_delta_GiB": mem["device_capture_delta_GiB"],
                "all_capture_allocated_delta_GiB": mem["graphs_GiB"],
                "device_after_init_GiB": mem["device_used_GiB"],
            }
        )
        for L, B, i in meta.get("cells", []):
            events = [
                json.loads(line)
                for line in (D / tag / f"{L}-{B}-{i}.jsonl").read_text().splitlines()
            ]
            admission.append(
                {
                    "tag": tag,
                    "prompt": L,
                    "requested_bs": B,
                    "max_active_bs": max(x["bs"] for x in events),
                    "generated": meta["generated"],
                    "full_bs_steps": sum(x["bs"] == B for x in events),
                    "retained_steps": valid.get((tag, L, B), 0),
                    "target_graph_at_full_bs": sum(
                        x["bs"] == B and x["t_graph"] for x in events
                    ),
                    "draft_graph_at_full_bs": sum(
                        x["bs"] == B and x.get("d_graph", False) for x in events
                    )
                    if meta["mode"] == "SD"
                    else None,
                }
            )
        assert meta["JetSpec"] == "673267e4faba71a63099c258f0802c2f3aa44f8e"
        assert meta["model"] == "q38" and "_fi078_flashinfer" in tag
        sources_dir = ROOT / "scripts/experiments"
        if meta["runner"] == audit.sha(P / "hybrid_refresh.py"):
            sources_dir = P
        elif meta["runner"] == audit.sha(P / "base/hybrid_refresh.py"):
            sources_dir = P / "base"
        elif meta["runner"] == audit.sha(P / "extended/hybrid_refresh.py"):
            sources_dir = P / "extended"
        assert meta["runner"] == audit.sha(sources_dir / "hybrid_refresh.py")
        data[tag] = {
            "launcher_sha": audit.sha(sources_dir / LAUNCH),
            "log_sha": audit.sha(D / (tag + ".log")),
            "backend": [
                line[:280]
                for line in log.splitlines()
                if any(
                    s in line
                    for s in (
                        "Resolved attention:",
                        "GDN kernel dispatcher:",
                        "Lossless GDN tuple",
                        "DFLASH draft KV ring:",
                        "Initialized DFLASH draft runner.",
                        "Disable DFLASH draft cuda graph",
                        "Load weight end.",
                    )
                )
            ],
        }
    audit.save(D / "capture.csv", captures)
    audit.save(D / "admission.csv", admission)
    failures = {}
    for f in D.glob("*.status.json"):
        status = audit.read(f)
        if status["state"] != "error":
            continue
        log = f.with_name(f.name.replace(".status.json", ".log"))
        failures[log.stem] = {
            "path": str(log.relative_to(ROOT)),
            "sha": audit.sha(log),
            "message": next(
                (
                    l[:400]
                    for l in log.read_text().splitlines()
                    if "OutOfMemoryError" in l
                ),
                "check log",
            ),
        }
    dump("failed_launches.json", failures)
    dump(
        "manifest.json",
        {
            "models": sources,
            "runs": data,
            "plot_sha": audit.sha(Path(__file__)),
            "tools": "SGLang bc47ea1, FlashInfer 0.7.8, torch 2.14.1, RTX 5090, TP1",
            "live": "greedy GSM8K worked examples, no prefix cache, prefill excluded, exact active BS. 96 tokens unless deep (192). Mean inter-step CUDA events between successive ends, after trimming transitions. steady_tau includes bonus, W=8.",
            "isolated": "Disjoint synthetic requests. Native captured graph replay only. 5 warm + 16 timed per shape. T uses lossless tuple. D retains target I/O, FA4 and selector. No network, scheduler, target feature transfer or separate KV append.",
            "reporting": "One marker per (role,L,B). Prefer longest output then smaller request cap, never fastest repeat. Full runs in curves.csv. No extrapolated BS. AR 1K BS 36 uses a padded BS 40 CUDA graph. Model outputs can differ across shapes and quantized kernels.",
        },
    )


def select(rows):
    pts = {}
    for r in rows:
        key = (r["mode"], r["context"], r["bs"])

        def rank(x):
            return ("deep" in x["tag"], -int(x["tag"].split("_")[3]))

        if key not in pts or rank(r) > rank(pts[key]):
            pts[key] = r
    return [pts[k] for k in sorted(pts)]


def group(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["mode"], r["context"]].append(r)
    return groups


def summarize(rows, lengths):
    groups = group(rows)
    table = []
    for L in lengths:
        result = {"context": L}
        for role in roles:
            pts = groups[role, L]
            field = "effective_tok_s" if role in ("AR", "SD") else "block_s"
            best = max(pts, key=lambda r: r[field])
            result.update(
                {
                    role + "_max_BS": pts[-1]["bs"],
                    role + "_best_BS": best["bs"],
                    role + "_" + field: best[field],
                    role + "_best_ms": best["mean_ms"],
                }
            )
            if role == "SD":
                result.update(
                    best_steady_tau=best["steady_tau"],
                    best_cohort_tau=best["tau"],
                    bs1_gain=pts[0][field] / groups["AR", L][0][field],
                )
            if role == "D":
                result["D_first_BS_at_95pct"] = next(
                    x["bs"] for x in pts if x[field] >= 0.95 * best[field]
                )
        result["best_SD_over_AR"] = (
            result["SD_effective_tok_s"] / result["AR_effective_tok_s"]
        )
        table.append(result)
    audit.save(D / "summary.csv", table)


def canvas(title, sub):
    fig, axs = plt.subplots(2, 2, figsize=(14.4, 9))
    fig.subplots_adjust(
        left=0.075, right=0.967, bottom=0.105, top=0.836, hspace=0.44, wspace=0.22
    )
    fig.text(0.055, 0.948, title, fontsize=21, weight="bold")
    fig.text(0.055, 0.908, sub, fontsize=11.3, color="#435b70")
    return fig, axs.flatten()


def curve(ax, pts, field, length):
    col, mark = styles[length]
    ax.plot(
        [x["bs"] for x in pts],
        [x[field] for x in pts],
        color=col,
        marker=mark,
        ms=5,
        lw=2,
        label=f"{length // 1024}K",
        markeredgecolor="white",
        markeredgewidth=0.65,
    )


def format_ax(ax, name, unit, zero=True):
    ax.set_title(name, loc="left", pad=10)
    ax.set_xlabel("Batch size")
    ax.set_ylabel(unit)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe7ed", linewidth=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True))
    ax.yaxis.set_major_formatter(
        StrMethodFormatter("{x:,.1f}" if ax.get_ylim()[1] < 80 else "{x:,.0f}")
    )
    if zero:
        ax.set_ylim(bottom=0)


def finish(fig, ax, name, caption):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.975, 0.981),
        ncol=len(labels),
        columnspacing=1,
        handlelength=2,
    )
    fig.text(0.055, 0.025, caption, color="#465a72", fontsize=10.5)
    fig.savefig(D / (name + ".png"), dpi=155)
    plt.close(fig)


def draw(rows, lengths):
    groups = group(rows)
    for speed in (False, True):
        fig, axes = canvas(
            "Qwen3.8-27B   /   "
            + ("Decode throughput" if speed else "Latency per step"),
            "1 × RTX 5090    •    NVFP4 mixed    •    DFlash2 BF16, W = 8    •    FlashInfer + Triton GDN    •    FA4 draft    •    Linear batch axes",
        )
        for axis, role in zip(axes, roles):
            native = role in ("AR", "SD")
            y = ("effective_tok_s" if native else "block_s") if speed else "mean_ms"
            unit = (
                ("Output tokens/s" if native else "Blocks/s")
                if speed
                else ("Step interval (ms)" if native else "Graph replay (ms)")
            )
            max_b = []
            for L in lengths:
                pts = groups[role, L]
                curve(axis, pts, y, L)
                max_b.append(pts[-1]["bs"])
            format_ax(axis, roles[role], unit, zero=speed)
            label = "Max BS   " + "  /  ".join(map(str, max_b))
            axis.text(
                0.99,
                1.035,
                label,
                transform=axis.transAxes,
                ha="right",
                fontsize=10,
                color="#475d72",
            )
        finish(
            fig,
            axes[0],
            "throughput" if speed else "latency",
            "Top: live GSM8K decode, no prefill.   Bottom: isolated graph replay, synthetic KV.   AR 1K BS 36 uses graph 40.   Max BS follows legend order.",
        )
    fig, axes = canvas(
        "DFlash2   /   Small batches and accepted length",
        "Top row zooms into the independent draft worker. Bottom row uses live serial SD. Each committed block includes one bonus token.",
    )
    for L in lengths:
        draft = [r for r in groups["D", L] if r["bs"] <= 96]
        sd = groups["SD", L]
        curve(axes[0], draft, "mean_ms", L)
        curve(axes[1], draft, "block_s", L)
        curve(axes[2], sd, "tau", L)
        ar = {r["bs"]: r["effective_tok_s"] for r in groups["AR", L]}
        matches = [
            dict(x, gain=x["effective_tok_s"] / ar[x["bs"]])
            for x in sd
            if x["bs"] in ar
        ]
        curve(axes[3], matches, "gain", L)
    format_ax(axes[0], "Draft graph latency", "ms / replay", False)
    format_ax(axes[1], "Draft graph throughput", "Blocks/s")
    format_ax(
        axes[2], "Committed length, full cohort", "Tokens / request / block", False
    )
    format_ax(
        axes[3], "Serial SD vs AR at matched BS", "Output throughput ratio", False
    )
    axes[3].axhline(1, color="#8e99a2", lw=1, ls="--")
    finish(
        fig,
        axes[0],
        "draft_detail",
        "Only measured BS pairs enter the ratio. Mean length uses all requests, while throughput uses steady intervals at full BS. Prompt mix changes with BS.",
    )


def memory_chart(rows, memory, lengths):
    by_tag = {m["tag"]: m for m in memory}
    group_by = group(rows)
    selected = []
    for role in roles:
        target = max((group_by[role, L][-1] for L in lengths), key=lambda x: x["bs"])
        selected.append(by_tag[target["tag"]])
    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(13.6, 8), gridspec_kw={"height_ratios": [1, 1.2]}
    )
    fig.subplots_adjust(left=0.157, right=0.948, bottom=0.136, top=0.818, hspace=0.61)
    fig.text(
        0.045,
        0.939,
        "Qwen3.8-27B   /   Where the memory goes",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.045,
        0.892,
        "Request cap at largest measured BS    •    D retains target I/O but no target decoder layers    •    Graphs are live allocations, not the full capture delta",
        color="#435b70",
    )
    y = np.arange(4)
    left = np.zeros(4)
    for key, label, col in [
        ("target_or_io_GiB", "Target or I/O", "#22508a"),
        ("draft_GiB", "Draft weights", "#a1541b"),
        ("pools_GiB", "Pools", "#008575"),
        ("graphs_GiB", "Graphs", "#8758ba"),
        ("other", "Other", "#bbc9d7"),
    ]:
        widths = (
            [m[key] for m in selected]
            if key != "other"
            else [m["device_used_GiB"] - v for m, v in zip(selected, left)]
        )
        ax.barh(y, widths, left=left, color=col, height=0.68, label=label)
        for i, v in enumerate(widths):
            if v > 1.35:
                ax.text(
                    left[i] + v / 2,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    color="white" if key != "other" else "#243c55",
                    fontsize=10,
                )
        left += widths
    for i, v in enumerate(left):
        ax.text(v + 0.17, i, f"{v:.2f}", va="center", fontsize=10)
    ax.set_xlim(0, 34)
    ax.set_yticks(y, [f"{roles[m['mode']]}  ·  {m['max_requests']}" for m in selected])
    ax.invert_yaxis()
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 0.96))
    ax.set_xlabel("Device memory after graph capture (GiB)")
    x = np.arange(len(lengths))
    for i, (mode, col) in enumerate(
        [("AR", "#22508a"), ("SD", "#a1541b"), ("T", "#008575")]
    ):
        heights = [group_by[mode, L][-1]["bs"] for L in lengths]
        bars = bx.bar(x + (i - 1) * 0.24, heights, 0.226, color=col, label=roles[mode])
        bx.bar_label(bars, padding=3)
    bx.set_xticks(x, [f"{L // 1024}K" for L in lengths])
    bx.set_ylim(0, bx.get_ylim()[1] * 1.15)
    bx.set_ylabel("Largest measured batch")
    bx.set_xlabel("Prompt length")
    bx.legend(ncol=3, loc="upper right")
    bx.set_axisbelow(True)
    bx.grid(axis="y", color="#dfe7ed")
    fig.text(
        0.045,
        0.032,
        "Live endpoints reserve generation space. Isolated verify reserves one block. Other includes CUDA runtime, allocator slack and backend workspace.",
        fontsize=10,
        color="#435b70",
    )
    fig.savefig(D / "capacity.png", dpi=155)
    plt.close(fig)


def architecture():
    from matplotlib.patches import FancyBboxPatch

    fig = plt.figure(figsize=(16.4, 9.1))
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, 164), ylim=(0, 91))
    a.axis("off")
    ink, muted = "#102d48", "#52667c"
    blue, green, rust = "#165ea1", "#037a71", "#a94d16"
    a.text(5, 85, "Qwen3.8-27B  ×  DFlash2", size=24, weight="bold", color=ink)
    a.text(
        5,
        81,
        "One greedy decode iteration    /    W = 8    /    Language only    /    Shapes are logical, before packing or kernel fusion",
        size=13,
        color=muted,
    )

    def box(x, y, col, title, lines):
        a.add_patch(
            FancyBboxPatch(
                (x, y),
                47,
                14,
                boxstyle="round,pad=0.2,rounding_size=1.25",
                fc=col + "0c",
                ec=col + "75",
                lw=1.1,
            )
        )
        a.text(x + 2, y + 10.4, title, fontsize=13.5, weight="bold", color=col)
        for i, txt in enumerate(lines):
            a.text(x + 2, y + 6.5 - i * 3.55, txt, size=11.6, color=ink)

    def edge(x, y, u, v):
        a.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops={
                "arrowstyle": "-|>",
                "color": muted,
                "lw": 1.65,
                "mutation_scale": 14,
            },
        )

    for x, col, title in [
        (5, blue, "01    Target verify"),
        (58, green, "02    Committed features"),
        (111, rust, "03    Next draft"),
    ]:
        a.text(x, 74.5, title, fontsize=15, color=col, weight="bold")
        for y in (57, 37):
            edge(x + 23.5, y - 0.2, x + 23.5, y - 5.65)
    box(
        5,
        57,
        blue,
        "Anchor + 7 proposals",
        ["Input IDs   [B, 8]", "Embeddings   [B, 8, 5120]"],
    )
    box(
        5,
        37,
        blue,
        "64 dense decoder layers",
        [
            "16 × (3 Gated DeltaNet + 1 gated GQA)",
            "FFN 17,408  ·  NVFP4     /     Attention FP8¹",
        ],
    )
    box(
        5,
        17,
        blue,
        "Target LM head + greedy verification",
        ["Logits   [B, 8, 248320]", "Accept k ∈ [0, 7] and choose bonus a"],
    )

    box(
        58,
        57,
        green,
        "Gather committed rows",
        [
            "After layers 6, 20, 34, 48, 62 (1-based)",
            "Five outputs of width 5120 per row",
        ],
    )
    box(
        58,
        37,
        green,
        "Concatenate → FC → RMSNorm",
        ["[N, 25600]  →  [N, 5120]", "N = sum of (k + 1) across requests"],
    )
    box(
        58,
        17,
        green,
        "Append to the draft KV ring",
        ["K and V each   [5, N, 8, 128]", "2,057 slots / request   ·   40.18 MiB"],
    )
    box(
        111,
        57,
        rust,
        "Bonus a + 7 masks",
        ["Shared target embedding", "Block input   [B, 8, 5120]"],
    )
    box(
        111,
        37,
        rust,
        "5 non-causal sliding-window layers",
        [
            "Window 2,048   ·   Q/KV 32/8   ·   dim 128",
            "Grouped conv, kernel 2   ·   FFN 17,408",
        ],
    )
    box(
        111,
        17,
        rust,
        "Shared head + rank-256 selector",
        ["Top 16 per position   [B, 7, 16]", "One proposal chain   [B, 7]"],
    )

    def bent(x, y, u, v, mid):
        a.plot([x, mid, mid], [y, y, v], color=muted, lw=1.65)
        edge(mid, v, u, v)

    bent(52.2, 24, 57.7, 62, 55)
    bent(105.2, 24, 110.7, 44, 108)
    a.text(
        5,
        10.4,
        "Local to target     •     64 KiB of full-attention KV per token     +     144 MiB recurrent state per slot     +     18.07 MiB of W8 verify tuples per slot     +     convolution state",
        fontsize=12,
        color=ink,
    )
    a.text(
        5,
        5.8,
        "¹ Main attention projections use FP8. KV is BF16 and recurrent state is FP32. The model shares its embedding and head in serial SD. A separate draft worker retains its own I/O copy.",
        size=10.8,
        color=muted,
    )
    fig.savefig(D / "architecture.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    raw, memory = audit.audit(D, "flashinfer", LAUNCH)
    provenance(memory, raw)
    rows = select(raw)
    assert all(
        int(x["graph"]) >= int(x["bs"])
        and (x["mode"] in ("T", "D") or x["cohort_graph"])
        for x in rows
    )
    assert [
        (x["mode"], x["context"], x["bs"], x["graph"])
        for x in rows
        if x["graph"] != x["bs"]
    ] == [("AR", 1024, 36, 40)]
    lengths = sorted({x["context"] for x in rows})
    diagnostics(
        raw, memory, directory=D, assets=None, selected=["q38"], lengths=lengths
    )
    audit.save(D / "plotted.csv", rows)
    # Keep the paired full-BS output comparison separate from any rate model.
    comparisons = []
    sd = [x for x in rows if x["mode"] == "SD"]
    ar = {(x["context"], x["bs"]): x for x in rows if x["mode"] == "AR"}
    for x in sd:
        key = (x["context"], x["bs"])
        if key not in ar:
            continue
        af, bf = [
            audit.read(D / y["tag"] / f"{key[0]}-{key[1]}-0.json")["tokens"]
            for y in (ar[key], x)
        ]
        prefix = [
            next(
                (
                    j
                    for j, (a0, b0) in enumerate(zip(a[:96], b[:96], strict=True))
                    if a0 != b0
                ),
                96,
            )
            for a, b in zip(af, bf, strict=True)
        ]
        comparisons.append(
            {
                "context": key[0],
                "bs": key[1],
                "exact_96": prefix.count(96),
                "first_disagreement": min(prefix) if min(prefix) < 96 else None,
                "throughput_ratio": x["effective_tok_s"] / ar[key]["effective_tok_s"],
                "ar": ar[key]["tag"],
                "sd": x["tag"],
            }
        )
    audit.save(D / "native_pairs.csv", comparisons)
    summarize(rows, lengths)
    draw(rows, lengths)
    memory_chart(rows, memory, lengths)
    architecture()
