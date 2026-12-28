"""Closed decode model, 7 targets + 1 drafter. No end-to-end timings implied.
Run with .venv-report/bin/python scripts/analysis/q38_pool_bounds.py.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sync_pool_sim import upper

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
D = ROOT / "logs/q38_fi_20261228"
A = D / "pool_model"
N = 7


def parts(n, start=1):
    if not n:
        yield ()
    for k in range(start, n + 1):
        for row in parts(n - k, k):
            yield (k,) + row


def load(name):
    with (D / name).open() as f:
        return list(csv.DictReader(f))


def table(name, data):
    with (A / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)


def curve(rows, role, policy):
    pts = sorted((int(r["bs"]), float(r["mean_ms"])) for r in rows if r["mode"] == role)
    x, y = zip(*pts, strict=True)
    assert x[0] == 1 and len(set(x)) == len(x)
    if policy == "pad":
        return [0.0] + [y[np.searchsorted(x, i)] for i in range(1, x[-1] + 1)]
    return [0.0] + np.interp(np.arange(1, x[-1] + 1), x, y).tolist()


def run(rows, summary, policy="linear"):
    t, d = curve(rows, "T", policy), curve(rows, "D", policy)
    K = len(t) - 1
    assert N * K <= len(d) - 1
    L = int(summary["context"])
    tau = float(summary["best_steady_tau"])
    cohort = float(summary["best_cohort_tau"])
    base = (N + 1) * float(summary["SD_effective_tok_s"])
    v = {"T": t, "D": d, "Tcap": K, "Dcap": len(d) - 1}
    bound = upper(v, N, 1)
    cap = min(bound["t_peak"], bound["d_peak"])
    unconstrained = min(bound["t_peak"], float(summary["D_block_s"]))
    rec = []

    def put(name, bps, bs="", groups="", period=None):
        rec.append(
            {
                "context": L,
                "policy": policy,
                "method": name,
                "T_batch": bs,
                "T_groups": groups,
                "period_ms": period,
                "blocks_s": bps,
                "tau": tau,
                "token_s": tau * bps,
                "serial_8gpu_token_s": base,
                "relative_to_serial": tau * bps / base,
                "break_even_tau": base / bps,
                "cohort_tau": cohort,
                "cohort_tau_scenario_token_s": cohort * bps,
                "vs_no_prediction_bound": bps / bound["upper"],
            }
        )

    put("independent_peaks", unconstrained)
    put("resident_capacity", cap)
    put("no_prediction_bound", bound["upper"])
    single = []
    stagger = []
    dual = []
    for b in range(1, K + 1):
        for g in parts(N):
            # One draft batch per worker group, followed by that group's parallel T.
            # Each group is launched at the same offset in every period.
            draft = [d[b * i] for i in g]
            p = max(sum(draft), t[b] + max(draft))
            assert p >= sum(draft) and all(p >= t[b] + x for x in draft)
            row = (1000 * N * b / p, b, "+".join(map(str, g)), p)
            stagger.append(row)
            if len(g) == 1:
                single.append(row)
        for a in range(1, min(K - b, b) + 1):
            # First slot: all T run A and D runs B. Swap in the second.
            p = max(t[a], d[N * b]) + max(t[b], d[N * a])
            dual.append((1000 * N * (a + b) / p, f"{a}+{b}", str(N), p))
    for name, candidates in [
        ("lockstep", single),
        ("double_batch", dual),
        ("stagger", stagger),
    ]:
        best = max(candidates)
        assert best[0] <= bound["upper"] * (1 + 1e-9) <= cap * (1 + 1e-8)
        put(name, *best)
    return rec


def timeline(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    cases = {
        r["method"]: r for r in out if r["context"] == 16384 and r["policy"] == "linear"
    }
    cells = [x for x in rows if x["context"] == "16384"]
    t, d = curve(cells, "T", "linear"), curve(cells, "D", "linear")
    blue, green, dark, off = "#275e9d", "#0b8174", "#102d48", "#ebeff3"
    fig, axs = plt.subplots(3, 1, figsize=(13.8, 8.9), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.961, top=0.843, bottom=0.118, hspace=0.47)
    fig.text(
        0.045,
        0.947,
        "7T + 1D    /    Same 49 resident requests, three schedules",
        fontsize=20,
        color=dark,
        weight="bold",
    )
    fig.text(
        0.045,
        0.903,
        "16K    •    Qwen3.8-27B + DFlash2    •    One steady period per row    •    No prediction    •    GPU graph time only",
        fontsize=11,
        color=dark,
    )
    fig.legend(
        handles=[
            Patch(color=blue, label="Verify"),
            Patch(color=green, label="Draft"),
            Patch(color=off, label="Idle"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.94),
        ncol=3,
        frameon=False,
    )
    for ax, key, title in zip(
        axs,
        ["lockstep", "double_batch", "stagger"],
        [
            "Synchronized   /   T batch 7, D batch 49",
            "Double batch   /   T batches 3 + 4, D batches 28 and 21",
            "Staggered   /   T batch 7, D batch 7",
        ],
        strict=True,
    ):
        r = cases[key]
        period = r["period_ms"]
        ax.set_title(title, color=dark, loc="left", weight="bold", fontsize=12, pad=8)
        ax.set_title(
            f"{period:.2f} ms    ·    {r['blocks_s']:,.0f} blocks/s    ·    {r['relative_to_serial']:.2f}×",
            color=dark,
            loc="right",
            fontsize=11,
            pad=8,
        )
        ax.set_xlim(0, 34)
        ax.set_ylim(7.5, -0.5)
        ax.set_yticks(range(8), ["D"] + [f"T{i + 1}" for i in range(7)])
        ax.set_xticks(np.arange(0, 35, 2))
        ax.tick_params(length=0, labelsize=9, colors=dark)
        ax.spines[:].set_visible(False)

        def draw(i, start, w, c, label="", *, ax=ax, period=period):
            assert start >= -1e-9 and start + w <= period + 1e-8
            ax.barh(i, w, left=start, color=c, height=0.87, lw=0)
            if label:
                ax.text(
                    start + w / 2,
                    i,
                    label,
                    color="white",
                    fontsize=8,
                    ha="center",
                    va="center",
                )

        for i in range(8):
            draw(i, 0, period, off)
        if key == "double_batch":
            split = max(t[3], d[28])
            draw(0, 0, d[28], green, "B   ·   28")
            draw(0, split, d[21], green, "A   ·   21")
            for i in range(1, 8):
                draw(i, 0, t[3], blue, "A   ·   3")
                draw(i, split, t[4], "#467ec0", "B   ·   4")
        elif key == "stagger":
            # Draw the tail of the previous verify before each next draft.
            for i in range(7):
                start = i * d[7]
                draw(0, start, d[7], green, f"T{i + 1}")
                draw(i + 1, 0, start, blue)
                draw(i + 1, start + d[7], period - start - d[7], blue)
                assert abs(period - d[7] - t[7]) < 1e-8
        else:
            draw(0, 0, d[49], green, "49")
            for i in range(1, 8):
                draw(i, d[49], t[7], blue)
        ax.axvline(period, color=dark, alpha=0.45, ls="--", lw=1)
    axs[-1].set_xlabel("Time (ms)", color=dark)
    fig.text(
        0.045,
        0.027,
        "Modeled from single-GPU replays. D at 21 and 49 uses interpolation. Ratios vs 8× serial SD assume 5.23 committed tokens per block. No transfer or host overhead.",
        color=dark,
        fontsize=10,
    )
    fig.savefig(A / "timeline.png", dpi=155)
    plt.close(fig)


def main():
    A.mkdir(exist_ok=True)
    rows = load("plotted.csv")
    summaries = load("summary.csv")
    out = []
    for s in summaries:
        cells = [r for r in rows if r["context"] == s["context"]]
        for policy in ["linear", "pad"]:
            out.extend(run(cells, s, policy))
    table("rates.csv", out)
    timeline(rows, out)

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    (A / "model.json").write_text(
        json.dumps(
            {
                "assumptions": [
                    "Graph service only, greedy W8, homogeneous prompt length, steady closed decode, 7 T and 1 D.",
                    "Resident requests per T capped by maximum measured isolated verify batch. One D ring per resident. One round in flight per request.",
                    "One draft per verify. No sampling, separate append, transfer, prefill, queue jitter, output length or scheduling overhead modeled.",
                    "Linear interpolates graph time between real points. Pad charges the next measured graph bucket without allocating new resident requests.",
                    "Grid search over all uniform T batch sizes and partitions of seven workers into fixed groups. DBO uses two disjoint batches per T.",
                    "Capacity rows are bounds, not schedules. No-prediction bound uses dual weights on device and resident service time.",
                    "Conversion uses measured steady tokens per request-round at best live serial throughput. Cohort tau is sensitivity only. Compare with 8 times the measured live serial rate.",
                ],
                "source_hashes": {
                    str(p.relative_to(ROOT)): sha(p)
                    for p in [
                        HERE,
                        HERE.with_name("sync_pool_sim.py"),
                        D / "summary.csv",
                        D / "plotted.csv",
                    ]
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
