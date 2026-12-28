"""Diagnose service-rate loss at fixed graph curves. CPU only, no request trace."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from q38_cluster_capacity import (
    DURATION,
    OUT,
    ROOT,
    SEEDS,
    WARM,
    D,
    capacity,
    inputs,
    load,
    write,
)
from sync_pool_sim import simulate, upper


def pair_bound(v, slots):
    """Adjacent T batches of sizes a,b must share a request if a+b>slots.
    At least one D service then fits strictly between the two T services.
    Sum the inequality across cyclic adjacent pairs. Each T batch contributes
    twice and each intervening gap is charged twice. Boundary effects vanish
    in the infinite-horizon rate. This is a necessary bound, not a schedule.
    """
    t = v["T"]
    dmin = min(v["D"][1:])
    sizes = range(1, min(slots, v["Tcap"]) + 1)
    return max(
        (1000 * (a + b) / (t[a] + t[b] + 2 * dmin * (a + b > slots)), a, b)
        for a, b in product(sizes, repeat=2)
    )


def replay(task):
    v, g, k, dcap, peak, wait = task
    model = dict(v, Tslots=k)
    nt, nd = (7, 1) if g == 8 else (68, 4)
    cap, _, _ = pair_bound(model, k)
    bounded = min(upper(model, nt, nd)["upper"], cap * nt, peak)
    rates = []
    for seed in SEEDS:
        x = simulate(
            model,
            nt,
            nd,
            seed=seed,
            links="ideal",
            layout="pack",
            noise=False,
            start_cohorts=True,
            refill_with_reply=True,
            dtcap=dcap,
            wait_t=wait,
            warm=WARM,
            duration=DURATION,
        )
        rate = x["rounds"] * 1000 / DURATION
        assert rate <= bounded + 2000 * x["n"] / DURATION
        rates.append(
            {
                "G": g,
                "T": nt,
                "D": nd,
                "slots_per_T": k,
                "D_batch_cap": dcap,
                "T_wait_ms": wait,
                "seed": seed,
                "blocks_s": rate,
                "mean_T_batch": x["b_t"],
                "mean_D_batch": x["b_d"],
                "target_busy": x["util_t"],
                "draft_busy": x["util_d"],
            }
        )
    avg = mean(r["blocks_s"] for r in rates)
    return (
        dict(
            G=g,
            T=nt,
            D=nd,
            slots_per_T=k,
            D_batch_cap=dcap,
            T_wait_ms=wait,
            ideal_blocks_s=peak,
            bound_blocks_s=bounded,
            bound_fraction=bounded / peak,
            mean_blocks_s=avg,
            sim_fraction=avg / peak,
            sim_min_fraction=min(r["blocks_s"] for r in rates) / peak,
            sim_max_fraction=max(r["blocks_s"] for r in rates) / peak,
            **{
                f: mean(r[f] for r in rates)
                for f in ("mean_T_batch", "mean_D_batch", "target_busy", "draft_busy")
            },
        ),
        rates,
    )


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.9), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.727, bottom=0.20, wspace=0.13)
    fig.text(
        0.055,
        0.925,
        "16K   /   Can both pools sustain the ideal rate?",
        fontsize=20,
        weight="bold",
        color="#112d46",
    )
    fig.text(
        0.055,
        0.86,
        "RTX 5090 profile inputs   •   Qwen3.8-27B + DFlash2   •   Fixed graph curves   •   Verify BS ≤ 7   •   Zero transfer latency",
        color="#39566a",
        fontsize=11.5,
    )
    for ax, g in zip(axes, (8, 72), strict=True):
        for cap, field, color, label, marker in [
            (0, "bound_fraction", "#193a61", "Upper bound with finite slots", ""),
            (0, "sim_fraction", "#058779", "Immediate dispatch", "o"),
            (7, "sim_fraction", "#be581c", "Immediate dispatch, D batch ≤ 7", "s"),
        ]:
            pts = [r for r in rows if r["G"] == g and r["D_batch_cap"] == cap]
            ax.plot(
                [r["slots_per_T"] for r in pts],
                [r[field] for r in pts],
                color=color,
                label=label,
                marker=marker,
                ms=5,
                lw=2,
                linestyle="-" if marker else "--",
            )
        ax.axvspan(7.5, 14.3, color="#edf3f8", zorder=-5)
        ax.set_xlim(6.65, 14.35)
        ax.set_ylim(0.32, 1.03)
        ax.set_title(
            "7T + 1D" if g == 8 else "68T + 4D",
            loc="left",
            fontsize=13,
            weight="bold",
            color="#143653",
        )
        ax.set_xlabel("Resident requests per target GPU")
        ax.set_xticks(range(7, 15))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#cedae7")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9fafbd")
    axes[0].set_ylabel("Share of independent peak bound")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.53, 0.85),
        frameon=False,
    )
    fig.text(
        0.055,
        0.05,
        "Only 7 slots fit in the measured configuration. Shaded region assumes extra memory with unchanged compute. Rates use completed blocks. Finite windows can overshoot slightly.",
        fontsize=10,
        color="#39566a",
    )
    fig.savefig(OUT / "slot_sweep.png", dpi=150)
    plt.close(fig)


def main():
    raw = load("plotted.csv")
    bounds = []
    jobs = []
    for s in load("summary.csv"):
        v = inputs(s, [r for r in raw if r["context"] == s["context"]])
        slots = v["Tcap"]
        ct, a, b = pair_bound(v, slots)
        for g in (8, 72):
            r = capacity(s, g)[1]
            nt, nd = r["T"], r["D"]
            x = r["blocks_s"]
            occupancy = upper(v, nt, nd)["upper"]
            bounds.append(
                {
                    "context": v["L"],
                    "G": g,
                    "T": nt,
                    "D": nd,
                    "slots_per_T": slots,
                    "T_peak_batch": s["T_best_BS"],
                    "d_min_ms": min(v["D"][1:]),
                    "pair_a": a,
                    "pair_b": b,
                    "peak": x,
                    "occupancy_bound": occupancy,
                    "pair_bound": ct * nt,
                    "max_fraction": min(x, ct * nt, occupancy) / x,
                }
            )
            if v["L"] == 16384:
                for k in range(7, 15):
                    for dcap in (0, 7, 21) if g == 8 else (0, 7, 21, 42, 84):
                        jobs.append((v, g, k, dcap, x, 0))
                    for wait in (4, 12, 24, 32):
                        jobs.append((v, g, k, 0, x, wait))
    with ProcessPoolExecutor(max_workers=4) as pool:
        res = list(pool.map(replay, jobs))
    write("pair_bound.csv", bounds)
    write("T_wait.csv", [r for r, _ in res if r["D_batch_cap"] == 0])
    write("slot_sweep.csv", [r for r, _ in res if not r["T_wait_ms"]])
    plot([r for r, _ in res if not r["T_wait_ms"]])
    write("slot_seeds.csv", [x for _, records in res for x in records])
    manifest = {
        "assumptions": "See manifest.json. 16K T service capped at BS 7. Slots 8-14 are hypothetical additional memory, latency curves unchanged. No advance draft, single serial graph stream per worker, pinned resident cohort. D cap 0 means no additional cap. D cap controls admission to each graph. T_wait.csv uses an oldest-ready deadline in ms to launch underfilled T batches, full T batches launch immediately. Upper bounds ignore policy caps. Require a full draft between consecutive uses of the same request on T.",
        "seeds": SEEDS,
        "warm_ms": WARM,
        "duration_ms": DURATION,
        "inputs": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__).resolve(),
                D / "plotted.csv",
                D / "summary.csv",
                OUT / "manifest.json",
            ]
        },
    }
    (OUT / "slot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
