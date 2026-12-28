"""Capacity envelope and controlled closed-queue counterexample for Qwen3.8.

Run with OPENBLAS_NUM_THREADS=1 .venv-report/bin/python scripts/analysis/q38_cluster_capacity.py
"""

import csv
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from q38_pool_bounds import ROOT, D, curve, load
from sync_pool_sim import simulate, upper

OUT = D / "cluster_capacity"
SIZES = (4, 8, 12, 16, 24, 32, 48, 64, 72, 96, 128)
SEEDS = (11, 29, 47)
WARM = 1000
DURATION = 5000


def write(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def capacity(s, g):
    ct, cd, tau, base = (
        float(s[k])
        for k in ("T_block_s", "D_block_s", "best_steady_tau", "SD_effective_tok_s")
    )
    balance = g * ct / (ct + cd)
    relaxed = g * ct * cd / (ct + cd)
    rows = []
    for d in range(1, g):
        t = g - d
        x = min(t * ct, d * cd)
        rows.append(
            {
                "context": int(s["context"]),
                "G": g,
                "T": t,
                "D": d,
                "T_block_s": t * ct,
                "D_block_s": d * cd,
                "limiter": "T" if t * ct <= d * cd else "D",
                "D_over_T": d * cd / (t * ct),
                "blocks_s": x,
                "tau": tau,
                "token_s": x * tau,
                "token_s_gpu": x * tau / g,
                "serial_token_s": base * g,
                "gain": x * tau / (base * g),
                "balanced_T_per_D": cd / ct,
                "relaxed_D": balance,
                "relaxed_blocks_s": relaxed,
                "quantization_efficiency": x / relaxed,
                "relaxed_gain": relaxed * tau / (base * g),
                "break_even_tau": g * base / x,
            }
        )
    best = max(rows, key=lambda r: r["blocks_s"])
    assert best["D"] in (math.floor(balance), math.ceil(balance))
    for r in rows:
        r["fraction_of_best"] = r["blocks_s"] / best["blocks_s"]
    return rows, best


def inputs(s, cells):
    t, d = (curve(cells, mode, "linear") for mode in ["T", "D"])
    for times, m in [(t, "T"), (d, "D")]:
        assert math.isclose(
            max(1000 * b / v for b, v in enumerate(times) if b),
            float(s[m + "_block_s"]),
        )
    # The engine counts 127 items per internal sequence. Immediately recycle
    # every slot through the identical path. Only completed T rounds are used.
    return {
        "T": t,
        "D": d,
        "Tcap": len(t) - 1,
        "Dcap": len(d) - 1,
        "seq": [[1] * 127],
        "model": "Qwen3.8",
        "L": int(s["context"]),
        "base": float(s["SD_effective_tok_s"]),
        "tau": float(s["best_steady_tau"]),
    }


def replay(task):
    v, r = task
    t, d = r["T"], r["D"]
    bound = upper(v, t, d)
    sim = []
    for seed in SEEDS:
        q = simulate(
            v,
            t,
            d,
            warm=WARM,
            duration=DURATION,
            seed=seed,
            layout="pack",
            links="ideal",
            noise=False,
            refill_with_reply=True,
            start_cohorts=True,
        )
        rate = q["rounds"] * 1000 / DURATION
        # A finite window can include service started before the window.
        assert rate <= bound["upper"] + q["n"] * 2000 / DURATION
        sim.append(
            {
                "context": v["L"],
                "G": t + d,
                "T": t,
                "D": d,
                "seed": seed,
                "blocks_s": rate,
                "mean_T_bs": q["b_t"],
                "mean_D_bs": q["b_d"],
                "T_busy": q["util_t"],
                "D_busy": q["util_d"],
                "round_ms": q["round_ms"],
            }
        )
    ideal = r["blocks_s"]
    b = bound["upper"]
    assert b <= ideal + 1e-6
    x = mean(a["blocks_s"] for a in sim)
    return (
        dict(
            context=v["L"],
            G=t + d,
            T=t,
            D=d,
            resident=q["n"],
            ideal_blocks_s=ideal,
            finite_bound_blocks_s=b,
            finite_bound_fraction=b / ideal,
            sim_blocks_s=x,
            sim_fraction=x / ideal,
            sim_min=min(a["blocks_s"] for a in sim),
            sim_max=max(a["blocks_s"] for a in sim),
            sim_token_s=x * v["tau"],
            ideal_gain=r["gain"],
            sim_gain=x * v["tau"] / r["serial_token_s"],
            **{
                k: mean(a[k] for a in sim)
                for k in ("mean_T_bs", "mean_D_bs", "T_busy", "D_busy", "round_ms")
            },
        ),
        sim,
    )


def main():
    OUT.mkdir(exist_ok=True)
    src = load("summary.csv")
    raw = load("plotted.csv")
    opt, grid, tasks = [], [], []
    for s in src:
        v = inputs(s, [x for x in raw if x["context"] == s["context"]])
        for g in range(2, 129):
            rows, best = capacity(s, g)
            opt.append(best)
            if g in SIZES:
                grid.extend(rows)
            if g in (8, 72):
                tasks.extend((v, r) for r in rows)
    write("ideal.csv", grid)
    write("optimum.csv", opt)
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(replay, tasks))
    write("finite.csv", [r for r, _ in result])
    write("seeds.csv", [run for _, runs in result for run in runs])
    cfg = {
        "inputs": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                D / "summary.csv",
                D / "plotted.csv",
                Path(__file__).resolve(),
                Path(__file__).with_name("q38_pool_bounds.py").resolve(),
                Path(__file__).with_name("sync_pool_sim.py").resolve(),
            ]
        },
        "ideal": "Independent peak rates, one draft per verify, steady committed length from best native SD, TP1. No overhead. Enumerate positive allocations G=2..128. Gains against G times native SD, conditional on tau.",
        "finite": "Same rates with linear interpolation in ms. Slots equal largest observed role BS, one active round per resident. Bound uses GPU service and request occupancy dual grid in sync_pool_sim.upper. No early draft.",
        "simulation": "G=8,72 D=1..G-1. Zero transfer, no prefill/jitter/arrival model, saturated persistent requests, fixed packed KV owners, per-target cohorts with randomized initial phase, work-conserving immediate batching. Only verify completion count used, not synthetic token counter. No scheduling optimization.",
        "warm_ms": WARM,
        "duration_ms": DURATION,
        "seeds": SEEDS,
        "command": sys.argv,
    }
    (OUT / "manifest.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    main()
