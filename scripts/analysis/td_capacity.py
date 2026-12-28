"""Evaluate a single hardware/model/width sweep without changing archived evidence."""

import argparse
import csv
import math
import sys
from collections import defaultdict

from q38_cluster_capacity import capacity, inputs, replay
from q38_residency import pair_bound


def number(row, key, kind=float):
    value = kind(row[key])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"expected positive finite {key}")
    return value


def read_groups(stream):
    groups = defaultdict(dict)
    models, widths = set(), set()
    for line, row in enumerate(csv.DictReader(stream), 2):
        try:
            role = row["mode"]
            if role == "AR":
                continue
            if role not in ("T", "D", "SD"):
                raise ValueError(f"unknown mode {role}")
            if row.get("model"):
                models.add(row["model"])
            if row.get("w"):
                widths.add(number(row, "w", int))
            ctx = number(row, "context", int)
            bs = number(row, "bs", int)
            if (role, bs) in groups[ctx]:
                raise ValueError(f"duplicate point {ctx}, {role}, BS {bs}")
            if role == "SD":
                number(row, "effective_tok_s")
                tau = number(row, "steady_tau")
                if tau < 1:
                    raise ValueError("steady_tau must include the bonus token")
            else:
                number(row, "mean_ms")
            groups[ctx][role, bs] = row
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"CSV line {line} invalid field or value {exc}") from exc
    if not groups or len(models) > 1 or len(widths) > 1:
        raise ValueError("use a single nonempty model and block width per file")
    for ctx, points in sorted(groups.items()):
        if {role for role, _ in points} != {"T", "D", "SD"}:
            raise ValueError(f"context {ctx} requires T, D and SD")
        sd = [r for (m, _), r in points.items() if m == "SD"]
        if widths and any(float(r["steady_tau"]) > max(widths) for r in sd):
            raise ValueError(f"context {ctx} has steady_tau > block width")
        best = max(sd, key=lambda r: float(r["effective_tok_s"]))
        s = {
            "context": ctx,
            "SD_effective_tok_s": float(best["effective_tok_s"]),
            "best_steady_tau": float(best["steady_tau"]),
            "SD_bs": int(best["bs"]),
        }
        for mode in ("T", "D"):
            rates = {
                b: 1000 * b / float(r["mean_ms"])
                for (m, b), r in points.items()
                if m == mode
            }
            s[mode + "_bs"] = max(rates, key=rates.get)
            s[mode + "_block_s"] = max(rates.values())
        yield s, points


def evaluate(args):
    for s, points in read_groups(args.input):
        if args.simulate:
            if not all((m, 1) in points for m in ("T", "D")):
                raise ValueError("simulation requires BS 1 for both T and D")
            v = inputs(s, points.values())
            for m, slots in [("T", args.t_slots), ("D", args.d_slots)]:
                v[m + "slots"] = slots if slots is not None else v[m + "cap"]
                if v[m + "slots"] < v[m + "cap"]:
                    raise ValueError(
                        f"{m} slots below measured BS, trim the input first"
                    )
            pair, _, _ = pair_bound(v, v["Tslots"])
        for g in args.gpus:
            grid, best = capacity(s, g)
            for r in grid if args.all_splits else [best]:
                out = dict(
                    s,
                    G=g,
                    T=r["T"],
                    D=r["D"],
                    ideal_tok_s=r["token_s"],
                    ideal_gain=r["gain"],
                    break_even_tau=r["break_even_tau"],
                )
                if args.simulate:
                    sim, _ = replay((v, r))
                    out.update(
                        resident=sim["resident"],
                        bound_fraction=min(
                            sim["finite_bound_fraction"], r["T"] * pair / r["blocks_s"]
                        ),
                        sim_fraction=sim["sim_fraction"],
                        sim_gain=sim["sim_gain"],
                        mean_T_bs=sim["mean_T_bs"],
                        mean_D_bs=sim["mean_D_bs"],
                    )
                yield out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=argparse.FileType("r"), help="plotted.csv format")
    p.add_argument("--gpus", type=int, nargs="+", default=[8, 72])
    p.add_argument(
        "--all-splits", action="store_true", help="default is the ideal optimum"
    )
    p.add_argument(
        "--simulate", action="store_true", help="closed resident requests, ideal links"
    )
    p.add_argument(
        "--t-slots", type=int, help="resident requests per T, defaults to max T BS"
    )
    p.add_argument(
        "--d-slots", type=int, help="resident requests per D, defaults to max D BS"
    )
    args = p.parse_args()
    if min(args.gpus) < 2:
        p.error("at least two GPUs required")
    if not args.simulate and (args.t_slots is not None or args.d_slots is not None):
        p.error("slot overrides require --simulate")
    try:
        rows = list(evaluate(args))
    except ValueError as exc:
        p.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
