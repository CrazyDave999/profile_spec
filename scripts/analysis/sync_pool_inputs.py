"""Audit SGLang traces and produce the service tables for sync_pool_sim.py."""

import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "logs/nt_sync_pool_20261227"
VARIANT = os.environ.get("SYNC_POOL_CASE", "main")
assert VARIANT in ("main", "focus", "content")
OUT = SRC if VARIANT == "main" else SRC / VARIANT


def folder(tag):
    if tag.endswith("_bound"):
        return SRC / "content"
    return SRC / "focus" if "_extra" in tag else SRC


MODELS = ["q3v2", "oss"]
LENS = [4096, 8192, 16384]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(name, data):
    with (OUT / name).open("w") as f:
        json.dump(data, f, indent=1, allow_nan=False)


def table(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def native(meta):
    tag = meta["tag"]
    sd = meta["mode"] == "SD"
    samples = defaultdict(list)
    trajectories = defaultdict(list)
    checks = {
        "tag": tag,
        "steps": 0,
        "requests": 0,
        "tail_rounds": 0,
        "retained": 0,
        "files": 0,
        "ar_first_offset": 0,
    }
    for length, b, rep in meta["cells"]:
        path = folder(tag) / tag / f"{length}-{b}-{rep}.json"
        info = read(path)
        assert sha(path.with_suffix(".jsonl")) == info["rows_sha"]
        assert sha(path.with_suffix(".rids")) == info["rids_sha"]
        assert len(info["tokens"]) == b and all(len(t) == 128 for t in info["tokens"])
        rows = list(map(json.loads, path.with_suffix(".jsonl").open()))
        rids = list(map(json.loads, path.with_suffix(".rids").open()))
        assert len(rows) == len(rids)
        checks["files"] += 1
        checks["steps"] += len(rows)
        checks["requests"] += b
        pos = [length + int(not sd)] * b
        seq = [[] for _ in range(b)]
        active = max(r["bs"] for r in rows)
        shape = min(k for k in meta["args"]["cuda_graph_bs_decode"] if k >= active)
        run = 0
        for i, (row, ids) in enumerate(zip(rows, rids)):
            assert row["bs"] == len(ids) == len(set(ids)) == len(row["prefix"])
            for rid, p, c in zip(
                ids, row["prefix"], row.get("commit", [1] * len(ids)), strict=True
            ):
                j = int(rid.rsplit("-", 1)[1])
                # Retracted AR prompts may resume with omitted extend steps. Never impute its service or use AR for acceptance.
                if not sd and row["interval"] is None and p > pos[j]:
                    checks["ar_first_offset"] += 1
                    pos[j] = p
                assert rid == f"nt-{path.stem}-{j}" and pos[j] == p and 1 <= c <= 8, (
                    path,
                    i,
                    p,
                    pos[j],
                )
                pos[j] += c
                left = 127 - (p - length - int(not sd))
                if left > 0:
                    seq[j].append(min(left, c))
                else:
                    checks["tail_rounds"] += 1
            run = run + 1 if len(ids) == active and row["interval"] is not None else 0
            if run < 3 or i == len(rows) - 1 or rows[i + 1]["bs"] != active:
                continue
            assert row["t_graph"] and f"size={shape}," in row["t_shape"]
            item = {"ms": row["interval"]}
            if sd:
                t = row["ms"]
                tg = t["t_graph_end"] - t["t_graph_start"]
                dg = t["d_graph_end"] - t["d_graph_start"] if row["d_graph"] else 0.0
                if dg:
                    assert f"size={shape}," in row["d_shape"]
                tv = t["kv_start"] - t["d_end"]
                item.update(
                    t=tv,
                    d=row["interval"] - tv,
                    tg=tg,
                    dg=dg,
                    kv=t["kv_end"] - t["kv_start"],
                    commit=np.mean(row["commit"]),
                )
            samples[length, active, shape].append(item)
            checks["retained"] += 1
        for j, idx in enumerate(info["indices"]):
            assert sum(seq[j]) == 127 if sd else pos[j] >= length + 128, (
                path,
                j,
                pos[j],
                sum(seq[j]),
            )
            if sd:
                trajectories[length, active].append((idx, seq[j]))
    results = []
    for (l, b, shape), s in sorted(samples.items()):
        if len(s) < 5:
            continue
        avg = {k: float(np.mean([r[k] for r in s])) for k in s[0]}
        results.append(
            dict(
                tag=tag,
                model=meta["model"],
                mode=meta["mode"],
                L=l,
                B=b,
                graph_bs=shape,
                n=len(s),
                graph_D=sum(x.get("dg", 0) > 0 for x in s),
                p95=float(np.percentile([x["ms"] for x in s], 95)),
                **{
                    k: avg.get(k, 0)
                    for k in ["ms", "t", "d", "tg", "dg", "kv", "commit"]
                },
            )
        )
    return checks, results, trajectories


def traces(meta):
    audit, rows, traj = native(meta)
    print(audit, flush=True)
    return audit, rows, traj


def interpolate(points, b):
    return float(np.interp(b, *zip(*sorted(points.items()))))


def build():
    metas = [read(p) for p in sorted(SRC.glob("*.done.json"))]
    # The pilot used the capture-only SWA sink. Never use it in model inputs.
    metas = [m for m in metas if not (m["mode"] == "T" and m["model"] == "oss")]
    bound = SRC / "content/oss_T_8_96_91_bound"
    assert bound.with_suffix(".validated.json").exists()
    metas.append(read(bound.with_suffix(".done.json")))
    if VARIANT == "focus":
        metas.extend(read(p) for p in sorted(OUT.glob("*.done.json")))
    data = {}
    provenance = []
    raw = []
    services = []
    checks = []
    consistency = []
    for m in ["oss"] if VARIANT == "focus" else MODELS:
        subset = [x for x in metas if x["model"] == m]
        by_role = {
            role: [x for x in subset if x["mode"] == role]
            for role in ["SD", "AR", "T", "D"]
        }
        assert all(by_role.values()), m
        cohorts = {}
        for x in subset:
            mode = x["mode"]
            tag = x["tag"]
            a = x["args"]
            mem = x.get("memory") or x["snapshots"]["replayed"]
            provenance.append(
                {
                    "tag": tag,
                    "frac": a["mem_fraction_static"],
                    "pool": x.get("pool", mem.get("pool")),
                    "graph_max": a["cuda_graph_max_bs_decode"],
                    "free_GiB": mem["free"] / 2**30,
                    "backend": x.get("backend", mem.get("backends")),
                    "sglang": x["SGLang"],
                    "jetspec": x["JetSpec"],
                    "sha": sha(folder(tag) / (tag + ".done.json")),
                }
            )
            if mode in ("SD", "AR"):
                audit, rows, traj = traces(x)
                checks.append(audit)
                raw += rows
                cohorts[tag] = traj
        assert len({x["inputs_sha"] for x in subset if "inputs_sha" in x}) == 1
        dmeta = by_role["D"][-1]
        controls = {x["B"]: x for x in dmeta["controls"]}
        assert all(x["transfer_replays"] == 40 for x in controls.values())
        io = {
            b: [float(np.median(q)) for q in zip(*x["staging"])]
            for b, x in controls.items()
        }
        for l in LENS:
            rows = [x for x in raw if x["model"] == m and x["L"] == l]
            live = {
                x["B"]: x for x in rows if x["mode"] == "SD" and x["graph_D"] == x["n"]
            }
            assert live and min(live) == 1, (m, l)
            leader = live[max(live)]
            trace = {}
            for idx, tr in cohorts[leader["tag"]][l, leader["B"]]:
                trace.setdefault(idx, tr)
            assert sorted(trace) == list(range(32)), (m, l, len(trace))
            seq = [trace[i] for i in range(32)]
            tau = 127 * len(seq) / sum(map(len, seq))
            for x in rows:
                x["tps"] = 1000 * x["B"] / x["ms"] * (tau if x["mode"] == "SD" else 1)
            best = {
                r: max((x for x in rows if x["mode"] == r), key=lambda x: x["tps"])
                for r in ["SD", "AR"]
            }
            ref = max(best.values(), key=lambda q: q["tps"])
            v = {
                "model": m,
                "L": l,
                "seq": seq,
                "tau": tau,
                "trace_tag": leader["tag"],
                "trace_b": leader["B"],
                "AR": best["AR"],
                "SD": best["SD"],
                "base": ref["tps"],
                "payload": controls[1]["bytes"],
            }
            for role in ("T", "D"):
                meta = [x for x in by_role[role] if l in x["contexts"]][-1]
                rr = {x["B"]: x for x in meta["rows"] if x["L"] == l}
                assert all(
                    x["replays"] == 40 and len(x["samples"]) == 32 for x in rr.values()
                )
                if VARIANT == "content" and role == "T":
                    rec = read(next(OUT.glob(m + "_T_*.validated.json")))
                    compare = {q["B"]: q for q in rec["rows"] if q["L"] == l}
                    rr = {
                        b: x
                        for b, x in rr.items()
                        if b * (l + 160) + 64 <= meta["pool"]
                    }
                    assert set(rr) <= set(compare)
                    assert (
                        sum(q["correct"] for q in compare.values())
                        / sum(q["total"] for q in compare.values())
                        > 0.85
                    )
                    rr = {
                        b: dict(
                            x,
                            samples=compare[b]["samples"],
                            ms=float(np.median(compare[b]["samples"])),
                        )
                        for b, x in rr.items()
                    }
                slots = min(
                    meta["req_slots"],
                    meta["args"]["max_running_requests"],
                    (meta["pool"] - 64) // (l + 160),
                )
                if meta.get("swa_pool"):
                    slots = min(
                        slots,
                        (meta["swa_pool"] - 64)
                        // ((meta.get("swa_resident") or l) + 8),
                    )
                cap = min(slots, max(rr))
                v[role + "slots"] = slots
                v[role + "cap"] = cap
                # Real T time includes verification bookkeeping. D includes the KV append once.
                isolated = {
                    b: x["ms"]
                    + (float(np.median(controls[b]["kv"])) if role == "D" else 0)
                    for b, x in rr.items()
                }
                graph = {b: x["ms"] for b, x in rr.items()}
                bucket = {b: min(k for k in rr if k >= b) for b in range(1, cap + 1)}

                def raw_ms(b):
                    # CUDA Graph dispatch pads to the next available shape. KV append is eager.
                    return graph[bucket[b]] + interpolate(
                        {k: isolated[k] - graph[k] for k in rr}, b
                    )

                costs = {b: x[role.lower()] for b, x in live.items() if b <= cap}
                assert min(costs) == 1
                ratios = {b: costs[b] / raw_ms(b) for b in costs}
                for b in sorted(costs):
                    if b == 1:
                        continue
                    other = {k: r for k, r in ratios.items() if k != b}
                    pred = raw_ms(b) * interpolate(other, b)
                    consistency.append(
                        {
                            "model": m,
                            "L": l,
                            "role": role,
                            "B": b,
                            "actual": costs[b],
                            "pred": pred,
                            "error": pred / costs[b] - 1,
                            "edge": int(b == max(costs)),
                        }
                    )
                v[role] = [0.0]
                v[role + "raw"] = [0.0]
                v[role + "noise"] = [[]]
                for b in range(1, cap + 1):
                    rawcost = raw_ms(b)
                    cost = rawcost * interpolate(ratios, b)
                    near = rr[bucket[b]]
                    z = np.asarray(near["samples"])
                    v[role + "noise"].append((z / z.mean()).tolist())
                    v[role].append(cost)
                    v[role + "raw"].append(rawcost)
                    services.append(
                        {
                            "model": m,
                            "L": l,
                            "role": role,
                            "B": b,
                            "cap": cap,
                            "measured": int(b in rr),
                            "bucket": bucket[b],
                            "graph": graph[bucket[b]],
                            "kv": rawcost - graph[bucket[b]],
                            "service": cost,
                            "live": int(b in costs),
                            "beyond": int(b > max(costs)),
                            "blocks": 1000 * b / cost,
                        }
                    )
            v["d2h"] = [0] + [
                interpolate({k: z[0] for k, z in io.items()}, b)
                for b in range(1, v["Dcap"] + 1)
            ]
            v["h2d"] = [0] + [
                interpolate({k: z[1] for k, z in io.items()}, b)
                for b in range(1, v["Dcap"] + 1)
            ]
            data[f"{m}-{l}"] = v
            print(
                m,
                l,
                "tau",
                round(tau, 3),
                "SD/AR",
                [(k, x["B"], round(x["tps"])) for k, x in best.items()],
                "T/D",
                v["Tcap"],
                v["Dcap"],
                flush=True,
            )
    save("inputs.json", data)
    for name, t in [
        ("native", raw),
        ("service", services),
        ("audit", checks),
        ("provenance", provenance),
        ("crosscheck", consistency),
    ]:
        table(name + ".csv", t)


if __name__ == "__main__":
    build()
