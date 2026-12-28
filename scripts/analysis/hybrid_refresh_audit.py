"""Summarise completed live runs and graph-only role sweeps. Never splice partial runs."""

import csv
import json
import re
from statistics import mean

import numpy as np
from sync_pool_inputs import ROOT, read, sha

D = ROOT / "logs/hybrid_refresh_20261227"
A = ROOT / "reports/2026-12-27_sync_pool/hybrid_refresh"
models = {
    "q38": "Qwen3.8-27B NVFP4",
    "q35": "Qwen3.5-9B BF16",
    "a3b": "Qwen3.5-35B-A3B NVFP4",
}
roles = {"AR": "AR", "SD": "Serial SD", "T": "Verify", "D": "Draft"}


def save(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def live(m, folder, l, b, i):
    p = folder / m["tag"] / f"{l}-{b}-{i}.json"
    d = read(p)
    assert len(d["tokens"]) == b and all(len(x) == m["generated"] for x in d["tokens"])

    def lines(ext, key):
        f = p.with_suffix(ext)
        assert sha(f) == d[key]
        return [json.loads(x) for x in f.open()]

    events = lines(".jsonl", "rows_sha")
    ids = lines(".rids", "rids_sha")
    sd = m["mode"] == "SD"
    draft_graph = sd and events[0]["d_graph"]
    if sd:
        assert all(z["d_graph"] == draft_graph for z in events)
    pos = [l + int(not sd)] * b
    end = l + m["generated"] - int(sd)
    counts = [0] * b
    steady = []
    run = 0
    for t, (z, names) in enumerate(zip(events, ids, strict=True)):
        assert z["bs"] == len(names) == len(set(names)) == len(z["prefix"])
        actual = 0
        for rid, v, k in zip(
            names, z["prefix"], z.get("commit", [1] * z["bs"]), strict=True
        ):
            j = int(rid.split("-")[-1])
            assert rid == f"nt-{p.stem}-{j}" and v == pos[j] and 1 <= k <= m["width"], (
                p,
                t,
                v,
                pos[j],
            )
            counts[j] += int(v < end)
            actual += max(0, min(k, end - v))
            pos[j] += k
        run = run + 1 if z["bs"] == b and z["interval"] is not None else 0
        if run < 3 or t + 1 == len(events) or events[t + 1]["bs"] != b:
            continue
        graph = min(n for n in m["grid"] if n >= b)
        for role in ["t", "d"] if draft_graph else ["t"]:
            assert z[role + "_graph"] and f"size={graph}," in z[role + "_shape"], (
                p,
                t,
                role,
            )
        v = {"elapsed": z["interval"], "count": actual}
        if sd:
            for k in ["t_graph", "d_graph", "kv", "decision"]:
                if k == "d_graph" and not draft_graph:
                    continue
                if k + "_end" not in z["ms"] and k == "kv":
                    continue
                v[k] = z["ms"][k + "_end"] - z["ms"][k + "_start"]
        steady.append(v)
    assert min(pos) >= end, (p, pos)
    if len(steady) < 3:
        print("omit insufficient full-batch graph samples", p.stem)
        return
    elapsed = [r["elapsed"] for r in steady]

    def phase(k):
        return (
            mean(r[k] for r in steady) if sd and all(k in r for r in steady) else None
        )

    return {
        "context": l,
        "bs": b,
        "graph": graph,
        "n": len(steady),
        "mean_ms": mean(elapsed),
        "p95_ms": np.percentile(elapsed, 95),
        "effective_tok_s": 1000 * sum(r["count"] for r in steady) / sum(elapsed),
        "block_s": None,
        "tau": b * (m["generated"] - 1) / sum(counts),
        "verify_graph_ms": phase("t_graph"),
        "draft_graph_ms": phase("d_graph"),
        "kv_ms": phase("kv"),
        "accept_ms": phase("decision"),
        "cohort_graph": not sd or draft_graph,
        "steady_tau": sum(r["count"] for r in steady) / (b * len(steady)),
    }


def mem(m, folder):
    tag = m["tag"]
    log = (folder / (tag + ".log")).read_text()
    live = m["mode"] in ("SD", "AR")

    def alloc(stage):
        return snaps[stage]["allocated"] / 2**30

    snaps = read(folder / (tag + ".alloc.json")) if live else m["snapshots"]

    def sizes(key):
        z = state.get(key)
        return z["storage"] / 2**20 / z["shape"][1] if z else 0

    state = m.get("state", {})
    state = state.get("state", state)
    if m["mode"] in ("SD", "T"):
        assert "Lossless GDN tuple cache is on" in log
        assert (
            all(state.get("intermediate_ssm_" + k) for k in "ukg")
            and state.get("intermediate_ssm") is None
            and state.get("replayssm_d") is None
        )
    if live:
        t = alloc("init_tp_model_worker")
        d = alloc("maybe_init_draft_worker") - t
        total = alloc("init_model_worker")
        pool = (
            alloc("init_memory_pools") - d - t if "init_memory_pools" in snaps else None
        )
        graph = (
            alloc("init_all_cuda_graphs") - alloc("init_all_attention_backends")
            if "init_all_cuda_graphs" in snaps
            else None
        )
    else:
        t = alloc("target_loaded") if m["mode"] == "T" else alloc("io")
        d = 0 if m["mode"] == "T" else alloc("draft_loaded") - t
        pool = alloc("cache") - d - t
        graph = alloc("graphs") - alloc("attention")
        total = alloc("graphs")
    ring = re.findall(r"DFLASH draft KV ring: (\d+) rows per request", log)
    ssm = re.findall(r"conv_state size: ([.\d]+)GB, ssm_state size: ([.\d]+)GB", log)
    conv = re.findall(r"intermediate_conv_window_cache size: ([.\d]+)GB", log)
    before, after = (
        ("init_all_attention_backends", "init_all_cuda_graphs")
        if live
        else ("attention", "graphs")
    )
    capture = (
        (snaps[before]["free"] - snaps[after]["free"]) / 2**30
        if before in snaps
        else None
    )
    kv = re.findall(
        r"KV Cache is allocated. dtype: torch\.(\w+), #tokens: (\d+), K size: ([.\d]+) GB, V size: ([.\d]+) GB",
        log,
    )

    def kvsize(index):
        return (
            round(float(kv[index][2]) + float(kv[index][3]), 3)
            if len(kv) > index
            else None
        )

    if live:
        # Get the physical total from the standalone runner on the same GPU.
        ref = next(
            x
            for x in (read(v) for v in folder.glob("*_T_*.done.json"))
            if x["uuid"] == m["uuid"]
        )
        used = (
            ref["snapshots"]["bootstrap"]["total"] - snaps["init_model_worker"]["free"]
        )
    else:
        used = snaps["graphs"]["total"] - snaps["graphs"]["free"]
    return {
        "device_used_GiB": used / 2**30,
        "max_requests": m["args"]["max_running_requests"],
        "fraction": m["args"]["mem_fraction_static"],
        "tokens": m["memory"]["pool"] if live else m["pool"],
        "target_or_io_GiB": t,
        "draft_GiB": d,
        "pools_GiB": pool,
        "graphs_GiB": graph,
        "device_capture_delta_GiB": capture,
        "target_kv_GiB": kvsize(0) if m["mode"] != "D" else None,
        "draft_kv_GiB": kvsize(1 if live else 0) if m["mode"] in ("SD", "D") else None,
        "cache_types": "+".join(r[0] for r in kv),
        "persistent_conv_GiB": float(ssm[-1][0]) if ssm else None,
        "persistent_ssm_GiB": float(ssm[-1][1]) if ssm else None,
        "intermediate_conv_GiB": float(conv[-1]) if conv else None,
        "tuple_allocated_GiB": sum(
            state["intermediate_ssm_" + k]["storage"] for k in "ukg"
        )
        / 2**30
        if state
        else None,
        "both_graphs_if_sd": "Disable DFLASH draft cuda graph" not in log
        if m["mode"] == "SD"
        else None,
        "total_allocated_GiB": total,
        "unattributed_GiB": total - t - d - (pool or 0) - (graph or 0),
        "ring_rows": ring[-1] if ring else None,
        "ssm_per_slot_MiB": sizes("temporal") or None,
        "conv_scratch_per_slot_MiB": sum(
            z["storage"] / 2**20 / z["shape"][1]
            for z in state.get("intermediate_conv_window", [])
        )
        or None,
        "verify_tuple_per_slot_MiB": sum(sizes("intermediate_ssm_" + k) for k in "ukg")
        or None,
        "full_snapshot_per_slot_MiB": sizes("temporal") * m["width"] if state else None,
        "kv_dtype": m["args"].get("kv_cache_dtype", "auto"),
        "backend": " ".join(m["memory"]["backends"]) if live else m["backend"],
    }


def audit(directory=D, backend="triton", launcher="hybrid_refresh.py"):
    rows = []
    control = []
    memory = []
    sources = {}
    for folder in (directory, directory / "x6"):
        for f in sorted(folder.glob("*.done.json")):
            m = read(f)
            mode = m["mode"]
            model = m["model"]
            name = m["tag"]
            common = {"model": model, "mode": mode, "tag": name, "w": m["width"]}
            assert m["SGLang"] == "bc47ea1aa125e400342095b3cf0e6f550b9614f2"
            assert (
                m["corpus"]
                == "88143b71490cb89cd7af43c7bdebb72993ab04e1bdd6ad5ac261b6a43a124c5e"
            )
            assert (
                m["args"]["disable_radix_cache"]
                and m["args"]["attention_backend"] == backend
            )
            if mode in ("SD", "D"):
                assert m["args"]["speculative_draft_attention_backend"] == "fa4"
            sources[name] = {
                "path": str(f.relative_to(ROOT)),
                "sha": sha(f),
                "host": m["host"],
                "gpu": m["uuid"],
                "SGLang": m["SGLang"],
                "JetSpec": m["JetSpec"],
                "worker": m["runner"],
                "roles": m.get("code_sha"),
                "command": f".venv-sglang/bin/python scripts/experiments/{launcher} "
                + name,
            }
            memory.append({**common, **mem(m, folder)})
            if mode in ("T", "D"):
                for r in m["rows"]:
                    s = r["samples"]
                    assert (
                        r["replays"] == len(s) + m["warm_replays"]
                        and len(s) == m["measure_replays"]
                    )
                    rows.append(
                        dict(
                            **common,
                            context=r["L"],
                            bs=r["B"],
                            graph=r["B"],
                            n=len(s),
                            mean_ms=mean(s),
                            p95_ms=np.percentile(s, 95),
                            effective_tok_s=None,
                            block_s=1000 * r["B"] / mean(s),
                            tau=None,
                            verify_graph_ms=mean(s) if mode == "T" else None,
                            draft_graph_ms=mean(s) if mode == "D" else None,
                            kv_ms=None,
                            accept_ms=None,
                            cohort_graph=False,
                            steady_tau=None,
                        )
                    )
            else:
                for cell in m["cells"]:
                    r = live(m, folder, *cell)
                    if r:
                        (rows if r["cohort_graph"] else control).append({**common, **r})
    save(directory / "curves.csv", rows)
    if control:
        save(directory / "eager_draft_control.csv", control)
    save(directory / "memory.csv", memory)
    (directory / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    for r in memory:
        print(r["tag"], r["tokens"], r["verify_tuple_per_slot_MiB"])
    return rows, memory


if __name__ == "__main__":
    audit()
