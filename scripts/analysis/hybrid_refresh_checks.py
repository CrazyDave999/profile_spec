"""Paired native-vs-isolated replay checks, empirical rate ratios and endpoint limits."""

from collections import defaultdict
from statistics import median

from hybrid_refresh_audit import A, D, models, read, save


def diagnostics(
    data, memory, *, directory=D, assets=A, selected=models, lengths=(4096, 8192, 16384)
):
    mem = {m["tag"]: m for m in memory}
    groups = defaultdict(list)
    for x in data:
        groups[x["model"], x["context"], x["mode"]].append(x)

    def exists(x, m):
        return [v for v in groups[x["model"], x["context"], m] if v["bs"] == x["bs"]]

    out = []
    for x in data:
        if x["mode"] != "SD":
            continue
        row = {k: x[k] for k in ("model", "context", "bs", "tag", "n")}
        for m, k in (("T", "verify_graph_ms"), ("D", "draft_graph_ms")):
            pts = exists(x, m)
            ms = median(v["mean_ms"] for v in pts) if pts else None
            row[m + "_live_ms"] = x[k]
            row[m + "_isolated_ms"] = ms
            row[m + "_relative_error"] = ms / x[k] - 1 if ms else None
        row["non_graph_ms"] = x["mean_ms"] - x["verify_graph_ms"] - x["draft_graph_ms"]
        ar = exists(x, "AR")
        row.update(paired_AR=None, exact_96=None, first_mismatch_zero_based=None)
        if ar:

            def tokens(z):
                folder = directory / "x6" if z["model"] == "a3b" else directory
                return read(folder / z["tag"] / f"{z['context']}-{z['bs']}-0.json")[
                    "tokens"
                ]

            pairs = list(zip(tokens(x), tokens(ar[0]), strict=True))
            row.update(
                paired_AR=ar[0]["tag"],
                exact_96=sum(a[:96] == b[:96] for a, b in pairs),
                first_mismatch_zero_based=min(
                    (
                        j
                        for a, b in pairs
                        for j, (r, s) in enumerate(zip(a[:96], b[:96], strict=True))
                        if r != s
                    ),
                    default=None,
                ),
            )
        out.append(row)
    save(directory / "crosscheck.csv", out)
    caps = []
    for k in selected:
        for l in lengths:
            for role in ["AR", "SD", "T", "D"]:
                by_tag = defaultdict(list)
                for x in groups[k, l, role]:
                    by_tag[x["tag"]].append(x)
                for tag, items in by_tag.items():
                    p = mem[tag]
                    live = role in ("AR", "SD")
                    w = p["w"]
                    ring = p["ring_rows"] and role == "D"
                    reserve = 192 if "deep" in tag else 96
                    bound = (
                        (p["tokens"] - 2 * w) // (l + reserve + 32 + 2 * w)
                        if live
                        else (p["tokens"] - 64) // (l + w)
                    )
                    if ring:
                        bound = p["tokens"] // int(p["ring_rows"])
                    reached = max(x["bs"] for x in items)
                    cap = p["max_requests"]
                    assert reached <= min(bound, cap)
                    reason = "request cap" if cap <= bound else "KV budget"
                    if reached < min(bound, cap):
                        reason += " + grid or sample count"
                    caps.append(
                        {
                            "model": k,
                            "mode": role,
                            "context": l,
                            "tag": tag,
                            "measured_max": reached,
                            "request_cap": cap,
                            "kv_limit": bound,
                            "limiter": reason,
                        }
                    )
    save(directory / "endpoints.csv", caps)
    rates = []
    for k in selected:
        for l in lengths:
            t, d = (groups[k, l, m] for m in ("T", "D"))
            if not (t and d):
                continue
            tp, dp = (max(v, key=lambda x: x["block_s"]) for v in (t, d))
            a, b = tp["block_s"], dp["block_s"]
            strong = max(
                x["effective_tok_s"]
                for mode in ("AR", "SD")
                for x in groups[k, l, mode]
            )
            capacity = min(7 * a, b)
            rates.append(
                {
                    "model": k,
                    "context": l,
                    "T_bs": tp["bs"],
                    "D_bs": dp["bs"],
                    "T_blocks_s": a,
                    "D_blocks_s": b,
                    "D_over_T": b / a,
                    "D_over_7T": b / (7 * a),
                    "one_batch_required_bs": 7 * tp["bs"],
                    "D_max_measured_bs": max(v["bs"] for v in d),
                    "ideal_7T1D_block_s": capacity,
                    "eight_native_tokens_s": 8 * strong,
                    "ideal_break_even_tokens_per_block": 8 * strong / capacity,
                    "T_source": tp["tag"],
                    "D_source": dp["tag"],
                }
            )
    if rates:
        save(directory / "service.csv", rates)
    for n in ["endpoints", "service", "crosscheck"]:
        if assets and (directory / f"{n}.csv").exists():
            (assets / f"{n}.csv").write_bytes((directory / f"{n}.csv").read_bytes())
    return rates
