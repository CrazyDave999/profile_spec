"""Pinned upstream, greedy live AR/SD and separate warmed graph sweeps."""

import hashlib
import json
import os
import sys
import time

import q38_state_check as qc
from q38_state_check import P as upstream
from q38_state_check import (
    base,
    ctx,
    df,
    guard,
    matrix,
    night,
    read,
    root,
    sha,
    src,
    write,
)

ver = "bc47ea1aa125e400342095b3cf0e6f550b9614f2"
name = "hybrid_refresh_20261227"
L = root / "logs" / name
P = root / "profiles" / name
for path in (L, P):
    path.mkdir(exist_ok=True)
qc.L = src.L = guard.L = base.L = ctx.L = matrix.L = night.L = L


def install():
    qc.install()
    import functools

    import torch
    from sglang.srt.managers.scheduler import Scheduler

    if "_AR_" in os.environ["NT_TAG"] and "_fi078_" not in os.environ["NT_TAG"]:
        from sglang.srt.model_executor.runner import flashinfer_autotune as fi

        # As in spec decode, retain the initial autotune and native graph
        # replay, but skip the 0.7.8-only strict tactic check at capture.
        fi.uses_flashinfer_capture_replay = lambda runner: False
        print("AR compatibility: strict FlashInfer capture check off", flush=True)

    snaps = {}

    def hook(fn):
        @functools.wraps(fn)
        def run(*a, **kw):
            y = fn(*a, **kw)
            snaps[fn.__name__] = {
                "allocated": torch.cuda.memory_allocated(),
                "reserved": torch.cuda.memory_reserved(),
                "free": torch.cuda.mem_get_info()[0],
            }
            write(L / (os.environ["NT_TAG"] + ".alloc.json"), snaps)
            return y

        return run

    for nm in [
        "init_tp_model_worker",
        "maybe_init_draft_worker",
        "init_target_memory_pool",
        "init_memory_pools",
        "init_all_attention_backends",
        "init_all_cuda_graphs",
        "init_model_worker",
    ]:
        if hasattr(Scheduler, nm):
            setattr(Scheduler, nm, hook(getattr(Scheduler, nm)))


def work(tag):
    # Installed FlashInfer 0.7.2 has autotuning but no strict replay API for AR.
    if "_AR_" in tag and "_fi078_" not in tag:
        os.environ["SGLANG_FLASHINFER_AUTOTUNE_CACHE"] = "0"
    import sglang

    assert str(upstream / "sg/python") in sglang.__file__
    model, role, w, _, cfg = matrix.cfg_for(tag)
    b = cfg["max_running_requests"]
    ctxs = [k * 1024 for k in (4, 8, 16)]
    extra = tag.split("_")[5:]
    if "wide" in extra:
        ctxs = [1024, 32768]
    if "one" in extra:
        ctxs = [1024]
    if "xl" in extra:
        ctxs = [32768]
    if "short" in extra:
        ctxs = ctxs[:2]
    if "long" in extra:
        ctxs = ctxs[2:]
    if "small" in extra:
        ctxs = ctxs[:1]
    grid = sorted(
        {
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            10,
            12,
            14,
            16,
            20,
            24,
            28,
            32,
            40,
            48,
            56,
            64,
            80,
            96,
            112,
            128,
            160,
            192,
            224,
            256,
            320,
            384,
            448,
            512,
            b,
        }
    )
    grid = [n for n in grid if n <= b]
    if "high" in extra:
        assert role == "D" and b > 128
        grid = [n for n in grid if n > 128]
    cfg.update(
        language_only=True,
        chunked_prefill_size=512 if model == "q38" else 1024,
        cuda_graph_bs_decode=grid,
        context_length=max(ctxs) + 512,
    )
    if "pad" in extra:
        # Half a percentage point to keep both graph captures available.
        cfg["mem_fraction_static"] += 0.005
    if "chunk" in extra:
        cfg.update(chunked_prefill_size=256)
    if model == "a3b":
        cfg.update(kv_cache_dtype="fp8_e4m3")
    m = dict(
        **base.manifest(),
        model=model,
        mode=role,
        width=w,
        tag=tag,
        runner=sha(__file__),
        args=cfg,
        contexts=ctxs,
        loaded=sglang.__file__,
        corpus=sha(night.R / "corpus.json"),
        commit=ver,
        dependencies={
            v.__name__: sha(v.__file__) for v in [df, base, night, ctx, src, qc, matrix]
        },
        warm=2,
        generated=192 if "deep" in extra else 96,
        greedy=True,
        ignore_eos=True,
    )
    m["repo_pin"] = m.pop("SGLang")
    m["SGLang"] = ver
    write(L / (tag + ".config.json"), m)
    if role in ("T", "D"):
        import hybrid_roles

        return hybrid_roles.work(m)
    inputs = df.prompts(model, ctxs, b)
    for batch in inputs.values():
        # The fixed set contains 32 GSM8K questions. For larger AR load
        # points cycle this set with no prefix sharing.
        if len(batch) < b:
            assert role == "AR"
            batch[:] = (batch * ((b + len(batch) - 1) // len(batch)))[:b]
            m["prompt_cycle"] = 32
    m["input_sha"] = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
    ev = [L / (tag + "." + s) for s in ("jsonl", "rids")]
    for f in ev:
        if f.exists():
            f.rename(P / (f.name + str(time.time_ns())))
    folder = L / tag
    folder.mkdir(exist_ok=True)
    e = sglang.Engine(**cfg)

    def call(batch, label=None, num=32):
        return e.generate(
            input_ids=batch,
            rid=[f"nt-{label}-{i}" for i in range(len(batch))] if label else None,
            sampling_params={
                "max_new_tokens": num,
                "temperature": 0,
                "ignore_eos": True,
            },
        )

    try:
        short = [inputs[ctxs[0]][0][-192:]]
        for x in [None, None, "warm", None]:
            call(short, x)
        for f in ev:
            f.rename(P / (f.name + ".warm"))
        mem = read(L / (tag + ".mem.json"))
        m.update(memory=mem, cells=[], limits={}, grid=grid)
        if role == "SD":
            m.update(state=read(L / (tag + ".state.json")))
        for l in ctxs[::-1]:
            lim = min(b, (mem["pool"] - 2 * w) // (l + m["generated"] + 32 + 2 * w))
            m["limits"][l] = lim
            if not lim:
                continue
            sizes = sorted(set([1, lim] + [x for x in [2, 4, 8, 16, 32] if x < lim]))
            if "one" in extra:
                sizes = sorted(set(sizes + [x for x in (6,12,24,28,36) if x < lim]))
            if "fill" in extra:
                sizes = [x for x in grid if x <= lim and x not in (1, 2, 4)]
            if "edge" in extra:
                sizes = [lim]
            for n in sizes:
                m["cells"].append([l, n, 0])
        write(L / (tag + ".partial.json"), m)
        print("pool", mem["pool"], "plan", m["cells"], flush=True)
        assert m["cells"]
        for l, n, i in m["cells"]:
            label = f"{l}-{n}-{i}"
            path = folder / (label + ".json")
            if path.exists():
                continue
            if guard.foreign(os.getsid(0), guard.pids(m["uuid"])):
                raise RuntimeError("foreign GPU")
            outputs = call(inputs[l][:n], label, m["generated"])
            call(short)
            tokens = [v["output_ids"] for v in outputs]
            assert len(tokens) == n and all(len(v) == m["generated"] for v in tokens)
            rows = [json.loads(row) for row in ev[0].read_text().splitlines()]
            assert len(rows) == len(ev[1].read_text().splitlines()) > 0
            for f in ev:
                f.rename(path.with_suffix(f.suffix))
            write(
                path,
                {
                    "length": l,
                    "bs": n,
                    "indices": list(range(n)),
                    "tokens": tokens,
                    "rows_sha": sha(path.with_suffix(".jsonl")),
                    "rids_sha": sha(path.with_suffix(".rids")),
                },
            )
            print(
                "measured", label, "max active", max(r["bs"] for r in rows), flush=True
            )
    finally:
        e.shutdown()
    write(L / (tag + ".done.json"), m)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        work(sys.argv[2])
    else:
        plugin = P / "plugin/bsedge-1.dist-info"
        plugin.mkdir(parents=True, exist_ok=True)
        (plugin / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: bsedge\nVersion: 1\n"
        )
        (plugin / "entry_points.txt").write_text(
            "[sglang.srt.plugins]\nbsedge = hybrid_refresh:install\n"
        )
        with guard.singleton("hybrid"):
            for tag in sys.argv[1:]:
                assert "main" in tag
                if (L / (tag + ".done.json")).exists():
                    continue
                deadline = time.time() + 2400
                try:
                    if not guard.run(
                        tag,
                        ["hybrid_refresh.py", "worker", tag],
                        extra={
                            "NT_MODEL": tag.split("_")[0],
                            "NT_WIDTH": tag.split("_")[2],
                            "NT_TAG": tag,
                            "SGLANG_PLUGINS": "bsedge"
                            if tag.split("_")[1] in ("SD", "AR")
                            else "",
                            "PYTHONPATH": os.pathsep.join(
                                map(
                                    str,
                                    [
                                        plugin.parent,
                                        root / "scripts/experiments",
                                        upstream / "sg/python",
                                        upstream / "deps",
                                    ],
                                )
                            ),
                        },
                        wait_for=lambda end=deadline: time.time() > end,
                    ):
                        break
                except RuntimeError as ex:
                    print(ex, flush=True)
