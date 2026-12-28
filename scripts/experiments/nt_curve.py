"""Single-GPU admission and warmed, fixed-concurrency native DFlash decode stages."""

import functools
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import bscale_guard as guard

root = guard.root
L = root / "logs/nt_curve_20261223"
R = root / "profiles/nt_curve_20261223"
L.mkdir(exist_ok=True, parents=True)
R.mkdir(exist_ok=True, parents=True)
guard.L = L
read, write = guard.read, guard.write


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest():
    return dict(
        host=os.uname().nodename,
        uuid=guard.admission(),
        source=sha(__file__),
        **{
            name: subprocess.check_output(
                ["git", "-C", root / "third_party" / name, "rev-parse", "HEAD"],
                text=True,
            ).strip()
            for name in ["JetSpec", "SGLang"]
        },
    )


def models():
    home = Path.home() / "models"
    draft = home / "dflash-qwen3-8b"
    return home / "Qwen3-8B", draft if draft.exists() else home / "qwen3-8b-dflash"


def install():
    from signal_topk import cached_kernel
    cached_kernel()
    import torch
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend as G,
    )
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2 as W

    if getattr(W, "_nt_ready", False):
        return
    W._nt_ready = True
    pending = []
    live = {}
    tag = os.environ["NT_TAG"]

    def mark(k):
        live[k] = torch.cuda.Event(enable_timing=True)
        live[k].record()

    def flush():
        if not pending:
            return
        pending[-1]["end"].synchronize()
        with open(L / (tag + ".jsonl"), "a") as f:
            for row in pending:
                doc = {
                    k: v
                    for k, v in row.items()
                    if not torch.is_tensor(v) and not isinstance(v, torch.cuda.Event)
                }
                doc["commit"] = row["accept"].view(-1).tolist()
                doc["prefix"] = row["lengths"].view(-1).tolist()
                doc["ms"] = {
                    k: row["start"].elapsed_time(v)
                    for k, v in row.items()
                    if isinstance(v, torch.cuda.Event)
                }
                doc["interval"] = (
                    row["previous"].elapsed_time(row["end"])
                    if "previous" in row
                    else None
                )
                f.write(json.dumps(doc) + "\n")
        pending.clear()

    init, forward, replay = W.__init__, W.forward_batch_generation, G.replay

    def replayed(self, *a, **kw):
        role = live.get("role")
        if role:
            mark(role + "_graph_start")
        out = replay(self, *a, **kw)
        if role:
            mark(role + "_graph_end")
            live[role + "_shape"] = str(a[0] if a else kw.get("shape_key"))
        return out

    G.replay = replayed

    @functools.wraps(init)
    def setup(self, *a, **kw):
        init(self, *a, **kw)

        def wrap(obj, attr, key):
            old = getattr(obj, attr)

            @functools.wraps(old)
            def call(*a, **kw):
                if not live:
                    return old(*a, **kw)
                mark(key + "_start")
                live["role"] = key
                out = old(*a, **kw)
                live.pop("role")
                mark(key + "_end")
                if key in ("t", "d"):
                    live[key + "_graph"] = bool(
                        out.can_run_cuda_graph if key == "t" else out.can_run_graph
                    )
                if key == "decision":
                    live["accept"] = out[1].clone()
                return out

            setattr(obj, attr, call)

        wrap(self.target_worker, "forward_batch_generation", "t")
        wrap(self.draft_model_runner, "forward", "d")
        wrap(self, "_accept_block", "decision")
        wrap(self, "_append_target_hidden_to_draft_kv_by_loc", "kv")

    @functools.wraps(forward)
    def timed(self, batch, *a, **kw):
        if (
            batch.forward_mode.is_extend()
            or batch.is_extend_in_batch
            or batch.forward_mode.is_idle()
        ):
            flush()
            return forward(self, batch, *a, **kw)
        rid = batch.reqs[0].rid
        if not rid.startswith("nt-"):
            return forward(self, batch, *a, **kw)
        name = rid.rsplit("-", 1)[0]
        if not pending:
            m = self.model_runner
            write(
                L / (tag + ".mem.json"),
                {
                    "pool": m.max_total_num_tokens,
                    "free": torch.cuda.mem_get_info()[0],
                    "allocated": torch.cuda.memory_allocated(),
                    "reserved": torch.cuda.memory_reserved(),
                    "peak": torch.cuda.max_memory_allocated(),
                    "backends": [
                        str(type(r.attn_backend)) for r in [m, self.draft_model_runner]
                    ],
                },
            )
        live.update(bs=len(batch.reqs), name=name)
        if pending:
            live["previous"] = pending[-1]["end"]
        mark("start")
        live["lengths"] = batch.seq_lens.clone()
        out = forward(self, batch, *a, **kw)
        mark("end")
        pending.append(dict(live))
        live.clear()
        return out

    W.__init__, W.forward_batch_generation = setup, timed


def native(limit):
    import sglang

    meta = manifest()
    tag = os.environ["NT_TAG"]
    t, d = models()
    path = root / "data/jetspec_paper/gsm8k.json"
    if not path.exists():
        path = root.parent.parent / "data/jetspec_paper/gsm8k.json"
    prompts = [r["token_ids"] for r in read(path)]
    grid = sorted(
        set(
            [
                b
                for b in [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64]
                if b < limit
            ]
            + [limit]
        )
    )
    cfg = {
        "model_path": str(t),
        "speculative_draft_model_path": str(d),
        "speculative_algorithm": "DFLASH",
        "speculative_num_draft_tokens": 16,
        "attention_backend": "fa4",
        "speculative_draft_attention_backend": "fa4",
        "mem_fraction_static": 0.86,
        "max_running_requests": limit,
        "context_length": 4352,
        "cuda_graph_max_bs_decode": limit,
        "cuda_graph_bs_decode": grid,
        "encoder_bootstrap_port": 0,
        "disable_radix_cache": True,
        "log_level": "info",
        "cuda_graph_backend_prefill": "disabled",
        "chunked_prefill_size": 4096,
    }
    write(
        L / (tag + ".config.json"),
        dict(**meta, args=cfg, sha_gsm=sha(path), sglang=sglang.__version__, warm=2),
    )
    (L / (tag + ".jsonl")).write_text("")
    e = sglang.Engine(**cfg)
    try:

        def warm():
            e.generate(
                input_ids=prompts[0],
                sampling_params={
                    "temperature": 0,
                    "max_new_tokens": 40,
                    "ignore_eos": True,
                },
            )

        warm()
        warm()
        for length in [0, 1024, 4096]:
            for b in grid:
                if (
                    length
                    and b * (length + 224)
                    > read(L / (tag + ".mem.json"))["pool"] * 0.96
                ):
                    continue
                for rep in range(max(1, min(6, 32 // b)) if length == 0 else 1):
                    ids = [prompts[(j + rep * b) % len(prompts)] for j in range(b)]
                    if length:
                        ids = [([151643] * (length - len(p))) + p for p in ids]
                    name = f"nt-{length}-{b}-{rep}"
                    result = e.generate(
                        input_ids=ids,
                        rid=[f"{name}-{j}" for j in range(b)],
                        sampling_params={
                            "temperature": 0,
                            "ignore_eos": True,
                            "max_new_tokens": 192,
                        },
                    )
                    assert len(result) == b
                warm()
                print(
                    "batch complete",
                    length,
                    b,
                    read(L / (tag + ".mem.json")),
                    flush=True,
                )
    finally:
        e.shutdown()
    write(L / (tag + ".done.json"), meta)


def launch(job, limit):
    tag = f"{job}{limit}"
    args = ["nt_curve.py", job, str(limit), "worker"]
    plug = R / "plugin/ntcurve-1.dist-info"
    plug.mkdir(exist_ok=True, parents=True)
    (plug / "METADATA").write_text("Metadata-Version: 2.1\nName: ntcurve\nVersion: 1\n")
    (plug / "entry_points.txt").write_text(
        "[sglang.srt.plugins]\nntcurve = nt_curve:install\n"
    )
    extra = {
        "NT_TAG": tag,
        "PYTHONPATH": os.pathsep.join(
            [str(plug.parent), str(root / "scripts/experiments")]
        ),
        "SGLANG_PLUGINS": "ntcurve",
    }
    with guard.singleton(tag):
        if not (L / (tag + ".done.json")).exists():
            guard.run(tag, args, extra=extra)


if __name__ == "__main__":
    job = sys.argv[1]
    limit = int(sys.argv[2])
    if sys.argv[3:] == ["worker"]:
        native(limit)
    else:
        launch(job, limit)
