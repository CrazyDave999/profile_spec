"""Instrument the native AR baseline on the same GSM8K prompts as nt_curve."""

import functools
import json
import os
import sys

from nt_curve import L, R, guard, manifest, models, read, root, sha, write

tag = "native_ar"


def install():
    import torch
    from sglang.srt.managers.tp_worker import TpModelWorker as W
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend as G,
    )

    if getattr(W, "_nt_ar", False):
        return
    W._nt_ar = True
    forward, replay = W.forward_batch_generation, G.replay
    pending = []
    live = {}

    def flush():
        if not pending:
            return
        pending[-1]["end"].synchronize()
        with open(L / (tag + ".jsonl"), "a") as f:
            previous = None
            for r in pending:
                ev = r.pop("end")
                r["interval"] = (
                    previous.elapsed_time(ev) if previous is not None else None
                )
                r["prefix"] = r["prefix"].view(-1).tolist()
                f.write(json.dumps(r) + "\n")
                previous = ev
        pending.clear()

    @functools.wraps(replay)
    def traced(self, *a, **kw):
        if live:
            live["t_shape"] = str(a[0] if a else kw.get("shape_key"))
        return replay(self, *a, **kw)

    @functools.wraps(forward)
    def timed(self, batch, *a, **kw):
        if batch is None or not batch.forward_mode.is_decode():
            flush()
            return forward(self, batch, *a, **kw)
        rid = batch.reqs[0].rid
        if not rid.startswith("nt-"):
            return forward(self, batch, *a, **kw)
        if not pending:
            m = self.model_runner
            write(
                L / (tag + ".mem.json"),
                dict(
                    pool=m.max_total_num_tokens,
                    backends=[str(type(m.attn_backend))],
                    free=torch.cuda.mem_get_info()[0],
                    reserved=torch.cuda.memory_reserved(),
                ),
            )
        live.update(
            name=rid.rsplit("-", 1)[0],
            bs=len(batch.reqs),
            prefix=batch.seq_lens.clone(),
        )
        out = forward(self, batch, *a, **kw)
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        pending.append(dict(live, end=ev, t_graph=bool(out.can_run_cuda_graph)))
        live.clear()
        return out

    G.replay = traced
    W.forward_batch_generation = timed


def work():
    import sglang

    meta = manifest()
    path = root / "data/jetspec_paper/gsm8k.json"
    if not path.exists():
        path = root.parent.parent / "data/jetspec_paper/gsm8k.json"
    prompts = [r["token_ids"] for r in read(path)]
    grid = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128]
    cfg = dict(
        model_path=str(models()[0]),
        attention_backend="fa4",
        mem_fraction_static=0.86,
        max_running_requests=max(grid),
        context_length=4352,
        cuda_graph_max_bs_decode=max(grid),
        cuda_graph_bs_decode=grid,
        encoder_bootstrap_port=0,
        disable_radix_cache=True,
        log_level="info",
        cuda_graph_backend_prefill="disabled",
        chunked_prefill_size=4096,
    )
    write(
        L / (tag + ".config.json"),
        dict(
            **meta,
            args=cfg,
            sha_gsm=sha(path),
            runner_sha=sha(__file__),
            sglang=sglang.__version__,
            warm=2,
        ),
    )
    f = L / (tag + ".jsonl")
    if f.exists():
        f.rename(R / (tag + str(f.stat().st_mtime_ns) + ".jsonl"))
    e = sglang.Engine(**cfg)
    try:

        def warm():
            e.generate(
                input_ids=prompts[0],
                sampling_params=dict(temperature=0, ignore_eos=True, max_new_tokens=40),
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
                ids = [prompts[j % len(prompts)] for j in range(b)]
                if length:
                    ids = [[151643] * (length - len(p)) + p for p in ids]
                result = e.generate(
                    input_ids=ids,
                    rid=[f"nt-{length}-{b}-0-{j}" for j in range(b)],
                    sampling_params=dict(
                        temperature=0,
                        ignore_eos=True,
                        max_new_tokens=192 if not length else 64,
                    ),
                )
                assert len(result) == b
                warm()
                print("batch complete", length, b, flush=True)
    finally:
        e.shutdown()
    write(L / (tag + ".done.json"), meta)


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        work()
    else:
        plug = R / "plugin-ar/ntar-1.dist-info"
        plug.mkdir(exist_ok=True, parents=True)
        (plug / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: ntar\nVersion: 1\n"
        )
        (plug / "entry_points.txt").write_text(
            "[sglang.srt.plugins]\nntar = nt_native_ar:install\n"
        )
        with guard.singleton(tag):
            if not (L / (tag + ".done.json")).exists():
                guard.run(
                    tag,
                    ["nt_native_ar.py", "worker"],
                    extra={
                        "SGLANG_PLUGINS": "ntar",
                        "PYTHONPATH": os.pathsep.join(
                            [str(plug.parent), str(root / "scripts/experiments")]
                        ),
                    },
                )
