"""Run Qwen3.8 NVFP4 with DFlash2. Inspect actual GDN scratch allocation and graph replay."""

import os
import sys
import time

import dflash2_long as df
from dflash2_long import base, ctx, guard, matrix, night, read, root, sha, src, write

L = root / "logs/q38_state_20261227"
P = root / "profiles/q38_state_20261227"
for d in [L, P]:
    d.mkdir(exist_ok=True)
src.L = guard.L = base.L = ctx.L = matrix.L = night.L = L


def install():
    if "main" in os.environ["NT_TAG"]:
        # The upstream speculative sampler JIT requires the newer include tree.
        # Preserve the existing FlashInfer runtime and cached SM120 GEMMs.
        from sglang.kernels.jit.utils import deps

        default_root = deps._find_package_root

        def find_dep(name):
            if name == "flashinfer":
                return P / "fi/flashinfer"
            return default_root(name)

        deps._find_package_root = find_dep
        # The old nt_curve trace hook reads the commit vector via out[1].
        from sglang.srt.sampling.verify_accept import BlockAccept

        def read_commits(self, index):
            if index != 1:
                raise IndexError(index)
            return self.accept_lens

        if not hasattr(BlockAccept, "__getitem__"):
            BlockAccept.__getitem__ = read_commits
    src.install()
    import torch
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2 as W

    orig = W.init_cuda_graphs

    def inspect(w, *a, **kw):
        out = orig(w, *a, **kw)
        m = w.model_runner
        req = m.req_to_token_pool
        pool = getattr(req, "mamba_pool", None)
        if pool is None:
            pool = getattr(getattr(req, "state", None), "pool", None)
        if pool is None:
            pool = getattr(
                getattr(m.attn_backend, "linear_attn_backend", None), "state_pool", None
            )
        c = getattr(pool, "mamba_cache", None)

        def tensor(t):
            if isinstance(t, (list, tuple)):
                return [tensor(x) for x in t]
            if not torch.is_tensor(t):
                return None
            return {
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "bytes": t.nbytes,
                "storage": t.untyped_storage().nbytes(),
            }

        info = {
            "pool_type": str(type(pool)),
            "req_type": str(type(req)),
            "req_fields": list(vars(req)),
            "kv_type": str(type(m.token_to_kv_pool)),
            "alloc_type": str(type(m.token_to_kv_pool_allocator)),
            "sampler": str(type(w._draft_sampler)),
            "replay": getattr(pool, "enable_linear_replayssm_spec", None),
            "state": {k: tensor(v) for k, v in vars(c).items()}
            if c is not None
            else {},
            "max_bs": getattr(m, "max_running_requests", None),
            "target_pool": m.max_total_num_tokens,
            "draft_pool": w.draft_model_runner.max_total_num_tokens,
        }
        write(L / (os.environ["NT_TAG"] + ".state.json"), info)
        return out

    W.init_cuda_graphs = inspect


def work(tag):
    import sglang

    mode, bs, frac, *extra = tag.split("_")
    b = int(bs)
    cfg = matrix.cfg_for(f"q38_SD_8_{bs}_{frac}_check")[-1]
    cfg.update(
        context_length=17024,
        chunked_prefill_size=256,
        enable_linear_replayssm_spec="r" in mode,
        enable_unified_memory="u" in mode,
    )
    if "fp" in extra:
        cfg.update(mamba_ssm_dtype="float32")
    if "bf" in extra:
        cfg.update(mamba_ssm_dtype="bfloat16")
    if "radix" in extra:
        cfg.update(disable_radix_cache=False)
    if "page" in extra:
        cfg.update(page_size=64)
    inputs = df.prompts("q38", [4096, 8192, 16384], max(b, 2))
    meta = dict(
        **base.manifest(),
        tag=tag,
        args=cfg,
        runner=sha(__file__),
        sglang=sglang.__version__,
        corpus=sha(night.R / "corpus.json"),
        prompt_script=sha(df.__file__),
        max_tokens=64,
        ignore_eos=True,
        greedy=True,
        warm=2,
    )
    meta["loaded"] = sglang.__file__
    if "main" in extra:
        assert str(P / "sg/python") in sglang.__file__
        meta["repo_pin"] = meta["SGLang"]
        meta["SGLang"] = "bc47ea1aa125e400342095b3cf0e6f550b9614f2"
        meta["source_only_import_version_from_installed_metadata"] = meta.pop("sglang")
    write(L / (tag + ".config.json"), meta)
    ev = [L / (tag + "." + s) for s in ("jsonl", "rids")]
    for f in ev:
        if f.exists():
            f.rename(P / (f.name + str(time.time_ns())))
    e = sglang.Engine(**cfg)

    def gen(batch, name=None):
        return e.generate(
            input_ids=batch,
            rid=[f"nt-{name}-{i}" for i in range(len(batch))] if name else None,
            sampling_params={
                "max_new_tokens": 64 if name else 24,
                "ignore_eos": True,
                "temperature": 0,
            },
        )

    try:
        short = [inputs[4096][0][-192:]]
        for _ in range(2):
            gen(short)
        results = []
        for l, n in [(4096, 1), (4096, 2), (8192, 2), (16384, 1)] + (
            [(16384, b)] if "test" in extra and b > 1 else []
        ):
            if guard.foreign(os.getsid(0), guard.pids(meta["uuid"])):
                raise RuntimeError("foreign")
            label = f"{l}-{n}"
            if n > b:
                continue
            if results and (l + 160) * n > read(L / (tag + ".mem.json"))["pool"]:
                continue
            outputs = gen(inputs[l][:n], label)
            gen(short)
            ids = [x["output_ids"] for x in outputs]
            assert all(len(i) == 64 for i in ids)
            results.append({"label": label, "ids": ids})
            write(L / (tag + ".outputs.json"), results)
            print("measured", label, flush=True)
    finally:
        e.shutdown()
    meta.update(
        outputs=results,
        memory=read(L / (tag + ".mem.json")),
        state=read(L / (tag + ".state.json")),
        traces=[sha(f) for f in ev],
    )
    write(L / (tag + ".done.json"), meta)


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
            "[sglang.srt.plugins]\nbsedge = q38_state_check:install\n"
        )
        with guard.singleton("q38_check"):
            for tag in sys.argv[1:]:
                if (L / (tag + ".done.json")).exists():
                    continue
                deadline = time.time() + 600
                try:
                    if not guard.run(
                        tag,
                        ["q38_state_check.py", "worker", tag],
                        extra={
                            "NT_MODEL": "q38",
                            "NT_WIDTH": "8",
                            "NT_TAG": tag,
                            "SGLANG_PLUGINS": "bsedge",
                            "PYTHONPATH": os.pathsep.join(
                                [str(plugin.parent), str(root / "scripts/experiments")]
                                + (
                                    [str(P / "sg/python"), str(P / "deps")]
                                    if "main" in tag
                                    else []
                                )
                            ),
                        },
                        wait_for=lambda end=deadline: time.time() > end,
                    ):
                        break
                except RuntimeError as ex:
                    print(ex, flush=True)
