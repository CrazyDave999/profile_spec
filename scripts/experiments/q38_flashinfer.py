"""Guarded Qwen3.8-27B sweep with the pinned SGLang + FlashInfer 0.7.8 stack."""

import functools
import os
import sys
import tempfile
import time

import hybrid_refresh as h

L = h.root / "logs/q38_fi_20261228"
P = h.root / "profiles/q38_fi_20261228"
for d in (L, P):
    d.mkdir(exist_ok=True)
for m in (h, h.qc, h.src, h.guard, h.base, h.ctx, h.matrix, h.night):
    m.L = L
h.P = P


def observe_backend():
    import importlib.metadata

    import nt_moe_cache
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend as Hybrid,
    )

    assert importlib.metadata.version("flashinfer-python") == "0.7.8"
    nt_moe_cache.install = lambda: None  # 0.7.2 cache shim is not applicable
    init = Hybrid.__init__

    @functools.wraps(init)
    def record(self, *args, **kwargs):
        init(self, *args, **kwargs)
        print(
            "Resolved attention:",
            type(self.full_attn_backend),
            type(self.linear_attn_backend),
            flush=True,
        )

    Hybrid.__init__ = record


def install():
    observe_backend()
    h.install()


def work(tag):
    if tag.split("_")[1] in ("T", "D"):
        observe_backend()
    cfg = h.matrix.cfg_for

    def backend(t):
        result = cfg(t)
        result[-1]["attention_backend"] = "flashinfer"
        return result

    h.matrix.cfg_for = backend
    h.work(tag)


def sweep(tags, tmp):
    plugin = P / "plugin/attncheck-1.dist-info"
    plugin.mkdir(exist_ok=True, parents=True)
    (plugin / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: attncheck\nVersion: 1\n"
    )
    (plugin / "entry_points.txt").write_text(
        "[sglang.srt.plugins]\nattncheck = q38_flashinfer:install\n"
    )
    paths = [
        plugin.parent,
        h.root / "scripts/experiments",
        h.upstream / "sg/python",
        h.upstream / "deps",
        h.upstream / "fi",
    ]
    for tag in tags:
        assert tag.startswith("q38_") and tag.endswith("_fi078_flashinfer")
        if (L / (tag + ".done.json")).exists():
            continue
        opts = {
            "NT_MODEL": "q38",
            "NT_WIDTH": tag.split("_")[2],
            "NT_TAG": tag,
            "SGLANG_PLUGINS": "attncheck" if tag.split("_")[1] in ("AR", "SD") else "",
            "TMPDIR": tmp,
            "PYTHONPATH": os.pathsep.join(map(str, paths)),
        }
        end = time.time() + 2400
        try:
            h.guard.run(
                tag,
                ["q38_flashinfer.py", "worker", tag],
                extra=opts,
                wait_for=lambda end=end: time.time() > end,
            )
        except RuntimeError as exc:
            print(exc, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        work(sys.argv[2])
    else:
        with (
            h.guard.singleton("q38-fi"),
            tempfile.TemporaryDirectory(prefix="q38-build-", dir="/dev/shm") as tmp,
        ):
            sweep(sys.argv[1:], tmp)
