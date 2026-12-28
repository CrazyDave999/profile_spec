"""Reuse the exact local SM120 FlashInfer extension from the first measured replay."""

from importlib import import_module

from q38_cut import ROOT, sha


def cached_kernel():
    path = (
        ROOT
        / ".cache/sglang-cu130/.cache/flashinfer/0.7.2/120f/cached_ops/topk/topk.so"
    )
    # SGLang and standalone compilation choose different flags in the same JIT
    # directory. Reuse only the already tested binary of this experiment.
    if (
        not path.exists()
        or sha(path)
        != "8c9e4ac051d5a032052068b47f7628213b8605eff1b7c4c7b5d7deda464c866c"
    ):
        return
    target = import_module("flashinfer.topk")
    original = target.gen_topk_module

    class Built:
        def build_and_load(self):
            return original().load(path)

    target.gen_topk_module = Built
    try:
        target.get_topk_module()
    finally:
        target.gen_topk_module = original
