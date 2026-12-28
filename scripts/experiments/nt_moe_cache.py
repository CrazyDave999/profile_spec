"""Use the project's matching x6 build of the SM120 FlashInfer kernel."""


def install():
    import importlib.metadata as md

    from flashinfer.jit.core import JitSpecNvcc
    from nt_matrix import R, sha

    so = R / "fused_moe_120_local.so"
    if not so.exists():
        return
    assert md.version("flashinfer-python") == "0.7.2" and md.version(
        "torch"
    ).startswith("2.14.1")
    assert sha(so) in (
        "73c9886a2782742ee7f126044cdd08d32846c30ccc3aae25b7b173bce82c8954",
        "7b6626ff9cb72232291958c81bc3bcba225ba2b11e323c708382e84c661c1db0",
    )
    original = JitSpecNvcc.try_load

    def cached(self):
        if self.name in {"gemm","fp4_gemm_cutlass_sm120","topk","fp4_quantization_120f","sampling","mxfp8_quantization_sm100","trtllm_utils","tinygemm2"}:
            from pathlib import Path
            for p in (self.jit_library_path,Path.home()/ "profile_spec"/".cache/sglang-cu130/.cache/flashinfer/0.7.2/120f/cached_ops"/self.name/(self.name+".so")):
                if p.is_file():
                    print("Using cached",self.name,sha(p),flush=True)
                    return self.load(p)
        if self.name == "fused_moe_120":
            print("Using x6 SM120 fused_moe_120_local.so", flush=True)
            return self.load(so)
        return original(self)

    JitSpecNvcc.try_load = cached
