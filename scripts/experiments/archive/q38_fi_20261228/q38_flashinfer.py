"""Run the native hybrid benchmark with one stock attention backend override."""

import os
import sys
from pathlib import Path
import time

import hybrid_refresh as h

L = h.root / "logs/q38_fi_20261228"
P = h.root / "profiles/q38_fi_20261228"
for d in (L, P):
    d.mkdir(exist_ok=True)
for m in (h, h.qc, h.src, h.guard, h.base, h.ctx, h.matrix, h.night):
    m.L = L
h.P = P


def install():
    import nt_moe_cache
    from sglang.srt.model_executor.runner import flashinfer_autotune as fi

    nt_moe_cache.install = lambda: None  # no cross-version JIT binaries
    replay = fi.uses_flashinfer_capture_replay
    h.install()
    fi.uses_flashinfer_capture_replay = replay
    print("Native FlashInfer replay policy restored", flush=True)


def work(tag):
    import nt_moe_cache

    nt_moe_cache.install = lambda: None
    cfg = h.matrix.cfg_for

    def backend(t):
        result = cfg(t)
        result[-1]["attention_backend"] = t.split("_")[-1]
        return result

    h.matrix.cfg_for = backend
    h.work(tag)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        work(sys.argv[2])
    else:
        plugin = P / "plugin/attncheck-1.dist-info"
        plugin.mkdir(exist_ok=True, parents=True)
        (plugin / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: attncheck\nVersion: 1\n"
        )
        (plugin / "entry_points.txt").write_text(
            "[sglang.srt.plugins]\nattncheck = q38_flashinfer:install\n"
        )
        import tempfile
        tmp = Path(tempfile.mkdtemp(prefix="q38-build-", dir="/dev/shm"))
        import atexit, shutil
        atexit.register(shutil.rmtree, tmp, ignore_errors=True)
        with h.guard.singleton("q38-fi"):
            for tag in sys.argv[1:]:
                if (L / (tag + ".done.json")).exists():
                    continue
                paths = [
                    plugin.parent,
                    h.root / "scripts/experiments",
                    h.upstream / "sg/python",
                    h.upstream / "deps",
                ]
                if "fi078" in tag.split("_"):
                    paths.append(h.upstream / "fi")
                opts = {
                    "NT_MODEL": tag.split("_")[0],
                    "NT_WIDTH": tag.split("_")[2],
                    "NT_TAG": tag,
                    "SGLANG_PLUGINS": "attncheck" if tag.split("_")[1] in ("AR","SD") else "",
                    "TMPDIR": str(tmp),
                    "PYTHONPATH": os.pathsep.join(map(str, paths)),
                }
                end = time.time() + 90
                try:
                    h.guard.run(
                    tag,
                    ["q38_flashinfer.py", "worker", tag],
                    extra=opts,
                    wait_for=lambda end=end: time.time() > end,
                )
                except RuntimeError as exc:
                    print(exc, flush=True)
