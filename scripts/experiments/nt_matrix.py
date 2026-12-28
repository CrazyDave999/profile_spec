"""Guarded 5090 multi-model runs. Use the SGLang venv."""

import os
import sys
import time
from pathlib import Path

import nt_night as night
from nt_night import base, guard, read, root, sha, write

L = root / "logs/nt_matrix_20261224"
R = root / "profiles/nt_matrix_20261224"
for p in (L, R):
    p.mkdir(exist_ok=True, parents=True)
guard.L = night.L = base.L = L
night.SPECS["oss"] = ("gpt-oss-20b", "gpt-oss-20b-dflash", "fa4")
night.SPECS["a3b"] = ("a3b-nvfp4", "dflash-a3b", "triton")


def install():
    if os.environ["NT_MODEL"] in ("oss", "a3b", "q38", "gemma", "q3v2"):
        import nt_moe_cache

        nt_moe_cache.install()
    night.install()


def cfg_for(tag):
    model, role, ws, bs, frac, *_ = tag.split("_")
    width = int(ws)
    t, d, attn = night.SPECS[model]
    grid = sorted(
        {
            i
            for i in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256]
            if i < int(bs)
        }
        | {int(bs)}
    )
    cfg = dict(
        model_path=str(Path.home() / "models" / t),
        attention_backend=attn,
        mem_fraction_static=int(frac) / 100,
        max_running_requests=max(grid),
        context_length=17024,
        cuda_graph_max_bs_decode=max(grid),
        cuda_graph_bs_decode=grid,
        encoder_bootstrap_port=0,
        disable_radix_cache=True,
        log_level="info",
        cuda_graph_backend_prefill="disabled",
        chunked_prefill_size=1024,
        random_seed=42,
    )
    if model == "a3b":
        cfg.update(moe_runner_backend="flashinfer_cutlass", dtype="bfloat16")
    if model == "oss":
        cfg.update(moe_runner_backend="flashinfer_mxfp4", dtype="bfloat16")
    if model in ("q35", "q38", "a3b"):
        cfg.update(language_only=True)
    if width > 1:
        cfg.update(
            speculative_algorithm="DFLASH",
            speculative_draft_model_path=str(Path.home() / "models" / d),
            speculative_num_draft_tokens=width,
            speculative_draft_attention_backend="fa4",
        )
    return model, role, width, grid, cfg


def corpus(model):
    if model != "oss":
        return night.prompts(model)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path.home() / "models/gpt-oss-20b/tokenizer.json"))
    demo = [
        tok.encode(x, add_special_tokens=False).ids
        for x in read(night.R / "corpus.json")["demo"]
    ]
    ids = [
        x["input_ids"]
        for x in read(root / "data/moe_sd_20261106/gsm8k.json")["prompts"]
    ]
    out = {"gsm8k": ids}
    for length in (1024, 4096, 8192, 16384):
        out[str(length)] = []
        for i, s in enumerate(ids):
            k = s.index(200008, s.index(200006, 1)) + 1
            pre = tok.encode(
                "Here are worked examples. Solve the final problem.\n\n",
                add_special_tokens=False,
            ).ids
            for x in demo[i * 23 :]:
                if len(s) + len(pre) + len(x) > length:
                    break
                pre.extend(x)
            out[str(length)].append(s[:k] + pre + s[k:])
    return out


def work(tag):
    model, role, w, grid, cfg = cfg_for(tag)
    meta = base.manifest()
    folder = L / tag
    folder.mkdir(exist_ok=True)
    meta.update(
        args=cfg, model=model, width=w, runner_sha=sha(__file__), mode=role, tag=tag
    )
    if role in ("T", "D"):
        import nt_detached

        nt_detached.work(meta)
        return
    import sglang

    ids = corpus(model)
    meta.update(
        warm=2,
        greedy=True,
        ignore_eos=True,
        generated=96,
        sglang=sglang.__version__,
        corpus=sha(night.R / "corpus.json"),
        input_sha=sha(root / "data/moe_sd_20261106/gsm8k.json")
        if model == "oss"
        else None,
    )
    write(folder / f"config-{os.getpid()}.json", meta)
    tmp = L / (tag + ".jsonl")
    if tmp.exists():
        tmp.rename(R / (tag + str(time.time_ns()) + ".partial"))
    e = sglang.Engine(**cfg)

    def call(batch, key=None):
        return e.generate(
            input_ids=batch,
            rid=[f"nt-{key}-{i}" for i in range(len(batch))] if key else None,
            sampling_params=dict(
                temperature=0,
                max_new_tokens=96 if key and key != "warm" else 32,
                ignore_eos=True,
            ),
        )

    def warm():
        call([ids["gsm8k"][0]])

    try:
        warm()
        warm()
        call([ids["gsm8k"][0]], "warm")
        warm()
        tmp.replace(R / (tag + "-warm.jsonl"))
        mem = L / (tag + ".mem.json")
        pool = read(mem)["pool"]
        for ds in ["gsm8k", "4096", "1024", "8192", "16384"]:
            for b in grid:
                if "wide" in tag and b <= 32:
                    continue
                if "short" in tag and not ((ds=="gsm8k" and b>=32) or (ds=="1024" and b>=(128 if w==1 else 64)) or (ds=="4096" and w>1 and b==48)):
                    continue
                if (
                    model == "a3b"
                    and b > 2
                    and ds in ("8192", "16384")
                    and b not in (4, 8, 16)
                ):
                    continue
                if b in (3, 6, 12, 24, 48) and b != max(grid) and "short" not in tag:
                    continue
                batch = [ids[ds][i % 32] for i in range(b)]
                if sum(map(len, batch)) + b * (110 + 2 * w) > pool * 0.97:
                    break
                name = f"{ds}-{b}"
                path = folder / (name + ".jsonl")
                if path.exists():
                    continue
                if guard.foreign(os.getsid(0), guard.pids(meta["uuid"])):
                    raise RuntimeError("foreign GPU process")
                t = time.monotonic()
                outputs = call(batch, name)
                wall = time.monotonic() - t
                warm()
                assert (
                    all(len(o["output_ids"]) == 96 for o in outputs)
                    and len(outputs) == b
                )
                write(
                    path.with_suffix(".json"),
                    dict(
                        dataset=ds,
                        bs=b,
                        lengths=list(map(len, batch)),
                        pid=os.getpid(),
                        memory=read(mem),
                        rows_sha=sha(tmp),
                        generate_wall_s=wall,
                        output_tokens=96,
                    ),
                )
                tmp.replace(path)
                print("complete", name, round(wall, 3), flush=True)
    finally:
        e.shutdown()
    write(L / (tag + ".done.json"), meta)


def launch(tags):
    plugin = R / "plug/ntmatrix-1.dist-info"
    plugin.mkdir(exist_ok=True, parents=True)
    (plugin / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: ntmatrix\nVersion: 1\n"
    )
    (plugin / "entry_points.txt").write_text(
        "[sglang.srt.plugins]\nntmatrix = nt_matrix:install\n"
    )
    with guard.singleton("queue" + tags[0]):
        for tag in tags:
            if (L / (tag + ".done.json")).exists():
                continue
            m, role, w, _, cfg = cfg_for(tag)
            if not Path(cfg["model_path"]).exists():
                raise RuntimeError(cfg["model_path"])
            try:
                guard.run(
                    tag,
                    ["nt_matrix.py", "worker", tag],
                    extra=dict(
                        NT_TAG=tag,
                        NT_WIDTH=str(w),
                        NT_MODEL=m,
                        SGLANG_PLUGINS="ntmatrix" if role not in ("T", "D") else "",
                        PYTHONPATH=os.pathsep.join(
                            [str(plugin.parent), str(root / "scripts/experiments")]
                        ),
                    ),
                )
            except RuntimeError as e:
                print(tag, e, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        work(sys.argv[2])
    else:
        launch(sys.argv[1:])
