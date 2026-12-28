"""Matched BS=1 native DFlash2 and Qwen3-8B DFlash context-length experiments."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import sync_pool_native as src
from sync_pool_native import base, ctx, guard, matrix, night, read, root, sha, write

NAME = "dflash2_long_20261227"
OUT = root / "logs" / NAME
P = root / "profiles" / NAME
for path in [P, OUT]:
    path.mkdir(exist_ok=True, parents=True)
src.L = guard.L = base.L = ctx.L = matrix.L = night.L = OUT


def install():
    src.install()
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2 as W

    orig = W.init_cuda_graphs

    def capture(w, *args, **kw):
        ans = orig(w, *args, **kw)
        write(
            OUT / (os.environ["NT_TAG"] + ".sampler.json"),
            {
                "sampler": str(type(w._draft_sampler)),
                "model": str(type(w.draft_model_runner.model)),
                "window": w.draft_window_size,
            },
        )
        return ans

    W.init_cuda_graphs = capture


def prompts(model, lengths, count):
    from tokenizers import Tokenizer

    dataset = read(night.R / "corpus.json")
    tok = Tokenizer.from_file(
        str(Path.home() / "models" / night.SPECS[model][0] / "tokenizer.json")
    )

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    demo = [enc(x) for x in dataset["demo"]]
    start, end = (
        ("<bos><|turn>user\n", "<turn|>\n<|turn>model\n")
        if model == "gemma"
        else (
            "<|im_start|>user\n",
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
    )
    prefix = enc(start + "Here are worked examples. Solve the final problem.\n\n")
    data = {l: [] for l in lengths}
    for i, q in enumerate(dataset["questions"]["gsm8k"][:count]):
        last = enc(q + end)
        history = []
        for j in range(len(demo)):
            history.extend(demo[(23 * i + j) % len(demo)])
            if len(history) >= 16384:
                break
        older = []
        for j in range(1, len(demo)):
            older.append(demo[(23 * i - j) % len(demo)])
            if j % 32 == 0 and sum(map(len, older)) + len(history) >= max(lengths):
                break
        history = [v for x in reversed(older) for v in x] + history
        for l in lengths:
            tokens = prefix + history[-(l - len(last) - len(prefix)) :] + last
            assert len(tokens) == l
            data[l].append(tokens)
    return data


def work(tag):
    import sglang

    model, role, w, _, cfg = matrix.cfg_for(tag)
    assert w == 8 and cfg["max_running_requests"] == 1
    maxk, count = map(int, tag.split("_")[-2:])
    lengths = [
        k * 1024
        for k in [4, 8, 16, 24, 32, 39, 48, 64, 96, 127]
        if k <= maxk and (k != 39 or model in ("q3v2", "q3"))
    ]
    cfg.update(
        context_length=maxk * 1024 + 512,
        cuda_graph_bs_decode=[1],
        chunked_prefill_size=256 if model == "q38" else 512,
        log_level="warning",
    )
    inputs = prompts(model, lengths, count)
    draft = Path(cfg["speculative_draft_model_path"])
    conf = read(draft / "config.json")
    expected = "DFlashDraftModel" if model == "q3" else "DFlash2DraftModel"
    assert conf["architectures"] == [expected]
    meta = dict(
        **base.manifest(),
        model=model,
        mode=role,
        width=w,
        args=cfg,
        tag=tag,
        runner=sha(__file__),
        sglang=sglang.__version__,
        greedy=True,
        ignore_eos=True,
        generated=128,
        warm=2,
        inputs_sha=hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
        deps={x.__name__: sha(x.__file__) for x in [matrix, night, base, ctx, src]},
    )
    meta.update(
        corpus=sha(night.R / "corpus.json"),
        draft_config=conf,
        draft_weight=str((draft / "model.safetensors").resolve()),
        target=str(Path(cfg["model_path"]).resolve()),
        lengths=lengths,
        count=count,
    )
    folder = OUT / tag
    folder.mkdir(exist_ok=True)
    files = [OUT / f"{tag}.{ext}" for ext in ("jsonl", "rids")]
    for p in files:
        if p.exists():
            p.replace(P / (p.name + str(time.time_ns())))
    write(folder / f"config-{os.getpid()}.json", meta)
    engine = sglang.Engine(**cfg)

    def call(batch, name=None, num=32):
        return engine.generate(
            input_ids=batch,
            rid=[f"nt-{name}-{i}" for i in range(len(batch))] if name else None,
            sampling_params={
                "temperature": 0,
                "ignore_eos": True,
                "max_new_tokens": num,
            },
        )

    try:
        short = [inputs[16384][0][-192:]]
        for name in [None, None, "warm", None]:
            call(short, name)
        for p in files:
            p.replace(P / (p.name + ".warm"))
        mem = read(OUT / (tag + ".mem.json"))
        sampler = read(OUT / (tag + ".sampler.json"))
        print("Ready", mem, sampler, flush=True)
        meta.update(memory=mem, sampler=sampler, cells=[], skipped=[])
        for l in lengths:
            if mem["pool"] < l + 160 + 64:
                meta["skipped"].append(l)
                continue
            meta["cells"].extend((l, 1, i) for i in range(count))
        assert meta["cells"]
        write(OUT / (tag + ".partial.json"), meta)
        for l, b, rep in meta["cells"]:
            label = f"{l}-{b}-{rep}"
            p = folder / (label + ".json")
            if p.exists():
                continue
            if guard.foreign(os.getsid(0), guard.pids(meta["uuid"])):
                raise RuntimeError("foreign")
            idx = [rep]
            outputs = call([inputs[l][j] for j in idx], label, 128)
            call(short)
            tokens = [x["output_ids"] for x in outputs]
            assert len(tokens) == b and all(len(y) == 128 for y in tokens)
            rows = list(map(json.loads, files[0].read_text().splitlines()))
            assert len(rows) == len(files[1].read_text().splitlines()) > 0
            for f in files:
                f.replace(p.with_suffix(f.suffix))
            write(
                p,
                {
                    "pid": os.getpid(),
                    "length": l,
                    "bs": b,
                    "rep": rep,
                    "indices": idx,
                    "tokens": tokens,
                    "rows_sha": sha(p.with_suffix(".jsonl")),
                    "rids_sha": sha(p.with_suffix(".rids")),
                },
            )
            print(
                "measured", label, "max active", max(r["bs"] for r in rows), flush=True
            )
    finally:
        engine.shutdown()
    write(OUT / (tag + ".done.json"), meta)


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
            "[sglang.srt.plugins]\nbsedge = dflash2_long:install\n"
        )
        with guard.singleton("dflash2_long"):
            for tag in sys.argv[1:]:
                if (OUT / (tag + ".done.json")).exists():
                    continue
                deadline = time.time() + 3600
                try:
                    if not guard.run(
                        tag,
                        ["dflash2_long.py", "worker", tag],
                        extra={
                            "NT_MODEL": tag.split("_")[0],
                            "NT_WIDTH": tag.split("_")[2],
                            "NT_TAG": tag,
                            "SGLANG_PLUGINS": "bsedge",
                            "PYTHONPATH": os.pathsep.join(
                                [str(plugin.parent), str(root / "scripts/experiments")]
                            ),
                        },
                        wait_for=lambda limit=deadline: time.time() > limit,
                    ):
                        break
                except RuntimeError as exc:
                    print(exc, flush=True)
