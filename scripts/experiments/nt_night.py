"""Native decode intervention. One GPU per guarded worker, restart at cell boundaries."""

import os
import sys
import time
from pathlib import Path

import nt_curve as base
from nt_curve import guard, read, root, sha, write

L = root / "logs/nt_night_20261224"
R = root / "profiles/nt_night_20261224"
L.mkdir(exist_ok=True, parents=True)
R.mkdir(exist_ok=True, parents=True)
base.L = guard.L = L
SPECS = {
    "q3": ("Qwen3-8B", base.models()[1].name, "fa4"),
    "q3v2": ("Qwen3-8B", "qwen3-8b-dflash2-sglang", "fa4"),
    "q38": ("q38-nvfp4", "dflash2-q38", "triton"),
    "q35": ("Qwen3.5-9B", "dflash-q35-9b", "triton"),
    "gemma": (
        "gemma4-e2b",
        str(root / "profiles/early_hybrid_20261216/gemma/sglang_draft"),
        "triton",
    ),
}


def make():
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(base.models()[0] / "tokenizer.json"))
    home = Path.home()
    path = next(
        (home / ".cache/huggingface/hub/datasets--openai--gsm8k/snapshots").glob(
            "740312*/main/train-*.parquet"
        )
    )
    demo = pq.read_table(path).slice(0, 1024).to_pylist()
    records = {}
    for ds in ("gsm8k", "humaneval", "mt_bench", "math500"):
        data = read(root / "data/jetspec_paper" / (ds + ".json"))
        records[ds] = [
            tk.decode(r["token_ids"], skip_special_tokens=False)
            .split("user\n", 1)[1]
            .split("<|im_end|>")[0]
            for r in data
        ]
    write(
        R / "corpus.json",
        {
            "demo": [r["question"] + "\n" + r["answer"] + "\n\n" for r in demo],
            "questions": records,
            "train_source": str(path.parent.parent.name),
            "sha_train": sha(path),
        },
    )


STAIRS = (24576, 18432, 16384, 20480, 26624, 12288, 14336, 22528, 28672, 31744)


def prompts(model, stairs=False):
    from tokenizers import Tokenizer

    source = read(R / "corpus.json")
    tk = Tokenizer.from_file(
        str(Path.home() / "models" / SPECS[model][0] / "tokenizer.json")
    )

    def enc(s):
        return tk.encode(s, add_special_tokens=False).ids

    def wrap(s):
        if model == "gemma":
            return "<bos><|turn>user\n" + s + "<turn|>\n<|turn>model\n"
        return (
            "<|im_start|>user\n"
            + s
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    out = {ds: [enc(wrap(s)) for s in ss] for ds, ss in source["questions"].items()}
    if model == "q3" and (root / "data/jetspec_paper").exists():
        for ds, tokens in out.items():
            assert tokens == [
                r["token_ids"]
                for r in read(root / "data/jetspec_paper" / (ds + ".json"))
            ], ds
    examples = source["demo"]
    lens = [len(enc(x)) for x in examples]
    for n in STAIRS if stairs else [1024, 4096, 8192, 16384]:
        batch = []
        for i, s in enumerate(source["questions"]["gsm8k"]):
            text = "Here are worked examples. Solve the final problem.\n\n"
            size = len(enc(wrap(text + s)))
            start = i * 23
            for j in range(start, len(examples)):
                if size + lens[j] > n:
                    break
                text += examples[j]
                size += lens[j]
            batch.append(enc(wrap(text + s)))
        out[str(n)] = batch
    return out


def install_misses(tag):
    """Emulate a missing draft by committing just the first true token.

    Changes the next verification prefix. Keeps actual greedy target and
    full native graph replay. Do not use these cells for service times.
    """
    import functools
    import json
    import torch
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2 as worker

    if getattr(worker, "_nt_misses", False):
        return
    worker._nt_misses = True
    p = int(tag.split("_drop")[-1]) / 100
    assert tag.startswith("q3_") and 0 <= p <= 1
    active = []
    original = worker._accept_block
    step = worker.forward_batch_generation
    table = None
    name = None

    @functools.wraps(step)
    def advance(self, batch, *args, **kwargs):
        nonlocal table, name
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            if active:
                with (L / (tag + ".policy.jsonl")).open("a") as file:
                    for rid, mask, prior, actual in active:
                        file.write(
                            json.dumps(
                                dict(
                                    rid=rid,
                                    mask=mask.tolist(),
                                    prior=prior.tolist(),
                                    actual=actual.tolist(),
                                )
                            )
                            + "\n"
                        )
                active.clear()
            name = None
        elif not batch.forward_mode.is_idle():
            rid = batch.reqs[0].rid
            name = rid if rid.startswith("nt-") else None
            if table is None:
                table = (
                    torch.rand(
                        (256, 64),
                        device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(140),
                    )
                    < p
                )
        return step(self, batch, *args, **kwargs)

    @functools.wraps(original)
    def choose(self, **kw):
        k, c, a, tokens, lens = original(self, **kw)
        if name is None:
            return k, c, a, tokens, lens
        rid = name.rsplit("-", 1)[0]
        rep = int(rid.rsplit("-", 1)[-1])
        pos = len(active)
        # Distinct prompt sets have different offsets. The same masks are
        # used for all policies, with nested thresholds.
        mask = table[(pos + rep * 37) % 256, : len(c)] & (pos > 0)
        cx = torch.where(mask, 1, c)
        active.append((rid, mask, c.clone(), cx.clone()))
        return (
            torch.where(mask, 0, k),
            cx,
            torch.where(mask, tokens[:, 0], a),
            tokens,
            None,
        )

    worker._accept_block = choose
    worker.forward_batch_generation = advance


def install():
    if "_real_" in os.environ["NT_TAG"]:
        import nt_real

        nt_real.install(os.environ["NT_TAG"])
    if "_drop" in os.environ["NT_TAG"]:
        install_misses(os.environ["NT_TAG"])
    if os.environ["NT_WIDTH"] == "1":
        import nt_native_ar

        nt_native_ar.tag = os.environ["NT_TAG"]
        nt_native_ar.L = L
        nt_native_ar.install()
    else:
        if os.environ["NT_MODEL"] == "gemma":
            from sglang.srt.models.gemma3_causal import (
                Gemma3TextScaledWordEmbedding as Emb,
            )

            if not hasattr(Emb, "org_vocab_size"):
                Emb.org_vocab_size = property(lambda e: e.num_embeddings)
        if os.environ["NT_MODEL"] == "q38" and os.environ["NT_WIDTH"] == "2":
            from sglang.srt.models import dflash

            original = dflash._project_candidate_logits

            def contiguous_head(hidden, *args, **kwargs):
                # Removing the anchor from W2 leaves a non-contiguous B x H
                # slice. FlashInfer's FP4 projection requires packed rows.
                return original(hidden.contiguous(), *args, **kwargs)

            dflash._project_candidate_logits = contiguous_head
        base.install()


def spec(tag):
    model, w, cap, frac, *subset = tag.split("_")
    return model, int(w), int(cap), int(frac) / 100, subset


def work(tag):
    import sglang

    model, w, cap, frac, subset = spec(tag)
    meta = base.manifest()
    target, drafter, attn = SPECS[model]
    home = Path.home() / "models"
    grid = sorted(
        {
            b
            for b in [
                1,
                2,
                4,
                6,
                8,
                12,
                16,
                20,
                24,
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
                512,
            ]
            if b < cap
        }
        | {cap}
    )
    cfg = {
        "model_path": str(home / target),
        "attention_backend": attn,
        "mem_fraction_static": frac,
        "max_running_requests": cap,
        "context_length": 17024,
        "cuda_graph_max_bs_decode": cap,
        "cuda_graph_bs_decode": grid,
        "encoder_bootstrap_port": 0,
        "disable_radix_cache": True,
        "log_level": "info",
        "cuda_graph_backend_prefill": "disabled",
        "chunked_prefill_size": 2048,
    }
    if model in ["q35", "q38"]:
        cfg.update(language_only=True)
        # A tag is a requested upper limit. Enforce the actually available
        # GDN state budget. These targets are not KDA models.
        if w > 1 and "exact" not in subset:
            caps = {"q38": {8: 2, 4: 4, 2: 8}, "q35": {16: 4, 8: 8, 4: 16, 2: 32}}
            cap = min(cap, caps[model][w])
            grid = [b for b in grid if b <= cap]
            cfg.update(
                max_running_requests=cap,
                cuda_graph_max_bs_decode=cap,
                cuda_graph_bs_decode=grid,
                mem_fraction_static=max(frac, 0.90 if model == "q38" else 0.86),
                chunked_prefill_size=1024,
            )
    if w > 1:
        if "onlyd" in subset:
            assert model in ("q3", "q3v2", "q35", "q38") and "isolate" not in subset
            # The native D runner, logits, KV update, and the shared embedding
            # remain intact. Retain enough target layers to feed every tap.
            depth = {"q3": 6, "q3v2": 6, "q35": 12, "q38": 8}[model]
            for is_t, path in [(True, target), (False, drafter)]:
                folder = R / ("stub-lite-" + model + ("-t" if is_t else "-d"))
                folder.mkdir(exist_ok=True)
                raw = home / path
                aux = read(raw / "config.json")
                if is_t:
                    text = aux.get("text_config", aux)
                    text["num_hidden_layers"] = depth
                    if "layer_types" in text:
                        text["layer_types"] = text["layer_types"][:depth]
                    cfg["model_path"] = str(folder)
                else:
                    count = len(aux["dflash_config"]["target_layer_ids"])
                    assert count < depth
                    aux["dflash_config"]["target_layer_ids"] = list(range(count))
                    aux["num_target_layers"] = depth
                    drafter = str(folder)
                for f in raw.iterdir():
                    if (
                        f.is_file()
                        and f.name != "config.json"
                        and not (folder / f.name).exists()
                    ):
                        (folder / f.name).symlink_to(f)
                write(folder / "config.json", aux)
        if "isolate" in subset:
            # Capacity and T latency only. Retain a minimal resident proposer
            # and its KV/graphs to exercise the full native verification path.
            # Neither acceptance nor draft speed can be used for this arm.
            folder = R / ("stub-" + model)
            folder.mkdir(exist_ok=True)
            raw = home / drafter
            draft_cfg = read(raw / "config.json")
            assert draft_cfg["dflash_config"]["target_layer_ids"]
            draft_cfg["num_hidden_layers"] = 1
            draft_cfg["layer_types"] = draft_cfg["layer_types"][:1]
            for f in raw.glob("*.safetensors"):
                if not (folder / f.name).exists():
                    (folder / f.name).symlink_to(f)
            write(folder / "config.json", draft_cfg)
            drafter = str(folder)
        cfg.update(
            speculative_algorithm="DFLASH",
            speculative_draft_model_path=str(home / drafter),
            speculative_num_draft_tokens=w,
            speculative_draft_attention_backend="fa4",
        )
    if "small" in subset:
        cfg.update(context_length=4352, chunked_prefill_size=1024)
    if "tiny" in subset:
        cfg.update(
            context_length=2048, max_total_tokens=4096, chunked_prefill_size=1024
        )
    if "edge" in subset:
        grid = sorted(
            {
                b
                for b in [
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    9,
                    10,
                    11,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                    18,
                    19,
                    20,
                    24,
                    32,
                    40,
                    48,
                    52,
                    56,
                    60,
                    64,
                    68,
                    72,
                    76,
                    80,
                    96,
                    128,
                    160,
                    192,
                    224,
                    256,
                    288,
                    320,
                    384,
                ]
                if b < cap
            }
            | {cap}
        )
        cfg.update(cuda_graph_bs_decode=grid, chunked_prefill_size=1024)
    if "focus" in subset:
        assert "onlyd" in subset
        grid = [
            v
            for v in [1, 4, 5, 6, 8, 10, 11, 12, 15, 16, 20, 22, 24, 25, 28]
            if v < cap
        ] + [cap]
        cfg.update(cuda_graph_bs_decode=grid)
    if "matched" in subset:
        assert "edge" in subset
        cfg.update(chunked_prefill_size=512)
    if "isolate" in subset:
        assert "exact" in subset and w > 1
    swe = "swe" in subset
    stairs = "stairs" in subset or (swe and "real" not in subset)
    if stairs:
        assert model in ("q3", "q3v2") and "edge" in subset
        grid = sorted(
            set(range(1, min(cap + 1, 9)))
            | {
                v
                for v in [9, 10, 12, 15, 16, 18, 20, 22, 24, 28, 30, 32, 36]
                if v < cap
            }
            | {cap}
        )
        cfg.update(
            context_length=32512, cuda_graph_bs_decode=grid, chunked_prefill_size=768
        )
    if "tight" in subset:
        assert stairs
        cfg.update(chunked_prefill_size=512)
    quality = "real" in subset
    if quality:
        assert (model, w, cap) in (("q3", 16, 1), ("q3v2", 8, 1))
        cfg.update(context_length=32512, chunked_prefill_size=1024)
    ids = prompts(model, (stairs or quality) and not swe)
    if swe:
        ids.update(read(R / "swe.json"))
        meta["swe_inputs"] = sha(R / "swe.json")
    folder = L / tag
    folder.mkdir(exist_ok=True)
    meta.update(
        args=cfg,
        model=model,
        width=w,
        runner_sha=sha(__file__),
        pack_selector_input=(model == "q38" and w == 2),
        corpus_sha=sha(R / "corpus.json"),
        native_ar_sha=sha(root / "scripts/experiments/nt_native_ar.py"),
        warm=2,
        sglang=sglang.__version__,
        greedy=True,
        ignore_eos=True,
        generated=48 if "isolate" in subset or "onlyd" in subset else 128,
        draft_only="onlyd" in subset,
        verify_only="isolate" in subset,
    )
    write(folder / f"config-{os.getpid()}.json", meta)
    tmp = L / (tag + ".jsonl")
    if tmp.exists():
        tmp.rename(R / (tag + str(time.time_ns()) + ".partial"))
    e = sglang.Engine(**cfg)
    try:

        def warm():
            e.generate(
                input_ids=ids["gsm8k"][0],
                sampling_params={
                    "temperature": 0,
                    "max_new_tokens": 40,
                    "ignore_eos": True,
                },
            )

        warm()
        warm()
        if stairs:
            e.generate(
                input_ids=[ids["gsm8k"][0]],
                rid=["nt-admit-1-0-0"],
                sampling_params={
                    "temperature": 0,
                    "max_new_tokens": 40,
                    "ignore_eos": True,
                },
            )
            warm()
            assert (L / (tag + ".mem.json")).exists()
            tmp.replace(R / (tag + "-admission-" + str(os.getpid()) + ".jsonl"))
        plan = []
        # First establish short, compute-heavy and long, memory-heavy anchors.
        for ds in (
            ["swe26", "swe20"]
            if swe
            else ["gsm8k", "24576", "16384", "18432", "26624"]
            if quality
            else [str(v) for v in STAIRS]
            if stairs
            else [
                "gsm8k",
                "4096",
                "humaneval",
                "16384",
                "mt_bench",
                "1024",
                "8192",
                "math500",
            ]
        ):
            if (
                not swe
                and quality
                and ds not in ("gsm8k", "16384", "18432", "24576", "26624")
            ):
                continue
            if "tight" in subset and ds not in (
                "18432",
                "24576",
                "26624",
                "20480",
                "swe20",
                "swe26",
                "16384",
            ):
                continue
            if "select" in subset and ds not in (
                "16384",
                "18432",
                "24576",
                "26624",
                "swe20",
                "swe26",
            ):
                continue
            if "focus" in subset and ds not in ("8192", "16384"):
                continue
            if "matched" in subset and ds not in ("4096", "8192", "16384"):
                continue
            if (
                not stairs
                and not swe
                and "edge" in subset
                and ds
                not in (
                    "gsm8k",
                    "1024",
                    "4096",
                    "8192",
                    "16384",
                )
            ):
                continue
            if "long" in subset and not ds.isdigit():
                continue
            if "short" in subset and ds.isdigit():
                continue
            if "mini" in subset and ds not in ("gsm8k", "humaneval", "4096"):
                continue
            for b in grid:
                if "_drop" in tag and b != {"4096": 16, "8192": 8, "16384": 4}.get(ds):
                    continue
                if (
                    not stairs
                    and "onlyd" in subset
                    and "focus" not in subset
                    and b
                    not in (
                        1,
                        2,
                        4,
                        6,
                        8,
                        10,
                        12,
                        16,
                        20,
                        24,
                        32,
                        40,
                        48,
                        56,
                        64,
                        80,
                        96,
                        128,
                        160,
                        192,
                        224,
                        256,
                        cap,
                    )
                ):
                    continue
                if (
                    "edge" not in subset
                    and ds not in ("gsm8k", "4096")
                    and b
                    not in [
                        1,
                        2,
                        4,
                        8,
                        16,
                        32,
                        48,
                        64,
                        96,
                        128,
                        192,
                        256,
                        cap,
                    ]
                ):
                    continue
                if "quick" in subset and b not in [
                    1,
                    4,
                    8,
                    16,
                    32,
                    48,
                    64,
                    96,
                    128,
                    cap,
                ]:
                    continue
                if ds.isdigit() and b > 128:
                    continue
                c = folder / f"{ds}-{b}.jsonl"
                if c.exists():
                    continue
                prompts_b = [ids[ds][j % len(ids[ds])] for j in range(b)]
                maxlen = max(map(len, prompts_b))
                if maxlen + 160 > cfg["context_length"]:
                    continue
                if (L / (tag + ".mem.json")).exists():
                    pool = read(L / (tag + ".mem.json"))["pool"]
                    if "edge" in subset:
                        budget = sum(map(len, prompts_b)) + b * (132 + 2 * w)
                        if budget > pool * 0.99:
                            continue
                        if stairs:
                            cap_bs = min(
                                cap,
                                int(
                                    pool
                                    * 0.99
                                    // (max(map(len, ids[ds])) + 132 + 2 * w)
                                ),
                            )
                            if "onlyd" in subset:
                                if b not in (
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
                                    15,
                                    16,
                                    20,
                                    max(v for v in grid if v <= cap_bs),
                                ):
                                    continue
                            elif b != cap_bs and not (
                                b == cap_bs - 1
                                and w in (1, 16)
                                and "isolate" not in subset
                            ):
                                continue
                        if "matched" in subset and budget < pool * 0.76 and b != cap:
                            continue
                        if (
                            b < cap
                            and b not in (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192)
                            and "focus" not in subset
                            and not stairs
                            and budget < pool * 0.70
                            and b < cap * 0.75
                        ):
                            continue
                    elif sum(map(len, prompts_b)) + b * (160 + 2 * w) > pool * 0.95:
                        continue
                reps = 2 if b < 4 and not ds.isdigit() else 1
                if "matched" in subset and b > 1:
                    reps = (len(ids[ds]) + b - 1) // b
                if (
                    stairs
                    and (b == cap_bs or (swe and w > 1))
                    and w > 1
                    and not ({"isolate", "onlyd"} & set(subset))
                ):
                    reps = (len(ids[ds]) + b - 1) // b
                if quality:
                    reps = 2 if "check" in subset else len(ids[ds])
                outputs = []
                for rep in range(reps):
                    chosen = [ids[ds][(j + rep * b) % len(ids[ds])] for j in range(b)]
                    result = e.generate(
                        input_ids=chosen,
                        rid=[f"nt-{ds}-{b}-{rep}-{j}" for j in range(b)],
                        sampling_params={
                            "temperature": 0,
                            "max_new_tokens": meta["generated"],
                            "ignore_eos": True,
                        },
                    )
                    assert len(result) == b
                    if "_drop" in tag or quality:
                        outputs.extend([list(x["output_ids"]) for x in result])
                warm()
                assert tmp.exists() and tmp.stat().st_size
                doc = {
                    "dataset": ds,
                    "bs": b,
                    "reps": reps,
                    "offsets": [(rep * b) % len(ids[ds]) for rep in range(reps)],
                    "lengths": list(map(len, prompts_b)),
                    "memory": read(L / (tag + ".mem.json")),
                    "pid": os.getpid(),
                    "rows_sha": sha(tmp),
                }
                if outputs and quality:
                    doc.update(greedy_outputs=outputs)
                elif outputs:
                    doc.update(
                        greedy_outputs=outputs,
                        miss_rate=int(tag.split("_drop")[-1]) / 100,
                    )
                write(folder / c.with_suffix(".json").name, doc)
                tmp.replace(c)
                plan.append([ds, b])
                print("complete", tag, ds, b, doc["memory"]["pool"], flush=True)
    finally:
        e.shutdown()
    write(L / (tag + ".done.json"), {**meta, "completed_now": plan})


def execute(tag):
    model, w, *_ = spec(tag)
    plug = R / "plugin/ntnight-1.dist-info"
    plug.mkdir(exist_ok=True, parents=True)
    (plug / "METADATA").write_text("Metadata-Version: 2.1\nName: ntnight\nVersion: 1\n")
    (plug / "entry_points.txt").write_text(
        "[sglang.srt.plugins]\nntnight = nt_night:install\n"
    )
    with guard.singleton(tag):
        if not (L / (tag + ".done.json")).exists():
            guard.run(
                tag,
                ["nt_night.py", "worker", tag],
                extra={
                    "NT_TAG": tag,
                    "NT_WIDTH": str(w),
                    "NT_MODEL": model,
                    "SGLANG_PLUGINS": "ntnight",
                    "PYTHONPATH": os.pathsep.join(
                        [str(plug.parent), str(root / "scripts/experiments")]
                    ),
                },
            )


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        work(sys.argv[2])
    elif sys.argv[1] == "make":
        make()
    elif sys.argv[1] == "validate":
        for m in sys.argv[2:]:
            print(
                m,
                {
                    k: (len(v), min(map(len, v)), max(map(len, v)))
                    for k, v in prompts(m).items()
                },
            )
    else:
        for tag in sys.argv[1:]:
            try:
                execute(tag)
            except RuntimeError as ex:
                print(tag, ex, flush=True)
