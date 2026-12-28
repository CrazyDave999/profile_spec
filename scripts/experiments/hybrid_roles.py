"""Offline SGLang single-role boot. Capture normal SGLang graphs with independent pools."""

import gc
import itertools
import os
import statistics

from hybrid_refresh import L, guard, read, sha, upstream, write


def work(meta):
    from sglang.kernels.jit.utils import deps

    original = deps._find_package_root
    deps._find_package_root = lambda name: (
        upstream / "fi/flashinfer" if name == "flashinfer" else original(name)
    )
    import sglang.srt.entrypoints.engine as eng
    import sglang.srt.managers.scheduler as sc
    import sglang.srt.mem_cache.kv_cache_configurator as kvc
    import sglang.srt.mem_cache.kv_pool_setup as pools
    import sglang.srt.model_executor.pool_configurator as pc
    import torch
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

    if meta["model"] in ("a3b", "q38"):
        import nt_moe_cache

        nt_moe_cache.install()
    tag = meta["tag"]
    role = meta["mode"]
    cfg = meta["args"]
    meta["warm_replays"] = 5
    meta["measure_replays"] = 16
    meta.update(
        code_sha=sha(__file__),
        snapshots={},
        rows=[],
        shapes=[],
        explicit_D_tokens=meta.get("explicit_D_tokens", 196608),
    )

    def save():
        write(L / (tag + ".partial.json"), meta)

    def snap(name):
        gc.collect()
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        meta["snapshots"][name] = {
            "free": free,
            "total": total,
            "allocated": torch.cuda.memory_allocated(),
            "reserved": torch.cuda.memory_reserved(),
            "peak": torch.cuda.max_memory_allocated(),
        }
        print("snapshot", name, meta["snapshots"][name], flush=True)
        save()

    class Finished(Exception):
        pass

    capture = DecodeCudaGraphRunner.capture_prepare
    fbs = {}

    def record(self, *a, **kw):
        fb, attn, pp = capture(self, *a, **kw)
        fbs[fb.batch_size] = (self, fb, attn)
        return fb, attn, pp

    DecodeCudaGraphRunner.capture_prepare = record

    @torch.no_grad()
    def init(s):
        snap("bootstrap")
        s.init_tp_model_worker()
        if sc.get_model().is_startup_weight_load_overlap:
            s.tp_worker.start_startup_weight_load()
        target = s.tp_worker.model_runner
        snap("target_loaded")
        if role == "T":
            s.draft_worker = None
            # Remove both per-token and fixed ring charges for the absent draft.
            pc._charges_dflash_draft_kv_per_token = lambda *a, **kw: False
            kvc.KVCacheConfigurator._dflash_draft_kv_ring_bytes = lambda *a, **kw: 0
            runner = target
            s.init_memory_pools(sc.KVCacheBuilder(tp_worker=s.tp_worker))
            meta["target_only_sizing"] = True
            cache = runner.req_to_token_pool.mamba_pool.mamba_cache
            meta["state"] = {
                k: {"shape": list(v.shape), "storage": v.untyped_storage().nbytes()}
                for k, v in vars(cache).items()
                if torch.is_tensor(v)
            }
            assert (
                "intermediate_ssm_u" in meta["state"]
                and "intermediate_ssm" not in meta["state"]
            )
            snap("cache")
            s.tp_worker.init_attention_backends()
            unit = s.tp_worker
        else:
            # Retain the original target embedding and head, discard all decoder layers.
            model = target.model
            emb = model.get_input_embeddings()
            head = getattr(model, "lm_head", None)
            unique = {
                p.untyped_storage().data_ptr(): p.untyped_storage().nbytes()
                for m in (emb, head)
                if m is not None
                for p in m.parameters()
                if p.is_cuda
            }
            meta["io_bytes"] = sum(unique.values())
            for name, module in list(model.named_modules()):
                if isinstance(module, torch.nn.ModuleList) and len(module) > 1:
                    print("release", name, len(module))
                    del module[:]
            del module
            gc.collect()
            torch.cuda.empty_cache()
            snap("io")
            s.maybe_init_draft_worker()
            unit = s.draft_worker
            runner = unit.draft_model_runner
            snap("draft_loaded")
            c = read(
                __import__("pathlib").Path(cfg["speculative_draft_model_path"])
                / "config.json"
            )
            cell = c["num_hidden_layers"] * c["num_key_value_heads"] * c["head_dim"] * 4
            free, total = torch.cuda.mem_get_info()
            meta["draft_cell"] = cell
            # This worker owns a static pool. There is no target allocator
            # whose post-capture sizing policy can be inherited.
            pools.is_post_capture_kv_active = lambda **kwargs: False
            meta["explicit_D_tokens"] = (
                int((free - total * (1 - cfg["mem_fraction_static"])) // cell)
                // 256
                * 256
            )
            if sc.get_spec().speculative_dflash_draft_kv_ring:
                from sglang.srt.speculative.dflash_draft_ring import (
                    draft_kv_ring_pool_rows_from_config,
                )

                meta["explicit_D_tokens"] = draft_kv_ring_pool_rows_from_config(
                    runner.model_config.hf_config,
                    req_to_token_rows=cfg["max_running_requests"] + 1,
                    page_size=1,
                )
                setup = unit._init_draft_kv_ring

                def bind():
                    target.req_to_token_pool = runner.req_to_token_pool
                    setup()

                unit._init_draft_kv_ring = bind
            unit.alloc_memory_pool(
                memory_pool_config=MemoryPoolConfig(
                    max_total_num_tokens=meta["explicit_D_tokens"],
                    max_running_requests=cfg["max_running_requests"],
                )
            )
            snap("cache")
            target.attn_backend = None
            # The native append graph derives its capture buckets from the
            # colocated target. Supply the same grid on the standalone worker.
            target.decode_cuda_graph_capture_bs = cfg["cuda_graph_bs_decode"]
            target.max_running_requests = cfg["max_running_requests"]
            unit.init_attention_backends()
        ring = getattr(unit, "draft_kv_ring", None)
        meta["ring"] = ring.rows_per_req if ring else None
        meta["pool"] = runner.token_to_kv_pool.size
        meta["backend"] = str(type(runner.attn_backend))
        snap("attention")
        unit.init_cuda_graphs()
        snap("graphs")
        meta["shapes"] = sorted(fbs)
        assert fbs
        if role == "D":
            meta["sampler"] = str(type(unit._draft_sampler))
        save()
        # Isolate the full captured graph. Synthetic KV maps are disjoint across rows.
        table = runner.req_to_token_pool.req_to_token
        state = getattr(
            runner.req_to_token_pool, "req_index_to_mamba_index_mapping", None
        )
        meta.update(disjoint_state=state is not None, table=list(table.shape))
        if role == "T":
            assert state is not None
        torch.manual_seed(42)
        w = meta["width"]
        for b, (cg, fb, attn) in sorted(fbs.items()):
            if guard.foreign(os.getsid(0), guard.pids(meta["uuid"])):
                raise RuntimeError("foreign GPU process")
            keys = [k for k in cg.backend._graphs if k.size == b]
            if len(keys) != 1:
                raise ValueError(str(keys))
            key = keys[0]
            assert fb.positions.numel() == w * b
            for length in meta.get("contexts", [128, 1024, 4096, 8192, 16384]):
                stride = length + w
                if (not ring and stride * b + 64 > meta["pool"]) or b > table.size(0):
                    continue
                slots = (
                    torch.arange(b * stride, device="cuda", dtype=table.dtype).reshape(
                        b, stride
                    )
                    + 1
                )
                if ring:
                    slots = (
                        (slots - 1) % stride % ring.rows_per_req
                        + 1
                        + torch.arange(b, device="cuda")[:, None] * ring.rows_per_req
                    )
                    assert int(slots.max()) <= meta["pool"]
                table[:b, :stride].copy_(slots)
                if state is not None:
                    state[:b].copy_(torch.arange(1, b + 1, device="cuda"))
                fb.input_ids.random_(100, 5000)
                fb.positions.copy_(
                    torch.arange(length, stride, device="cuda").repeat(b)
                )
                if fb.mrope_positions is not None:
                    fb.mrope_positions.copy_(fb.positions.expand_as(fb.mrope_positions))
                if fb.input_embeds is not None:
                    fb.input_embeds.normal_(std=0.02)
                fb.req_pool_indices.copy_(torch.arange(b, device="cuda"))
                fb.seq_lens.fill_(length)
                if fb.seq_lens_cpu is not None:
                    fb.seq_lens_cpu.fill_(stride)
                fb.seq_lens_sum = b * stride
                fb.out_cache_loc.copy_(slots[:, -w:].reshape(-1))
                if ring:
                    loc = ring.block_locs(fb.req_pool_indices, fb.positions, w)
                    fb.out_cache_loc.copy_(loc.reshape(-1))
                with sc_forward(attn, fb):
                    attn.init_forward_metadata_out_graph(fb, in_capture=False)
                    warm = meta.get("warm_replays", 4)
                    measurements = meta.get("measure_replays", 12)
                    for _ in range(warm):
                        cg.backend.replay(key, fb)
                    events = [
                        torch.cuda.Event(enable_timing=True)
                        for _ in range(measurements + 1)
                    ]
                    events[0].record()
                    for ev in events[1:]:
                        cg.backend.replay(key, fb)
                        ev.record()
                    events[-1].synchronize()
                times = [a.elapsed_time(z) for a, z in itertools.pairwise(events)]
                row = {
                    "B": b,
                    "L": length,
                    "key": str(key),
                    "ms": statistics.median(times),
                    "samples": times,
                    "replays": warm + measurements,
                }
                meta["rows"].append(row)
                print("replayed", b, length, row["ms"], flush=True)
                save()
        snap("replayed")
        write(L / (tag + ".done.json"), meta)
        raise Finished()

    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        ForwardContext,
        forward_context,
    )

    def sc_forward(a, fb):
        return forward_context(ForwardContext(attn_backend=a), forward_batch=fb)

    sc.Scheduler.init_model_worker = init
    args = eng.ServerArgs(**cfg)
    eng.configure_logger(args)
    args.resolve_once()
    eng._set_envs_and_config(args)
    args.check_server_args()
    eng.resolve_auto_parsers(args)
    sc.publish(args, role="tokenizer")
    ports = eng.PortArgs.init_new(args)
    sc.publish(
        args,
        role="scheduler",
        ranks=sc.SpawnRanks(world_rank=0, dp_rank=None, gpu_id=0),
    )
    sc.configure_scheduler_process(args, 0)
    try:
        sc.Scheduler(args, ports)
    except Finished:
        pass
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
