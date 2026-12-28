"""Guarded long-context nTmD study. Run queue in a detached server session."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import nt_matrix as matrix
from nt_matrix import base, night, guard, root, sha, write, read

NAME = "nt_context_20261225"
L, R = root/"logs"/NAME, root/"profiles"/NAME
for p in L,R:
    p.mkdir(parents=True, exist_ok=True)
base.L = guard.L = night.L = matrix.L = L
# Prioritize points on both sides of batch capacity boundaries.
KLIST = [26, 20, 16, 24, 8, 12, 28, 18, 22, 30, 10, 14, 6, 4, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
END = 1798167300  # UTC 2026-12-25 02:55
HOST = os.uname().nodename.split(".")[0]


def install():
    matrix.install()


def params(tag):
    model, role, width, _, args = matrix.cfg_for(tag)
    cap = args["max_running_requests"]
    grid = list(range(1, min(cap,24)+1)) + [b for b in (25,26,27,28,30,32,36,40,44,48,56,64) if b<=cap]
    assert max(grid)==cap
    args.update(cuda_graph_bs_decode=grid,context_length=32512,
                chunked_prefill_size=256 if "super" in tag else 512)
    if model in ("q35","q38"):
        args.update(context_length=17024)
    if "compact" in tag:
        args.update(speculative_draft_window_size=2048)
    return model,role,width,grid,args


def prompts(klist,model="q3"):
    from tokenizers import Tokenizer
    source = read(night.R/"corpus.json")
    tok = Tokenizer.from_file(str(Path.home()/"models"/night.SPECS[model][0]/"tokenizer.json"))
    def enc(s):
        return tok.encode(s,add_special_tokens=False).ids
    demo = [enc(x) for x in source["demo"]]
    prefix = enc("<|im_start|>user\nHere are worked examples. Solve the final problem.\n\n")
    result = {k:[] for k in klist}
    for i,q in enumerate(source["questions"]["gsm8k"]):
        last = enc(q+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        examples = []
        for j in range(len(demo)):
            examples.extend(demo[(i*23+j)%len(demo)])
            if len(examples)>=max(klist)*1024:
                break
        for k in klist:
            # Only the oldest example can be truncated. All prompts have the same length.
            n = k*1024-len(prefix)-len(last)
            ids = prefix+examples[-n:]+last
            assert len(ids)==k*1024
            result[k].append(ids)
    return result


def work(tag):
    model,role,w,grid,args = params(tag)
    meta = base.manifest()
    import sglang
    meta.update(tag=tag,model=model,mode=role,width=w,args=args,runner_sha=sha(__file__),
                sglang=sglang.__version__,corpus=sha(night.R/"corpus.json"),
                clock_utc=time.time(), runner_pid=os.getpid())
    if role in ("T","D"):
        if HOST=="x6":
            import nt_context_boot as boot
        else:
            import nt_detached as boot
        boot.L=L
        meta.update(contexts=[k*1024 for k in KLIST if k*1024 < args["context_length"]],warm_replays=6,measure_replays=24,
                    explicit_D_tokens=1179648 if "large" in tag else 524288 if "lite" in tag else 786432)
        boot.work(meta)
        return
    folder = L/tag
    folder.mkdir(exist_ok=True)
    tmp=L/(tag+".jsonl")
    if tmp.exists():
        tmp.replace(R/(tag+str(time.time_ns())+".partial"))
    keys=KLIST[:14] if "pilot" in tag else KLIST
    if "deep" in tag:
        keys=[k for k in KLIST if k>=10]
    if "short" in tag:
        keys=[k for k in KLIST if k<=12]
    if "focus" in tag:
        keys=[26,20,16,24,8,12,28,18,22,30]
    keys=[k for k in keys if k*1024<args["context_length"]]
    reps=32 if "full" in tag else 8 if "pilot" in tag else 16
    meta.update(input_cohort=reps,contexts=[k*1024 for k in keys],generated=128,warm=2,
                greedy=True,ignore_eos=True,radix=False)
    if "swe" in tag and "sweep" not in tag:
        import gzip
        keys=[31,24,16]
        inputs={int(k):v for k,v in json.loads(gzip.decompress((R/"swe.json.gz").read_bytes())).items()}
        assert sha(R/"swe.json.gz")==read(L/"swe.json")["tokens"]
        meta.update(workload="SWE-bench Verified",swe=read(L/"swe.json"))
    else:
        inputs=prompts(keys,model)
    write(folder/f"config-{os.getpid()}.json",meta)
    e=sglang.Engine(**args)
    def invoke(batch,name=None,n=32):
        return e.generate(input_ids=batch,
            rid=[f"nt-{name}-{i}" for i in range(len(batch))] if name else None,
            sampling_params=dict(temperature=0,max_new_tokens=n,ignore_eos=True))
    def warm(label=None):
        invoke([inputs[keys[0]][0][-128:]],label)
    try:
        warm()
        warm()
        warm("admit")
        warm()
        tmp.replace(R/(tag+"-admission.jsonl"))
        mem=L/(tag+".mem.json")
        pool=read(mem)["pool"]
        meta["pool"]=pool
        print("Admitted pool",pool,flush=True)
        cells=[]
        for k in keys:
            if "swe" in tag and "sweep" not in tag:
                reps=len(inputs[k])
            top=min(max(grid)-int("headroom" in tag),(pool-64)//(k*1024+128+2*w))
            if top<1:
                continue
            candidates=[top]
            if "pilot" in tag or "sweep" in tag:
                candidates+=sorted({b for b in grid if 0<b<top and (b==top-1 or b%4==0 or b*2==top)},reverse=True)
            for b in candidates:
                if b not in grid:
                    continue
                for rep in range((reps+b-1)//b):
                    cells.append((k,b,rep,b==top))
        # Cover the frontier before filling in smaller batches.
        cells.sort(key=lambda c:(not c[3],c[2]))
        for k,b,rep,edge in cells:
            key=f"{k*1024}-{b}-{rep}"
            path=folder/(key+".jsonl")
            if path.exists():
                continue
            if guard.foreign(os.getsid(0),guard.pids(meta["uuid"])):
                raise RuntimeError("foreign compute")
            idx=[(rep*b+i)%len(inputs[k]) for i in range(b)]
            batch=[inputs[k][i] for i in idx]
            t=time.monotonic()
            out=invoke(batch,key,128)
            elapsed=time.monotonic()-t
            warm()
            assert len(out)==b and all(len(r["output_ids"])==128 for r in out)
            assert tmp.stat().st_size>0
            def digest(x):
                return hashlib.sha256(json.dumps(x).encode()).hexdigest()
            write(path.with_suffix(".json"),dict(length=k*1024,bs=b,rep=rep,indices=idx,lengths=list(map(len,batch)),
                edge=edge,pid=os.getpid(),memory=read(mem),rows_sha=sha(tmp),
                inputs=[digest(v) for v in batch],outputs=[digest(r["output_ids"]) for r in out],
                generate_wall_s=elapsed))
            tmp.replace(path)
            print("finished",key,round(elapsed,2),flush=True)
    finally:
        e.shutdown()
    write(L/(tag+".done.json"),meta)


def launch(tag):
    if tag.startswith("ink"):
        return guard.run(tag,["nt_context_ink.py",tag],wait_for=finished)
    model,role,width,_,_=params(tag)
    plugin=R/("plug"+str(os.getpid()))/"ntcontext-1.dist-info"
    plugin.mkdir(parents=True,exist_ok=True)
    (plugin/"METADATA").write_text("Metadata-Version: 2.1\nName: ntcontext\nVersion: 1\n")
    (plugin/"entry_points.txt").write_text("[sglang.srt.plugins]\nntcontext = nt_context:install\n")
    return guard.run(tag,["nt_context.py","worker",tag],extra=dict(
        NT_TAG=tag,NT_WIDTH=str(width),NT_MODEL=model,
        SGLANG_PLUGINS="" if role in ("T","D") else "ntcontext",
        PYTHONPATH=os.pathsep.join([str(plugin.parent),str(root/"scripts/experiments")])),
        wait_for=finished)


def finished():
    return time.time()>=END or (L/"stop").exists()


def queue(lane):
    with guard.singleton("lane"+lane):
        while not finished():
            try:
                if shutil.disk_usage(L).free<1.5*2**30:
                    print("disk reserve",flush=True)
                    time.sleep(60)
                    continue
                plan=(L/"plan.txt").read_text().split()
                for tag in plan:
                    if any((L/(tag+suffix)).exists() for suffix in (".done.json",".failed")):
                        continue
                    with (L/(tag+".claim")).open("a") as claim:
                        try:
                            fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        if (L/(tag+".done.json")).exists():
                            continue
                        try:
                            print(time.ctime(),"lane",lane,"admitting",tag,flush=True)
                            if launch(tag) and not (L/(tag+".done.json")).exists():
                                raise RuntimeError("worker missing output")
                        except RuntimeError as exc:
                            write(L/(tag+".failed"),dict(error=str(exc),time=time.time()))
                            traceback.print_exc()
                        break
                else:
                    time.sleep(20)
            except Exception:
                traceback.print_exc()
                time.sleep(20)


if __name__=="__main__":
    if sys.argv[1]=="worker":
        work(sys.argv[2])
    elif sys.argv[1]=="queue":
        queue(sys.argv[2])
    else:
        for item in (L/"plan.txt").read_text().split():
            if not item.startswith("ink"):
                *_,cfg=params(item)
                for key in ("model_path","speculative_draft_model_path"):
                    if key in cfg:
                        assert Path(cfg[key]).exists(),cfg[key]
        print(time.ctime(END),guard.devices())
