"""Warmed single-5090 decode-only reference curves and per-request commit sequences."""
import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import nt_context as ctx
from nt_context import matrix, night, base, guard, root, sha, write, read

NAME = 'nt_sync_pool_20261227'
L, P = root/'logs'/NAME, root/'profiles'/NAME
for path in (L,P):
    path.mkdir(exist_ok=True)
ctx.L = matrix.L = night.L = base.L = guard.L = L
LENGTHS = [16384,8192,4096]


def install():
    matrix.install()
    if os.environ['NT_WIDTH'] == '1':
        from sglang.srt.managers.tp_worker import TpModelWorker as W
    else:
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2 as W
    if getattr(W, '_pool_tap', False):
        return
    W._pool_tap = True
    orig = W.forward_batch_generation
    pending = []
    @functools.wraps(orig)
    def capture(self, batch, *a, **kw):
        ar = os.environ['NT_WIDTH'] == '1'
        decode = batch is not None and (batch.forward_mode.is_decode() if ar else not (
            batch.forward_mode.is_extend() or batch.is_extend_in_batch or batch.forward_mode.is_idle()))
        if not decode and pending:
            with (L/(os.environ['NT_TAG']+'.rids')).open('a') as f:
                f.writelines(json.dumps(r)+'\n' for r in pending)
            pending.clear()
        if decode and batch.reqs and batch.reqs[0].rid.startswith('nt-'):
            pending.append([r.rid for r in batch.reqs])
        return orig(self, batch, *a, **kw)
    W.forward_batch_generation = capture


def prompts(model):
    if model=='q3v2':
        return {k*1024:v[:32] for k,v in ctx.prompts([4,8,16],model).items()}
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path.home()/'models/gpt-oss-20b/tokenizer.json'))
    ids = matrix.corpus('oss')['gsm8k']
    def enc(text):
        return tok.encode(text,add_special_tokens=False).ids
    demo = [enc(s) for s in read(night.R/'corpus.json')['demo']]
    out = {k:[] for k in LENGTHS}
    for i, seq in enumerate(ids):
        k = seq.index(200008,seq.index(200006,1))+1
        prefix = seq[:k]+enc('Here are worked examples. Solve the final problem.\n\n')
        suffix = seq[k:]
        examples = []
        for j in range(len(demo)):
            examples.extend(demo[(i*23+j)%len(demo)])
            if len(examples)>=max(LENGTHS):
                break
        for n in out:
            out[n].append(prefix + examples[-(n-len(prefix)-len(suffix)):] + suffix)
    return out


def native(tag):
    import sglang
    model,role,w,_,args=matrix.cfg_for(tag)
    n=args['max_running_requests']
    grid=sorted(set(range(1,min(n,32)+1)) | set(range(36,n+1,4)) | {n})
    args.update(cuda_graph_bs_decode=grid,chunked_prefill_size=512,log_level='warning')
    meta=dict(**base.manifest(),tag=tag,model=model,mode=role,width=w,args=args,
              runner=sha(__file__),sglang=sglang.__version__,warm=2,generated=128,
              greedy=True,ignore_eos=True,corpus=sha(night.R/'corpus.json'),
              deps={f.__name__:sha(f.__file__) for f in [matrix,night,base,ctx]})
    ids=prompts(model)
    assert all(len(rows)==32 and all(len(x)==l for x in rows) for l,rows in ids.items())
    meta['inputs_sha']=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    folder=L/tag
    folder.mkdir(exist_ok=True)
    write(folder/f'config-{os.getpid()}.json',meta)
    tmp=L/(tag+'.jsonl')
    rids=L/(tag+'.rids')
    for f in [tmp,rids]:
        if f.exists(): f.replace(P/(f.name+str(time.time_ns())))
    engine=sglang.Engine(**args)
    def call(batch,name=None,num=32):
        return engine.generate(input_ids=batch,rid=([f'nt-{name}-{i}' for i in range(len(batch))] if name else None),
               sampling_params=dict(temperature=0,ignore_eos=True,max_new_tokens=num))
    try:
        small=[ids[4096][0][-192:]]
        for key in (None,None,'warm',None):call(small,key)
        tmp.replace(P/(tag+'.warm.jsonl'))
        rids.replace(P/(tag+'.warm.rids'))
        mem=read(L/(tag+'.mem.json'))
        meta['memory']=mem
        print('Admitted',tag,mem,flush=True)
        cells=[]
        for l in LENGTHS:
            cap=max(b for b in grid if b*(l+128+2*w+16)+64 < mem['pool']*.996)
            # The first complete cohorts cover every trajectory, including the drain.
            print('Grid cap',l,cap,flush=True)
            for r in range((32+cap-1)//cap):
                cells.append((l,cap,r))
            if 'extra' not in tag:
                for b in sorted({1,2,4,8,12,16,24,32,48,64,96,cap//2,cap-1}):
                    if b in grid and b<cap:cells.append((l,b,0))
        cells_copy=cells.copy()
        cells.sort(key=lambda row: -row[1]*(row[0]+128) if row[2] or row[1]==max(x[1] for x in cells_copy if x[0]==row[0]) else 0)
        meta['cells']=cells
        for l,b,rep in cells:
            name=f'{l}-{b}-{rep}'
            path=folder/(name+'.json')
            if path.exists() and path.with_suffix('.jsonl').exists() and path.with_suffix('.rids').exists():continue
            if guard.foreign(os.getsid(0),guard.pids(meta['uuid'])):raise RuntimeError('foreign')
            idx=[(rep*b+i)%32 for i in range(b)]
            batch=[ids[l][i] for i in idx]
            outputs=call(batch,name,128)
            call(small)
            tokens=[x['output_ids'] for x in outputs]
            assert len(tokens)==b and all(len(y)==128 for y in tokens)
            assert len(tmp.read_text().splitlines())==len(rids.read_text().splitlines())>0
            tmp.replace(path.with_suffix('.jsonl'))
            rids.replace(path.with_suffix('.rids'))
            write(path,dict(pid=os.getpid(),length=l,bs=b,rep=rep,indices=idx,
                 tokens=tokens,rows_sha=sha(path.with_suffix('.jsonl')),rids_sha=sha(path.with_suffix('.rids'))))
            print('complete',name,flush=True)
    finally:
        engine.shutdown()
    write(L/(tag+'.done.json'),meta)


def launch(tags):
    plugin=P/'plugin/syncpool-1.dist-info'
    plugin.mkdir(exist_ok=True,parents=True)
    (plugin/'METADATA').write_text('Metadata-Version: 2.1\nName: syncpool\nVersion: 1\n')
    (plugin/'entry_points.txt').write_text('[sglang.srt.plugins]\nsyncpool = sync_pool_native:install\n')
    for tag in tags:
        if (L/(tag+'.done.json')).exists():continue
        m,role,w,_,_=matrix.cfg_for(tag)
        standalone=role in ('T','D')
        deadline=time.time()+7200
        try:
            ok=guard.run(tag,['sync_pool_native.py','worker',tag],extra=dict(
                    NT_MODEL=m,NT_WIDTH=str(w),NT_TAG=tag,SGLANG_PLUGINS='' if standalone else 'syncpool',
                    PYTHONPATH=os.pathsep.join([str(plugin.parent),str(root/'scripts/experiments')])),
                    wait_for=lambda:time.time()>deadline)
            if not ok:break
        except RuntimeError as exc:
            print(exc,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='worker':
        tag=sys.argv[2]
        if tag.split('_')[1] in ('D','T'):
            import sync_pool_detached
            sync_pool_detached.work(tag)
        else:
            native(tag)
    else:
        with guard.singleton('syncpool'):
            launch(sys.argv[1:])
