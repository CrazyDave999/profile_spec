"""Admit an exclusive 5090 on x5 or the specified 5090 on x6."""

import json, os, time, subprocess, signal, fcntl, contextlib, shlex
from bridge_watch import query, root

NAME = "bridge_scale_20261221"
R = root / "profiles" / NAME
L = root / "logs" / NAME


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def note(message):
    print(time.ctime(), message, flush=True)


def env_for(uuid):
    # Construct a small explicit environment. The workers have only local model access.
    env = {
        k: os.environ[k]
        for k in ("PATH", "HOME", "USER", "LANG", "HF_HOME", "LOGNAME", "TERM", "SHELL")
        if k in os.environ
    }
    env.update(
        PROFILE_SPEC_GPU_UUID=uuid,
        CUDA_VISIBLE_DEVICES=uuid,
        PYTHONPATH=str(root / "scripts/experiments"),
        HYBRID_TARGET="q38",
        PROFILE_SHARED_EXIT="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        MAX_JOBS="2",
        FLASHINFER_NVCC_THREADS="1",
    )
    return env


def devices():
    host = os.uname().nodename.split(".")[0]
    assert host in ("x5", "x6")
    cards = [u for i, u, name in query("gpu=index,uuid,name") if "RTX 5090" in name]
    if host == "x6":
        cards = [u for u in cards if u == "GPU-eed4707e-7a00-58e0-4123-1ccbe4326b7a"]
    return cards


def admission():
    u = os.environ["CUDA_VISIBLE_DEVICES"]
    assert os.environ["HYBRID_TARGET"] == "q38" and u in devices()
    assert not pids(u) - {os.getpid()}
    return u


def pids(uuid):
    return {int(pid) for pid, dev in query("compute-apps=pid,gpu_uuid") if dev == uuid}


def foreign(sid, procs):
    for pid in procs:
        try:
            if os.getsid(pid) != sid:
                return True
        except ProcessLookupError:
            pass
    return False


def stop(child):
    if child.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def run(tag, args, extra=None, wait_for=None):
    uuids = devices()
    assert uuids
    steady = dict.fromkeys(uuids, 0)
    status = L / (tag + ".status.json")
    prev = None
    while True:
        if (L / "stop").exists():
            raise SystemExit("stop requested")
        if wait_for and wait_for():
            return None
        busy = {dev for pid, dev in query("compute-apps=pid,gpu_uuid")}
        if (
            prev != busy
            or not status.exists()
            or time.time() - status.stat().st_mtime > 45
        ):
            write(
                status,
                dict(
                    state="waiting",
                    time=time.time(),
                    busy=sorted(busy),
                    job=args,
                    watcher=os.getpid(),
                ),
            )
            prev = busy
        for u in uuids:
            steady[u] = 0 if u in busy else steady[u] + 1
            if steady[u] < 5:
                continue
            with (L / (u + ".lock")).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if pids(u):
                    continue
                if wait_for and wait_for():
                    return None
                env = env_for(u)
                env.update(extra or {})
                cmd = (
                    'set -e; source env.sh;source env_sglang.sh; export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 LIBRARY_PATH="$SGLANG_CACHE_DIR/cuda-link" FLASHINFER_WORKSPACE_BASE="$SGLANG_CACHE_DIR"; exec python -u scripts/experiments/'
                    + shlex.join(args)
                )
                with (L / (tag + ".log")).open("a") as w:
                    print(time.ctime(), u, args, file=w, flush=True)
                    child = subprocess.Popen(
                        ["bash", "-c", cmd],
                        cwd=root,
                        env=env,
                        stdout=w,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                state = dict(
                    state="running",
                    time=time.time(),
                    uuid=u,
                    pid=child.pid,
                    watcher=os.getpid(),
                    job=args,
                    prior_empty_checks=6,
                )
                note(state)
                write(status, state)
                yielded = False
                try:
                    while child.poll() is None:
                        if foreign(child.pid, pids(u)) or (L / "stop").exists():
                            yielded = True
                            note(("yield", child.pid, u))
                            stop(child)
                            break
                        time.sleep(1.5)
                finally:
                    stop(child)
                state.update(
                    ended=time.time(),
                    code=child.returncode,
                    state="yielded"
                    if yielded
                    else "done"
                    if child.returncode == 0
                    else "error",
                )
                write(status, state)
                with (L / (tag + ".jobs.jsonl")).open("a") as f:
                    f.write(json.dumps(state) + "\n")
                if not yielded and child.returncode == 0:
                    return True
                if yielded or pids(u):
                    steady = dict.fromkeys(uuids, 0)
                    prev = None
                    break
                raise RuntimeError("Inspect " + tag + ".log")
        # Retain five consecutive empty polls, a lock and the final PID check.
        # Long polls are useful only while all eligible GPUs remain occupied.
        time.sleep(0.3 if any(steady.values()) else 3)


@contextlib.contextmanager
def singleton(name):
    with (L / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


if __name__ == "__main__":
    with singleton("control"):
        if not (L / "control.done.json").exists():
            run(
                "control",
                ["bscale_train.py", "control"],
                wait_for=lambda: (L / "control.done.json").exists(),
            )
