"""One supervisor per x5. Poll both cards for admission. Each worker owns one chunk at a time."""

import os, signal, subprocess, time, json, fcntl
from pathlib import Path

root = Path(__file__).resolve().parents[2]
log = root / "logs/bridge_20261221"
raw = root / "profiles/bridge_20261221"


def query(kind):
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-" + kind, "--format=csv,noheader,nounits"], text=True
    )
    return [line.split(", ") for line in rows.splitlines() if line.strip()]


def start():
    assert os.uname().nodename.split(".")[0] == "x5"
    gpus = {
        int(i): uuid
        for i, uuid, name in query("gpu=index,uuid,name")
        if "RTX 5090" in name
    }
    assert len(gpus) == 2
    print(os.getpid(), gpus, flush=True)
    n = len(json.loads((raw / "requests.json").read_text())) // 16
    jobs = {}
    failed = set()
    prev = None
    consecutive = {i: 0 for i in gpus}
    interrupted = set()
    while True:
        count = len(list((log / "parts").glob("*.json")))
        processes = query("compute-apps=pid,gpu_uuid")
        busy = {r[1] for r in processes}
        for i, uuid in gpus.items():
            consecutive[i] = 0 if uuid in busy or i in jobs else consecutive[i] + 1
            if i in jobs and jobs[i].poll() is None:
                for pid, dev in processes:
                    if dev != uuid:
                        continue
                    try:
                        if os.getsid(int(pid)) != jobs[i].pid:
                            print(
                                "yield to foreign PID", i, pid, time.ctime(), flush=True
                            )
                            interrupted.add(i)
                            os.killpg(jobs[i].pid, signal.SIGTERM)
                            break
                    except ProcessLookupError:
                        pass
        ready = all(
            (Path.home() / "models" / m / "config.json").is_file()
            for m in ("q38-nvfp4", "dflash2-q38")
        )
        state = (sorted(busy), ready, count)
        if state != prev:
            print(time.ctime(), state, flush=True)
            prev = state
        for i, job in list(jobs.items()):
            code = job.poll()
            if code is not None:
                print("terminal", i, code, flush=True)
                del jobs[i]
                if i in interrupted or gpus[i] in busy:
                    interrupted.discard(i)
                elif code:
                    failed.add(i)
        if count == n and not jobs:
            return
        if failed and not jobs:
            raise RuntimeError("Inspect failed capture")
        for i, uuid in gpus.items():
            if (
                consecutive[i] < 4
                or not ready
                or (n - count) <= len(jobs)
                or uuid in busy
                or i in jobs
                or i in failed
            ):
                continue
            if (log / f"yield{i}").exists():
                continue
            env = {
                k: v
                for k, v in os.environ.items()
                if not any(
                    t in k.upper()
                    for t in ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "AUTHORIZATION")
                )
            }
            env.update(PROFILE_SPEC_GPU_UUID=uuid, CUDA_VISIBLE_DEVICES=uuid)
            with (log / f"capture{i}.log").open("a") as w:
                jobs[i] = subprocess.Popen(
                    [
                        ".venv/bin/python",
                        "-u",
                        "scripts/experiments/bridge_capture.py",
                        str(i),
                    ],
                    cwd=root,
                    start_new_session=True,
                    stdout=w,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
                print("launched", i, jobs[i].pid, time.ctime(), flush=True)
        time.sleep(4)


if __name__ == "__main__":
    with (log / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start()
