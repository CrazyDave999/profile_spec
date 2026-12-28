"""Closed or Poisson-fed discrete-event simulation. All times in ms, all devices single GPU.
Each slot has a T and D owner with reserved KV. A slot cannot be in two queues at once.
"""

import math
import random
from collections import Counter, deque
from heapq import heappop, heappush

import numpy as np


def upper(v, t, d):
    """Upper bound on steady request-rounds/s, using Little's law + GPU work.
    Nonnegative weights of T work, D work and occupied request time sum to one.
    Any such weighted sum is <= wall time. Minimize each role independently over BS.
    """
    n = min(t * v.get("Tslots", v["Tcap"]), d * v.get("Dslots", v["Dcap"]))
    T = np.asarray(v["T"][1 : min(n, v["Tcap"]) + 1])
    D = np.asarray(v["D"][1 : min(n, v["Dcap"]) + 1])
    tt = T / (t * np.arange(1, len(T) + 1))
    dd = D / (d * np.arange(1, len(D) + 1))
    a, b = np.triu_indices(41)
    x = a[:, None] / 40
    y = (40 - b[:, None]) / 40
    z = (b - a)[:, None] / 40
    bound = ((x * tt + z * T / n).min(1) + (y * dd + z * D / n).min(1)).max()
    return {"upper": 1000 / bound, "t_peak": 1000 / tt.min(), "d_peak": 1000 / dd.min()}


def simulate(
    v,
    t,
    d,
    *,
    seed=1,
    layout="pack",
    wait_t=0.0,
    wait_d=0.0,
    dtcap=0,
    links="stage",
    scale_t=1.0,
    scale_d=1.0,
    raw=False,
    fill=1.0,
    warm=1500.0,
    duration=5000.0,
    rate=0.0,
    noise=True,
    trace=False,
    control_us=20.0,
    limit_t=0,
    limit_d=0,
    active_gate=False,
    refill_with_reply=False,
    start_cohorts=False,
):
    """A saturated source replaces a completed request immediately. rate > 0 means Poisson req/s.
    'pack' fills each D with consecutive T slots, 'stripe' round robins, 'group' fixes D per T.
    Timers run from oldest ready time and are local to each queue.
    """
    assert 0 < fill <= 1 and t > 0 and d > 0
    rng = random.Random(seed)
    incoming = random.Random(seed + 161)
    workload = random.Random(seed + 23)
    tc, dc = v.get("Tslots", v["Tcap"]), v.get("Dslots", v["Dcap"])
    tc = min(tc, limit_t or tc)
    dc = min(dc, limit_d or dc)
    n = max(1, int(fill * min(t * tc, d * dc)))
    if layout == "group":
        # Same number of KV slots per T, fixed T to D assignment.
        c = max(1, int(fill * min(tc, dc // math.ceil(t / d))))
        n = min(n, t * c)
        home = [j // c for j in range(n)]
        peer = [t + i % d for i in home]
    else:
        home = [j * t // n for j in range(n)]
        peer = [t + (j * d // n if layout == "pack" else j % d) for j in range(n)]
    assert max(Counter(home).values()) <= tc and max(Counter(peer).values()) <= dc
    w = t + d
    dest = home, peer
    residents = Counter(home + peer)
    cap = [
        min(residents[i], v["Tcap"] if i < t else min(dtcap or v["Dcap"], v["Dcap"]))
        for i in range(w)
    ]
    idle = [True] * w
    ready = [deque() for _ in range(w)]
    due = [math.inf] * w
    busy = [0.0] * w
    cuda = ["T" if i < t else "D" for i in range(w)]
    service = [
        [
            val * (scale_t if role == "T" else scale_d)
            for val in v[role + ("raw" if raw else "")]
        ]
        for role in "TD"
    ]
    end = warm + duration
    states = [-1] * n
    steps = [0] * n
    outputs = [0] * n
    prompts = [None] * n
    last = [0.0] * n
    birth = [0.0] * n
    src = [0.0] * w
    sink = [0.0] * w
    stats = [Counter(), Counter()]
    waits = [[], []]
    transfers = [[], []]
    rounds = []
    sojourn = []
    timeline = []
    events = []
    stream = []
    free = deque(range(n))
    incoming.shuffle(free)
    pending = deque()
    count = 0
    tokens = blocks = done = arrivals = 0
    launched = retired = issued = total_tokens = 0
    qlens = []

    # 0 finish, 1 ready, 2 external arrival, 3 local queue timer. Resolve equal times together.
    def push(at, kind, i, payload=None):
        nonlocal count
        count += 1
        heappush(events, (at, kind, count, i, payload))

    active = [0] * t

    def admit(j, at, born, enqueue=True):
        nonlocal issued
        assert states[j] == -1
        issued += 1
        if not stream:
            stream.extend(v["seq"])
            workload.shuffle(stream)
        prompts[j] = stream.pop()
        steps[j] = outputs[j] = 0
        last[j] = at
        birth[j] = born
        states[j] = 1
        active[home[j]] += 1
        if enqueue:
            push(at, 1, peer[j], [j])

    def route(i, group, at):
        # Per-batch fanout by KV owner, independent copy engines per endpoint.
        target = i < t
        bundles = {}
        for j in group:
            bundles.setdefault(dest[target][j], []).append(j)
        for k, ids in bundles.items():
            b = len(ids)
            delay = 0.0 if links == "ideal" else control_us / 1000
            arrival = at + delay
            if links == "stage" and target:
                src[i] = max(at, src[i]) + v["d2h"][b]
                push(src[i] + delay, 4, k, (at, ids))
                continue
            if links not in ("ideal", "stage"):
                payload = v["payload"] if target else 64
                # Effective full duplex bandwidth per endpoint, one transfer at a time.
                finish = max(at, src[i], sink[k]) + b * payload / (float(links) * 1e6)
                src[i] = sink[k] = finish
                arrival = finish + delay
            if at >= warm:
                transfers[int(target)].append(arrival - at)
            push(arrival, 1, k, ids)

    def schedule(i, now):
        if not idle[i] or not ready[i]:
            return
        q = ready[i]
        deadline = (
            now
            if len(q) >= (min(active[i], cap[i]) if active_gate and i < t else cap[i])
            else max(now, q[0][0] + (wait_t if i < t else wait_d))
        )
        if deadline < due[i]:
            due[i] = deadline
            push(deadline, 3, i)

    if rate:
        push(incoming.expovariate(rate / 1000), 2, 0)
    else:
        starts = [incoming.random() for _ in range(t)] if start_cohorts else []
        for j in range(n):
            a = (starts[home[j]] if start_cohorts else incoming.random()) * min(
                warm * 0.5, 50
            )
            admit(j, a, a)
        free.clear()
    while events:
        now, kind, _, i, p = heappop(events)
        if now >= end:
            break
        side = int(i >= t)
        if kind == 4:
            at, ids = p
            sink[i] = max(now, sink[i]) + v["h2d"][len(ids)]
            if at >= warm:
                transfers[1].append(sink[i] - at)
            push(sink[i], 1, i, ids)
        elif kind == 2:
            if now >= warm:
                arrivals += 1
                qlens.append(len(pending))
            if free:
                admit(free.popleft(), now, now)
            else:
                pending.append(now)
            push(now + incoming.expovariate(rate / 1000), 2, 0)
        elif kind == 1:
            for j in p:
                assert states[j] == side and dest[side][j] == i
                states[j] = side + 2
                ready[i].append((now, j))
            schedule(i, now)
        elif kind == 3:
            if due[i] != now:
                continue
            assert idle[i]
            idle[i] = False
            due[i] = math.inf
            b = min(len(ready[i]), cap[i])
            assert b > 0
            batch = []
            for _ in range(b):
                at, j = ready[i].popleft()
                assert states[j] == side + 2
                states[j] = side + 4
                batch.append(j)
                if now >= warm:
                    waits[side].append(now - at)
            length = service[side][b]
            if noise:
                length *= rng.choice(v[cuda[i] + "noise"][b])
            finish = now + length
            busy[i] += max(0, min(finish, end) - max(warm, now))
            if now >= warm:
                stats[side][b] += 1
            if trace and finish > warm and now < warm + 150:
                timeline.append(
                    {
                        "start": now - warm,
                        "end": finish - warm,
                        "worker": i,
                        "b": b,
                        "slot0": 0 in batch,
                    }
                )
            if side:
                launched += b
            push(finish, 0, i, batch)
        else:
            assert kind == 0 and not idle[i]
            idle[i] = True
            back = []
            for j in p:
                assert states[j] == 4 + side
                if side:
                    states[j] = 0
                    back.append(j)
                    continue
                # Only a completed verification makes the next anchor and KV visible.
                c = prompts[j][steps[j]]
                steps[j] += 1
                outputs[j] += c
                total_tokens += c
                retired += 1
                if now >= warm:
                    rounds.append(now - last[j])
                    tokens += c
                    blocks += 1
                last[j] = now
                if steps[j] == len(prompts[j]):
                    assert outputs[j] == 127
                    if now >= warm:
                        done += 1
                        sojourn.append(now - birth[j])
                    states[j] = -1
                    active[home[j]] -= 1
                    if not rate:
                        admit(j, now, now, enqueue=not refill_with_reply)
                        if refill_with_reply:
                            back.append(j)
                    elif pending:
                        admit(j, now, pending.popleft())
                    else:
                        free.append(j)
                else:
                    states[j] = 1
                    back.append(j)
            if back:
                route(i, back, now)
            schedule(i, now)
    assert launched - retired == sum(s in (0, 2, 4, 5) for s in states)
    assert total_tokens == 127 * (issued - sum(s >= 0 for s in states)) + sum(
        o for s, o in zip(states, outputs) if s >= 0
    )
    assert max(busy) <= duration + 1e-6

    def quant(a, p=95):
        return float(np.percentile(a, p)) if a else 0.0

    def mean(a):
        return sum(a) / max(1, len(a))

    def batch(h):
        return sum(k * x for k, x in h.items()) / max(1, sum(h.values()))

    result = {
        "model": v["model"],
        "L": v["L"],
        "g": w,
        "t": t,
        "d": d,
        "layout": layout,
        "wait_t": wait_t,
        "wait_d": wait_d,
        "dtcap": dtcap,
        "links": links,
        "control_us": control_us,
        "scale_t": scale_t,
        "scale_d": scale_d,
        "raw": raw,
        "fill": fill,
        "rate": rate,
        "seed": seed,
        "warm": warm,
        "duration": duration,
        "n": n,
        "tokens": tokens,
        "done": done,
        "rounds": blocks,
        "tps": tokens * 1000 / duration,
        "norm": blocks * v["tau"] * 1000 / duration,
        "gain": blocks * v["tau"] * 1000 / duration / w / v["base"],
        "actual": tokens * 1000 / duration / w / v["base"],
        "b_t": batch(stats[0]),
        "b_d": batch(stats[1]),
        "util_t": mean(busy[:t]) / duration,
        "util_d": mean(busy[t:]) / duration,
        "q_t": mean(waits[0]),
        "q_d": mean(waits[1]),
        "q95_t": quant(waits[0]),
        "q95_d": quant(waits[1]),
        "wire": mean(transfers[1]),
        "wire95": quant(transfers[1]),
        "round_ms": mean(rounds),
        "p95": quant(rounds),
        "req95": quant(sojourn),
        "arrivals": arrivals,
        "backlog": len(pending),
        "q_in": mean(qlens),
    }
    if trace:
        result.update(timeline=timeline, hist=[dict(h) for h in stats])
    return result
