"""Qwen3.8-27B DFlash2 early exit. Matched token/prefix baseline and target taps."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "logs/q38_cut_20261219"
STORE = ROOT / "profiles/q38_cut_20261219"
MODEL = Path.home() / "models/q38-nvfp4"
DIM = 5120
W = 8


def read(p):
    return json.loads(p.read_text())


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2) + "\n")
    tmp.replace(p)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unit(x):
    return F.rms_norm(x.float(), (DIM,), eps=1e-8).bfloat16()


def pair(q, y):
    k = (q[:, 1:] == y[:, :-1]).long().cumprod(1).sum(1)
    return torch.stack([k, y.gather(1, k[:, None])[:, 0]], 1)


def dataset(src, device):
    if src == "pilot":
        store = ROOT / "profiles/early_hybrid_20261216/q38"
        plan = read(ROOT / "logs/early_hybrid_20261216/q38/plan.json")
    else:
        store = STORE / src
        plan = read(LOG / src / "plan.json")
    req = read(store / "requests.json")
    assert len({x["uuid"] for x in req}) == len(req)
    assert len({tuple(x["ids"]) for x in req}) == len(req)
    assert sha(store / "requests.json") == plan["request_sha"]
    rows = []
    taps = plan["taps"]
    data = torch.empty(len(req) * 11, len(taps) + 1, W, DIM, dtype=torch.bfloat16)
    offset = 0
    for p in req:
        key = p["key"]
        tr = read(store / (key + ".json"))
        hist = []
        for j, r in enumerate(tr[:-1][:11]):
            if j == 0 and src == "pilot":
                continue
            path = store / "features" / f"{key}_{j}.pt"
            v = torch.load(path, map_location="cpu", weights_only=True)
            assert v.shape == data[offset].shape and v.dtype == data.dtype
            data[offset].copy_(v)
            assert (
                r["a"] == tr[j + 1]["q"][0] and r["target_graph"] and r["draft_graph"]
            )
            if j:
                assert not hist or max(hist) < offset * W
                rows.append(
                    {
                        "key": key,
                        "step": j,
                        "task": p["task"],
                        "split": p["split"],
                        "offset": offset,
                        "q": r["q"],
                        "y": r["y"],
                        "gold": [r["k"], r["a"]],
                        "history": ([-1] * 16 + hist)[-16:],
                    }
                )
            hist.extend(offset * W + i for i in range(1 + r["k"]))
            offset += 1
    print("data", src, len(rows), "blocks", time.ctime(), flush=True)
    splits = {}
    for s in ["train", "dev", "test"]:
        subset = [r for r in rows if r["split"] == s]
        b = {
            k: torch.tensor([r[k] for r in subset], device=device)
            for k in ["q", "y", "gold", "offset", "history"]
        }
        assert torch.equal(pair(b["q"], b["y"]), b["gold"])
        splits[s] = b
    return data[:offset], taps, rows, splits


def tensor(name):
    for p in MODEL.glob("*.safetensors"):
        with safe_open(p, framework="pt") as f:
            if name in f.keys():  # noqa: SIM118
                return f.get_tensor(name)
    raise KeyError(name)


def weights(device):
    # Match the earlier training readout. Native FP4 is checked separately on CUDA.
    h = tensor("lm_head.weight")
    assert h.dtype == torch.uint8
    s = (
        tensor("lm_head.weight_scale").float()
        * tensor("lm_head.weight_scale_2").float()
    )
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=device
    )
    head = torch.empty(len(h), DIM, dtype=torch.bfloat16, device=device)
    for j in range(0, len(h), 2048):
        v = h[j : j + 2048].to(device)
        ids = torch.stack([v % 16, v // 16], -1).flatten(1)
        head[j : j + 2048].copy_(
            lut[ids.long()] * s[j : j + 2048].to(device).repeat_interleave(16, 1)
        )
    return head, tensor("model.language_model.embed_tokens.weight").to(device)


def metrics(y, b):
    gold = b["gold"]
    p = pair(b["q"], y)
    k = gold[:, 0]
    return {
        "n": len(k),
        "hit": (p == gold).all(1).float().mean().item(),
        "k": (p[:, 0] == k).float().mean().item(),
        "early": (p[:, 0] < k).float().mean().item(),
        "late": (p[:, 0] > k).float().mean().item(),
        "a_true": (y.gather(1, k[:, None])[:, 0] == gold[:, 1]).float().mean().item(),
        "tokens": (y == b["y"]).float().mean().item(),
    }


@torch.no_grad()
def teacher(final, head, b):
    pieces = []
    for idx in torch.arange(len(b["q"]), device=head.device).split(128):
        x = final[b["offset"][idx]]
        logits = F.linear(x, head)
        top = logits.topk(32, dim=-1).indices
        offer = F.pad(b["q"][idx, 1:], (0, 1), value=-1)
        ids = torch.cat([top, offer[..., None], b["y"][idx, ..., None]], -1)
        valid = ids >= 0
        valid[..., 32] &= (top != offer[..., None]).all(-1)
        valid[..., 33] &= (ids[..., :33] != ids[..., 33:]).all(-1)
        scores = logits.gather(-1, ids.clamp_min(0)).float().masked_fill(~valid, -1e4)
        pieces.append((ids.clamp_min(0), scores))
    return tuple(torch.cat(v) for v in zip(*pieces))


def batch(b, i):
    return {k: v[i] for k, v in b.items()}


def inputs(b, x, final, embed):
    idx = b["history"]
    return (
        x[b["offset"]],
        embed[b["q"]],
        final.flatten(0, 1)[idx.clamp_min(0)],
        idx >= 0,
    )


class Exit(nn.Module):
    """Trainable causal adapter with a ridge skip and shared verified-history memory."""

    def __init__(self, width, depth, dropout=0.0):
        super().__init__()
        self.register_buffer("ridge", torch.zeros(DIM, DIM, dtype=torch.bfloat16))
        self.register_buffer("scale", torch.ones(()))
        self.read = nn.Linear(DIM, width, bias=False)
        self.token = nn.Linear(DIM, width, bias=False)
        self.prev = nn.Linear(DIM, width, bias=False)
        self.offer = nn.Linear(DIM, width, bias=False)
        self.pos = nn.Parameter(torch.randn(24, width) * 0.02)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                width // 64,
                width * 3,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, DIM, bias=False)
        nn.init.zeros_(self.up.weight)
        self.register_buffer(
            "causal", torch.ones(24, 24, dtype=torch.bool).triu(1), persistent=False
        )

    def forward(self, x, tok, prev, valid):
        x = unit(x)
        tok = unit(tok)
        offer = F.pad(tok[:, 1:], (0, 0, 0, 1))
        cur = self.read(x) + self.token(tok) + self.offer(offer)
        h = torch.cat([self.prev(unit(prev)), cur], 1) + self.pos
        mask = F.pad(~valid, (0, W), value=False)
        # Invalid history has a self edge only, avoiding all-masked attention rows.
        blocked = (self.causal[None] | mask[:, None, :]) & ~torch.eye(
            24, dtype=torch.bool, device=x.device
        )
        blocked = blocked.repeat_interleave(self.layers[0].self_attn.num_heads, 0)
        for layer in self.layers:
            h = layer(h, src_mask=blocked)
        return (x @ self.ridge).float() + self.up(
            self.norm(h[:, 16:])
        ).float() * self.scale

    @torch.no_grad()
    def init_skip(self, x, tok, final, b, cut):
        ix = b["offset"][:8192]
        a = unit(x[ix] if cut else tok[b["q"][: len(ix)]]).flatten(0, 1).float()
        t = final[ix].flatten(0, 1).float()
        self.scale.copy_(t.square().mean().sqrt())
        gram = a.T @ a
        gram.diagonal().add_(0.04 * gram.diagonal().mean())
        self.ridge.copy_(torch.linalg.solve(gram, a.T @ t))


def predict(model, b, x, final, embed, cut):
    h, tok, prev, valid = inputs(b, x, final, embed)
    return model(h if cut else tok, tok, prev, valid)


@torch.no_grad()
def evaluate(m, b, x, final, embed, head, cut, project=None):
    out = []
    for idx in torch.arange(len(b["q"]), device=head.device).split(96):
        with torch.autocast(head.device.type, dtype=torch.bfloat16):
            z = predict(m, batch(b, idx), x, final, embed, cut).bfloat16()
        out.append(project(z) if project else F.linear(z, head).argmax(-1))
    y = torch.cat(out)
    return metrics(y, b), pair(b["q"], y)


def loss_fn(out, b, truth, head, ids, teacher_scores, scale, full):
    z = out.bfloat16()
    logits = (
        (head[ids] @ z.unsqueeze(-1))
        .squeeze(-1)
        .float()
        .masked_fill(teacher_scores < -9999, -1e4)
    )
    k = b["gold"][:, :1]
    pos = torch.arange(W, device=z.device)
    w = 1 + (pos <= k).float() + 2 * (pos == k).float()
    w = w / w.mean()
    kl = F.kl_div(
        logits.log_softmax(-1), teacher_scores.softmax(-1), reduction="none"
    ).sum(-1)
    target = (ids == b["y"][..., None]).long().argmax(-1)
    hard = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")

    def margin(v):
        return v[..., :1] - v[..., 1:4]

    gap = F.smooth_l1_loss(
        margin(logits), margin(teacher_scores), reduction="none"
    ).mean(-1)
    feature = F.smooth_l1_loss(out / scale, truth.float() / scale)
    loss = ((kl + 0.2 * hard + 0.18 * gap) * w).mean() + 0.2 * feature
    if full:
        ix = torch.arange(len(k), device=z.device)
        loss = loss + 0.15 * F.cross_entropy(
            F.linear(z[ix, k[:, 0]], head).float(), b["gold"][:, 1]
        )
    return loss


def curve(log, history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3), layout="constrained")
    ax[0].plot(
        [v["step"] for v in history if "loss" in v],
        [v["loss"] for v in history if "loss" in v],
        color="#13785b",
    )
    ax[0].set_title("Training loss")
    for key in ["hit", "k", "a_true"]:
        ax[1].plot(
            [v["step"] for v in history if "dev" in v],
            [v["dev"][key] * 100 for v in history if "dev" in v],
            marker="o",
            label=key,
        )
    fitted = [v for v in history if "train" in v]
    if fitted:
        ax[1].plot(
            [v["step"] for v in fitted],
            [v["train"]["hit"] * 100 for v in fitted],
            linestyle="--",
            color="#946124",
            label="train hit",
        )
    ax[1].set_title("Dev accuracy (%)")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.23)
        a.set_xlabel("Step")
    fig.savefig(log / "curves.tmp", format="png", dpi=130)
    (log / "curves.tmp").replace(log / "curves.png")
    plt.close(fig)


def train(args, cut, data, taps, rows, splits, head, embed, soft):
    name = f"{args.src}_{args.device}_h{cut}_w{args.width}_d{args.depth}"
    if args.full_ce:
        name += "_fullce"
    path = LOG / name
    path.mkdir(exist_ok=True, parents=True)
    if (path / "result.json").exists():
        return
    torch.manual_seed(args.seed)
    device = args.device
    train = splits["train"]
    final = data[:, -1].contiguous().to(device)
    x = (
        data[:, taps.index(cut)].contiguous().to(device)
        if cut
        else final.new_zeros((len(data), W, DIM))
    )
    m = Exit(args.width, args.depth, args.dropout).to(device)
    m.init_skip(x, embed, final, train, cut)
    params = sum(v.numel() for v in m.parameters())
    cfg = dict(
        vars(args),
        current_hidden=cut,
        params=params,
        frozen_ridge=m.ridge.numel(),
        examples={s: len(b["q"]) for s, b in splits.items()},
        readout="BF16 unpacked NVFP4, all 248320 ids",
        features="current tokens, next proposed token if any, up to 16 previously committed final states, optional current tap",
        first_saved_round=1 if args.src == "pilot" else 0,
        recipe="ridge skip, causal attention, top32 KL, native local CE, logit margin and feature regression",
        full_ce_at_boundary=args.full_ce or device == "cuda",
        script=sha(Path(__file__)),
        torch=str(torch.__version__),
    )
    save(path / "config.json", cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    n = len(train["q"])
    steps = math.ceil(n / args.bs) * args.epochs
    step = 0
    history = []
    best = -1
    start = time.monotonic()
    dest = STORE / (name + ".pt")
    for ep in range(args.epochs + 1):
        if ep:
            m.train()
            chunk = []
            for ix in torch.randperm(n, device=device).split(args.bs):
                step += 1
                if device == "cuda" and step % 100 == 1:
                    from collect_verify_guidance import admission

                    admission()
                lr = (
                    args.lr
                    * min(1, step / 15)
                    * (0.2 + 0.8 * (0.5 + 0.5 * math.cos(math.pi * step / steps)))
                )
                opt.param_groups[0]["lr"] = lr
                b = batch(train, ix)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device, dtype=torch.bfloat16):
                    out = predict(m, b, x, final, embed, cut)
                loss = loss_fn(
                    out,
                    b,
                    final[b["offset"]],
                    head,
                    soft[0][ix],
                    soft[1][ix],
                    m.scale,
                    args.full_ce or device == "cuda",
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    m.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                chunk.append(loss.detach())
                if step % 10 == 0 or step == steps:
                    history.append(
                        {
                            "step": step,
                            "loss": torch.stack(chunk).mean().item(),
                            "lr": lr,
                        }
                    )
                    save(path / "progress.json", history)
                    chunk = []
        m.eval()
        dev, _ = evaluate(m, splits["dev"], x, final, embed, head, cut)
        history.append(
            {"step": step, "epoch": ep, "dev": dev, "seconds": time.monotonic() - start}
        )
        if device == "cuda":
            history[-1]["train"], _ = evaluate(m, train, x, final, embed, head, cut)
        save(path / "progress.json", history)
        curve(path, history)
        print(name, history[-1], flush=True)
        if dev["hit"] > best:
            best = dev["hit"]
            state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            tmp = dest.with_suffix(".tmp")
            torch.save(
                {
                    "cfg": cfg,
                    "step": step,
                    "model": {
                        k: v.bfloat16() if v.ndim == 2 else v for k, v in state.items()
                    },
                },
                tmp,
            )
            tmp.replace(dest)
    ck = torch.load(dest, map_location=device, weights_only=True)
    m.load_state_dict(ck["model"])
    test, pairs = evaluate(m, splits["test"], x, final, embed, head, cut)
    save(
        path / "result.json",
        {
            "test": test,
            "selected_step": ck["step"],
            "dev_best": best,
            "checkpoint": sha(dest),
            "pred": pairs.tolist(),
        },
    )
    print(name, "TEST", test, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument(
        "--full-ce",
        action="store_true",
        help="Use full-vocabulary boundary CE also for the CPU pilot",
    )
    parser.add_argument("--src", default="pilot")
    parser.add_argument("--cuts", nargs="+", type=int, default=[48, 0, 40])
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--bs", type=int, default=96)
    parser.add_argument("--lr", type=float, default=0.00045)
    parser.add_argument("--seed", type=int, default=1912)
    args = parser.parse_args()
    if args.dropout is None:
        args.dropout = 0.1 if args.device == "cuda" else 0.0
    assert os.uname().nodename.split(".")[0] == "x5"
    if args.device == "cuda":
        from collect_verify_guidance import admission

        print(admission())
    torch.set_num_threads(14 if args.device == "cpu" else 4)
    data, taps, rows, splits = dataset(args.src, args.device)
    save(LOG / (args.src + "_index.json"), rows)
    while not (LOG / "q38-nvfp4.json").exists():
        time.sleep(5)
    head, embed = weights(args.device)
    print("head ready", head.shape, embed.shape, time.ctime(), flush=True)
    labels = teacher(data[:, -1].contiguous().to(args.device), head, splits["train"])
    print("teacher ready", time.ctime(), flush=True)
    for cut in args.cuts:
        train(args, cut, data, taps, rows, splits, head, embed, labels)


if __name__ == "__main__":
    main()
