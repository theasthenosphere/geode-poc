"""Fit source-only representations. Never reads TARGET588.json."""

import pathlib, json, torch, numpy as np, sys, time
from torch import nn
import torch.nn.functional as F

D = pathlib.Path(__file__).resolve().parent
torch.set_num_threads(1)
ARMS = {
    "CE": (0, 0, False),
    "RO": (10, 10, False),
    "SO": (10, 10, True),
    "O": (0, 10, False),
    "R": (10, 0, False),
}
inputs = json.loads((D / "SOURCE588.json").read_text())
outdir = D / (sys.argv[1] if len(sys.argv) > 1 else "fit")
outdir.mkdir(exist_ok=True)


def model(seed):
    torch.manual_seed(seed)
    e = nn.Parameter(torch.randn(10, 4, 4) * 0.2)
    h = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 10))
    return e, h


def source_train(entry, seed, arm):
    x = torch.tensor(entry["X"], dtype=torch.long)
    d = torch.tensor(entry["D"], dtype=torch.long).flatten()
    sh = torch.tensor(entry["Dshuf"], dtype=torch.long).flatten()
    e, h = model(seed)
    init = (
        torch.cat(
            (e.detach().flatten(), *(p.detach().flatten() for p in h.parameters()))
        )
        .numpy()
        .tobytes()
    )
    import hashlib

    init_sha = hashlib.sha256(init).hexdigest()
    opt = torch.optim.AdamW([e, *h.parameters()], lr=0.01)
    wR, wO, use_sh = ARMS[arm]
    I = torch.eye(4)
    trace = []
    for step in range(1, 401):
        a, b = e[x.T]
        f = a @ b.transpose(1, 2)
        out = h(f.reshape(100, 16))
        ce = F.cross_entropy(out, d)
        R = (f - e[d]).square().mean()
        S = (f - e[sh]).square().mean()
        O = (e @ e.transpose(1, 2) - I).square().mean()
        loss = ce
        if wR:
            loss = loss + wR * (S if use_sh else R)
        if wO:
            loss = loss + wO * O
        opt.zero_grad()
        loss.backward()
        if step in (1, 100, 200, 400):
            grad = float(
                torch.cat([p.grad.flatten() for p in [e, *h.parameters()]]).norm()
            )
            trace.append(
                dict(
                    step=step,
                    ce=float(ce.detach()),
                    rel=float(R.detach()),
                    shuf=float(S.detach()),
                    orth=float(O.detach()),
                    loss=float(loss.detach()),
                    grad=grad,
                )
            )
        opt.step()
    # Recompute post-update source classification.
    with torch.no_grad():
        a, b = e[x.T]
        f = a @ b.transpose(1, 2)
        out = h(f.reshape(100, 16))
        pred = out.argmax(1)
        ce = F.cross_entropy(out, d)
        R = (f - e[d]).square().mean()
        S = (f - e[sh]).square().mean()
        O = (e @ e.transpose(1, 2) - I).square().mean()
        sv = torch.linalg.svdvals(e)
        dist = torch.cdist(e.reshape(10, -1), e.reshape(10, -1))
        dist.fill_diagonal_(float("inf"))
        result = dict(
            seed=seed,
            arm=arm,
            initial_sha=init_sha,
            params=e.numel() + sum(p.numel() for p in h.parameters()),
            fit=int((pred == d).sum()),
            pred=pred.tolist(),
            logits=out.tolist(),
            ce=float(ce),
            rel=float(R),
            shuf=float(S),
            orth=float(O),
            singular_values=sv.tolist(),
            minimum_distance=float(dist.min()),
            trace=trace,
        )
    return result, dict(E=e.detach(), classifier=h.state_dict())


results = {}
timings = {}
for key, entry in inputs.items():
    seed = int(key)
    arms = {}
    for arm in ARMS:
        start = time.perf_counter()
        result, state = source_train(entry, seed, arm)
        timings[key + "_" + arm] = time.perf_counter() - start
        torch.save(state, outdir / f"MATRIX_{seed}_{arm}.pt")
        arms[arm] = result
        print(
            seed,
            arm,
            result["fit"],
            result["ce"],
            result["rel"],
            result["orth"],
            flush=True,
        )
    assert len({v["initial_sha"] for v in arms.values()}) == 1
    results[key] = arms
    (outdir / "SOURCE_RESULTS.json").write_text(
        json.dumps(results, indent=2, sort_keys=True)
    )
    (outdir / "TIMING.json").write_text(json.dumps(timings, indent=2))
print("TRAIN_COMPLETE", outdir)
