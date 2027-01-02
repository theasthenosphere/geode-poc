"""Frozen source checkpoint evaluation, no training."""

import pathlib, json, torch, numpy as np, sys, math

D = pathlib.Path(__file__).resolve().parent
torch.set_num_threads(1)
outdir = D / (sys.argv[1] if len(sys.argv) > 1 else "fit")
source = json.loads((D / "SOURCE588.json").read_text())
target = json.loads((D / "TARGET588.json").read_text())
fits = json.loads((outdir / "SOURCE_RESULTS.json").read_text())


def ridge(z, y, s, normal="global"):
    z = np.asarray(z)
    rms = np.sqrt(np.mean((z if normal == "global" else z[s]) ** 2))
    assert rms > 0
    zz = z / rms
    A = zz[s].T @ zz[s] + 0.1 * np.eye(zz.shape[1])
    w = np.linalg.solve(A, zz[s].T @ np.eye(10)[y[s]])
    return w, rms, float(np.linalg.cond(A))


def metric(p, y, t, nonc):
    z = p == y
    return dict(
        n=len(t),
        correct=int(z[t].sum()),
        noncommuting_n=int(nonc[t].sum()),
        noncommuting_correct=int((z[t] & nonc[t]).sum()),
        commuting_correct=int((z[t] & ~nonc[t]).sum()),
        pred=p.tolist(),
    )


res = {}
for key, entry in target.items():
    seed = int(key)
    x = np.array(entry["X"])
    y = np.array(entry["target_y"])
    s = np.array(entry["support"])
    t = np.array(entry["held"])
    nc = np.array(entry["noncommuting"])
    m = np.array(entry["M"])
    a, b = x.T
    d = np.array(source[key]["D"])
    identity = d[0, 0]
    inv = d[identity]
    recon = d[:, inv]
    assert np.array_equal(recon, m)
    reg = np.eye(10)[recon]
    assert np.array_equal(reg[b] @ reg[a], reg[recon[a, b]])

    def assess(z, rev):
        w, rms, cond = ridge(z, y, s)
        p = (z / rms @ w).argmax(1)
        fix = (rev / rms @ w).argmax(1)
        rw, rr, rc = ridge(rev, y, s)
        refit = (rev / rr @ rw).argmax(1)
        sw, sr, sc = ridge(z, y, s, "support")
        supp = (z / sr @ sw).argmax(1)
        return dict(
            forward=metric(p, y, t, nc),
            reverse_fixed=metric(fix, y, t, nc),
            reverse_refit=metric(refit, y, t, nc),
            support_rms=metric(supp, y, t, nc),
            condition=cond,
            reverse_condition=rc,
            support_condition=sc,
        )

    row = {
        "analytic": assess(
            (reg[b] @ reg[a]).reshape(100, -1), (reg[a] @ reg[b]).reshape(100, -1)
        )
    }
    for arm, fit in fits[key].items():
        e = torch.load(outdir / f"MATRIX_{seed}_{arm}.pt", weights_only=True)[
            "E"
        ].numpy()
        z = (e[a] @ e[b]).reshape(100, 16)
        rev = (e[b] @ e[a]).reshape(100, 16)
        row[arm] = assess(z, rev)
        row[arm]["source_fit"] = fit["fit"]
    res[key] = row
(outdir / "EVAL_RESULTS.json").write_text(json.dumps(res, indent=2, sort_keys=True))
arms = ["CE", "R", "O", "RO", "SO", "analytic"]
rng = np.random.default_rng(132)
boot = rng.integers(0, 12, (10000, 12))


def ci(vals):
    x = np.array(vals, float)
    return [float(x.mean()), *np.percentile(x[boot].mean(1), [2.5, 97.5]).tolist()]


def perf(k, field="forward"):
    return np.array([v[k][field]["correct"] / v[k][field]["n"] for v in res.values()])


def ncperf(k):
    return [
        v[k]["forward"]["noncommuting_correct"] / v[k]["forward"]["noncommuting_n"]
        for v in res.values()
    ]


summary = {}
for k in arms:
    summary[k] = {
        "held": ci(perf(k)),
        "noncommuting": ci(ncperf(k)),
        "worst": float(perf(k).min()),
        "source_min": (
            min(r[k]["source_fit"] for r in res.values()) if k != "analytic" else None
        ),
        "fixed_reverse": ci(perf(k, "reverse_fixed")),
        "refit_reverse": ci(perf(k, "reverse_refit")),
        "support_only_rms": ci(perf(k, "support_rms")),
    }
summary["contrasts"] = {
    f"RO-{k}": ci(perf("RO") - perf(k)) for k in ("CE", "R", "O", "SO")
}
summary["interaction"] = ci(perf("RO") - perf("R") - perf("O") + perf("CE"))
summary["per_seed"] = {
    k: {a: r[a]["forward"]["correct"] for a in arms} for k, r in res.items()
}
(outdir / "SUMMARY588.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
print(json.dumps(summary, indent=2, sort_keys=True))
