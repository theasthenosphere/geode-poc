"""Prepare separate training/evaluation inputs, no model computation."""

import json, pathlib, numpy as np, hashlib

D = pathlib.Path(__file__).resolve().parent
X = np.array([(a, b) for a in range(10) for b in range(10)], dtype=int)


def write(name, obj):
    (D / name).write_text(json.dumps(obj, separators=(",", ":"), sort_keys=True))


source = {}
target = {}
for seed in range(9700, 9712):
    r = np.random.default_rng(seed)
    name = r.permutation(10)
    labels = r.permutation(10)
    a, b = X.T
    prod = (a % 5 + (-1) ** (a // 5) * (b % 5)) % 5 + 5 * ((a // 5) ^ (b // 5))
    m = np.empty((10, 10), int)
    m[name[a], name[b]] = name[prod]
    inv = np.argmax(m == name[0], axis=1)
    d = m[:, inv]
    y = labels[m.flatten()]
    r.permutation(10)  # preserve original confirm.py RNG consumption
    s = np.stack([r.permutation(np.where(y == i)[0]) for i in range(10)]).T.flatten()
    assert (
        len(set(s.tolist())) == 100
        and np.bincount(y[s[:20]], minlength=10).tolist() == [2] * 10
    )
    pr = np.random.default_rng(1000000 + seed)
    while True:
        sh = d.copy()
        for row in range(10):
            pos = np.array([i for i in range(10) if i != row])
            src = d[row, pos]
            while True:
                q = pr.permutation(src)
                if np.all(q != src):
                    break
            sh[row, pos] = q
        if not all(len(set(sh[:, j])) == 10 for j in range(10)):
            break
    assert (np.diag(sh) == np.diag(d)).all() and np.sum(sh != d) == 90
    assert all(sorted(sh[i]) == sorted(d[i]) for i in range(10))
    assert not all(len(set(sh[:, j])) == 10 for j in range(10))
    source[str(seed)] = {"X": X.tolist(), "D": d.tolist(), "Dshuf": sh.tolist()}
    target[str(seed)] = {
        "X": X.tolist(),
        "M": m.tolist(),
        "target_y": y.tolist(),
        "name": name.tolist(),
        "target_label_permutation": labels.tolist(),
        "support": s[:20].tolist(),
        "held": s[20:].tolist(),
        "noncommuting": (m[a, b] != m[b, a]).tolist(),
    }
write("SOURCE588.json", source)
write("TARGET588.json", target)
print(
    "12 fresh paired blocks, 20 target support, 80 held each; source/target separated"
)
