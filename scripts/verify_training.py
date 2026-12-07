"""Is the federated model actually learning? Measured through the real HTTP server, SYNTHETIC data.

Per round and company: mean reconstruction error (MSE, locally-scaled space) of the global model on that
company's held-out NORMAL windows and on its held-out ANOMALOUS windows. Learning = normal error falls well
below the untrained model's. Also checks the weights moved and that a model trained on shuffled columns
(structure destroyed) does NOT get the same low error.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).parent))
from run_platform_experiment import ROUNDS, register, start  # noqa: E402

from fedplatform import model as M  # noqa: E402
from fedplatform.client import FedClient, LocalData, evaluate  # noqa: E402
from fedplatform.domains import generate  # noqa: E402

R, EP = 12, 3
srv, base = start({"cold_chain": {"min_clients": 3}})
cos = []
for i, n in enumerate(["ColdChain-A", "ColdChain-B", "ColdChain-C"], 1):
    x, y, _ = generate("cold_chain", 1500, 400, i, data_seed=0)
    cos.append((n, FedClient(base, register(base, n, "cold_chain"), LocalData(x, y))))


def err(w, d):
    te = d.test_idx
    s = M.scores(w, d.scaled(te)); y = d.y[te]
    return s[y == 0].mean(), s[y == 1].mean()


w0 = cos[0][1].fetch()["weights"]
print(f"{'round':>5} | " + " | ".join(f"{n}: normal err / anomaly err / AUC" for n, _ in cos))
for r in range(R + 1):
    row = []
    gw = cos[0][1].fetch()["weights"]
    for n, c in cos:
        a, b = err(gw, c.data)
        row.append(f"{a:5.3f} / {b:6.3f} / {evaluate(gw, c.data)['auc']:.3f}")
    print(f"{r:>5} | " + " | ".join(row))
    if r < R:
        for n, c in cos:
            c.participate(epochs=EP, seed=0)
wf = cos[0][1].fetch()["weights"]
print("\nweights moved from init: L2 =", round(M.norm(M.delta(wf, w0)), 3))
# control: same training budget on shuffled-column data (destroys feature structure) -> should NOT learn well
n, c = cos[0]
xs = c.data.scaled(c.data.train_idx).copy()
rng = np.random.default_rng(0)
for j in range(xs.shape[1]):
    xs[:, j] = rng.permutation(xs[:, j])
ws, _ = M.train_local(w0, xs, R * EP)
wr, _ = M.train_local(w0, c.data.scaled(c.data.train_idx), R * EP)
print("control, normal-window error on ColdChain-A test: real data %.3f | shuffled-column data %.3f | untrained %.3f"
      % (err(wr, c.data)[0], err(ws, c.data)[0], err(w0, c.data)[0]))
srv.should_exit = True
