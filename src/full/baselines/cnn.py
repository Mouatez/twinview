"""F4 neural baselines (E24): MalConv-style 1D-CNN on raw bytes (static) and a 1D-CNN on the first payload bytes
per flow (network). GPU env (torch):

    source scripts/env.sh; export WORK=$W
    CUDA_VISIBLE_DEVICES=<free> $PY -I src/full/baselines/cnn.py --views runs/<views f-srand> --name f-srand-malconv \
        --model malconv --seed 0 [--eval-on val] [--epochs 6] [--limit N] [--cpu]
    ... --model pktcnn --name f-srand-pktcnn

Inputs: the byte cache of static_feats.py --bytes (static_hc_bytes.npy, first 128 KiB of each binary, read from
the zip member; static only) and the packet tensor of net_feats.py (net_flow_pkt.npy). Units and parts as xeval
(common.load_units).
  malconv  embedding(257, 8) -> gated conv (128 filters, width 512, stride 512) -> global max pool -> fc 128 ->
           out (Raff et al. 2018, small). Tasks D-ss, D-ss-paired (binary), F-ss (fam5, fam3, fam2).
  pktcnn   per flow: embedding(257, 16) -> conv(64, k 7) -> conv(64, k 5, stride 2) -> max pool; then mean and
           max over the 16 flows -> fc 64 -> out. Task F-pp (active runs; fam5, fam3, fam2).
Training: Adam (lr 1e-3), batch 64, cross-entropy, --epochs epochs; the epoch with the best loss on a 10 % stop
set of the fit part (by a hash of nd_group; by unit id when that gives < 2 % of the fit units; never val or
test) is kept. The seed sets the init and the order.
Output: a run dir of common.Run (WORK/runs/<date>-bl-<name>/).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.baselines import common as C  # noqa: E402


def build(kind: str, n_out: int):
    import torch
    import torch.nn as nn

    class MalConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(257, 8, padding_idx=0)
            self.c1 = nn.Conv1d(8, 128, 512, stride=512)
            self.c2 = nn.Conv1d(8, 128, 512, stride=512)
            self.fc = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, n_out))

        def forward(self, x):  # x: long [b, L], 0 = pad, byte + 1
            e = self.emb(x).transpose(1, 2)
            h = self.c1(e) * torch.sigmoid(self.c2(e))
            return self.fc(h.max(-1).values)

    class PktCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(257, 16, padding_idx=256)
            self.conv = nn.Sequential(nn.Conv1d(16, 64, 7, padding=3), nn.ReLU(), nn.Conv1d(64, 64, 5, stride=2, padding=2),
                                      nn.ReLU())
            self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_out))

        def forward(self, x):  # x: long [b, F, L], 256 = pad
            b, f, L = x.shape
            h = self.conv(self.emb(x.view(b * f, L)).transpose(1, 2)).max(-1).values.view(b, f, -1)
            valid = (x != 256).any(-1, keepdim=True).float()
            mean = (h * valid).sum(1) / valid.sum(1).clamp(min=1)
            mx = (h * valid - 1e4 * (1 - valid)).max(1).values * (valid.sum(1) > 0).float()
            return self.fc(torch.cat([mean, mx], -1))

    return MalConv() if kind == "malconv" else PktCNN()


class Trainer:
    """fit(rows, y) on the memmap rows; predict(rows) -> class probabilities."""

    def __init__(self, kind, data, lens, seed, epochs, dev, log, stop_key):
        self.kind, self.data, self.lens, self.seed, self.epochs, self.dev, self.log = kind, data, lens, seed, epochs, dev, log
        self.stop_key = stop_key

    def batch(self, rows):
        import torch
        rows = np.asarray(rows).ravel()
        o = np.argsort(rows)
        x = np.empty((len(rows),) + self.data.shape[1:], self.data.dtype)
        x[o] = self.data[rows[o]]
        if self.kind == "malconv":
            x = x.astype(np.int64) + 1
            n = self.lens[rows]
            x[np.arange(x.shape[1])[None, :] >= n[:, None]] = 0
        return torch.from_numpy(x.astype(np.int64)).to(self.dev)

    def run(self, Xtr, ytr, Xtes, units_tr):
        import torch
        import torch.nn.functional as F
        torch.manual_seed(self.seed)
        cls = sorted(set(ytr))
        y = np.array([cls.index(v) for v in ytr])
        stop = np.array([int(hashlib.md5(("stop|" + self.stop_key(u)).encode()).hexdigest()[:8], 16) % 10 == 0
                         for u in units_tr])
        if stop.sum() < max(10, len(stop) // 50):  # few large groups (S-camp campaigns): stop set by unit id
            stop = np.array([int(hashlib.md5(("stop|" + u["unit"]).encode()).hexdigest()[:8], 16) % 10 == 0
                             for u in units_tr])
            self.log(f"  stop set by unit id ({int(stop.sum())} units): too few nd_group hits")
        tr_i, st_i = np.where(~stop)[0], np.where(stop)[0]
        net = build(self.kind, len(cls)).to(self.dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        rng = np.random.default_rng(self.seed)
        best, state = None, None
        for ep in range(self.epochs):
            net.train()
            t0 = time.time()
            perm = rng.permutation(tr_i)
            tot = 0.0
            for i in range(0, len(perm), 64):
                b = perm[i:i + 64]
                loss = F.cross_entropy(net(self.batch(Xtr[b])), torch.from_numpy(y[b]).to(self.dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            sl = self.loss(net, Xtr[st_i], y[st_i]) if len(st_i) else -ep
            self.log(f"  {self.kind} epoch {ep + 1}: train loss {tot / max(1, len(perm)):.4f} stop loss {sl:.4f} "
                     f"({time.time() - t0:.0f}s)")
            if best is None or sl < best:
                best, state = sl, {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(state)
        self.last_state = {k: v.cpu() for k, v in state.items()}
        return cls, [self.proba(net, X) for X in Xtes]

    def loss(self, net, X, y):
        import torch
        import torch.nn.functional as F
        P = self.proba(net, X)
        return float(F.nll_loss(torch.log(torch.from_numpy(P).clamp(min=1e-9)), torch.from_numpy(y)).item())

    def proba(self, net, X):
        import torch
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 128):
                out.append(torch.softmax(net(self.batch(X[i:i + 128])), -1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--views", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True, choices=("malconv", "pktcnn"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-on", default="test", choices=("test", "val"))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--label-sets", default="fam5,fam3,fam2")
    ap.add_argument("--tasks", default="det,fam")
    ap.add_argument("--limit", type=int, default=0, help="debug: keep every n-th unit so that about N units stay")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    S, N = C.load_units(a.views, a.eval_on)
    if a.limit:
        S, N = S[:: max(1, len(S) // a.limit)], N[:: max(1, len(N) // a.limit)]
    if a.model == "malconv":
        z = np.load(C.CACHE / "static_hc.npz")
        ids = [str(x) for x in z["ids"]]
        data = np.load(C.CACHE / "static_hc_bytes.npy", mmap_mode="r")
        lens = np.load(C.CACHE / "static_hc_bytes_len.npy")
        src = C.CACHE / "static_hc_bytes.npy"
    else:
        z = np.load(C.CACHE / "net_flow.npz")
        ids = [str(x) for x in z["ids"]]
        data = np.load(C.CACHE / "net_flow_pkt.npy", mmap_mode="r")
        lens = None
        src = C.CACHE / "net_flow_pkt.npy"
    idx = {u: i for i, u in enumerate(ids)}
    R = C.Run(a.name, vars(a), a.views, {"device": str(dev), "input": str(src), "torch": torch.__version__,
                                         "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None})
    X = np.arange(len(ids))[:, None]  # row index "features": the trainer reads the memmap rows
    T = Trainer(a.model, data, lens, a.seed, a.epochs, dev, R.log, lambda u: u["nd_group"])
    cur = {}

    def score(Xtr, ytr, Xs):
        cls, Ps = T.run(Xtr[:, 0], list(ytr), [x[:, 0] for x in Xs], cur["units"])
        score.last_model = T.last_state  # common.detection saves it to models/<task>__<model>.pt
        return [P[:, cls.index(1)] for P in Ps]

    def proba(Xtr, ytr, Xte):
        cls, (P,) = T.run(Xtr[:, 0], list(ytr), [Xte[:, 0]], cur["units"])
        proba.last_model = T.last_state
        return cls, P

    def det(task, corpora):  # the fit units in the same order as common.detection selects them
        cur["units"] = [u for u in S if u["p"] == "fit" and u["corpus"] in corpora and u["unit"] in idx]
        C.detection(R, S, idx, X, {a.model: score}, task=task, corpora=corpora)

    def fam(U, task, pred, ls):
        from full import xeval as XE
        lab = XE.labeler(ls)
        cur["units"] = [u for u in U if u["p"] == "fit" and pred(u) and lab(u) and u["unit"] in idx]
        C.family(R, U, idx, X, {a.model: proba}, task, pred, ls)
    tasks = set(a.tasks.split(","))
    if a.model == "malconv":
        if "det" in tasks:
            det("D-ss", C.DET)
            det("D-ss-paired", ("paired", "iotfw"))
        if "fam" in tasks:
            for ls in a.label_sets.split(","):
                fam(S, "F-ss", C.malfam, ls)
    else:
        for ls in a.label_sets.split(","):
            fam(N, "F-pp", lambda u: u["active"] == 1, ls)
    parts = {}
    for u in S + N:
        k = f"{u['view']}|{u['p']}"
        parts[k] = parts.get(k, 0) + 1
    R.close(parts)
    print(R.dir)


if __name__ == "__main__":
    main()
