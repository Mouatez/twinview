"""E31 single-text scorer: atoms -> masked items -> text -> encoder embedding -> D-ss / family / retrieval score
for one train_xv.py run (GPU or CPU). The white-box attacker (attack.py) uses it.

Built from the pipeline pieces, so an unedited atom dict reproduces the run's stored embedding and D-ss prediction
(check with reproduce()):
  text      xv_views.masked_items + xv_views.render (spec masks, fair-share budget, jina tokenizer) + the view prefix
  encoder   xembed.load_encoder (base jina + the run LoRA adapter), M.tokenize / M.embed_ids
  D-ss      robust.score.Models (standardized LR on the fit static units; cal max-F1 threshold)
  family    fam3 (gafgyt, mirai, tsunami) cosine 10-NN vote over the fit gallery, and the cosine family prototypes
            of the fit static malware (for a differentiable family score and for D-ps / retrieval targets)
White-box gradient: score_grad() returns d(D-ss logit)/d(input embedding) per text position (one autograd pass
through the encoder and a torch copy of the LR head), so attack.py ranks candidate benign items by the token
gradient. No sample is executed; the input is the atom cache only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))
from full import xv_views as XV  # noqa: E402
from full.robust.score import FAM3, Models, Run  # noqa: E402


class Scorer:
    def __init__(self, run: Path, spec: dict, dev=None, fp16=None, head_run: Path | None = None):
        import torch
        from full.xembed import load_encoder
        self.run = Path(run).resolve()
        self.dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = self.dev.type == "cuda" if fp16 is None else fp16
        self.model, self.tok, self.ra, self.cfg = load_encoder(self.run, self.dev)
        import model as M
        self.M = M
        self.pre = M.PREFIXES[self.ra.get("prefix_set", "jina")]
        self.pool = self.ra.get("pool", "mean")
        self.max_len = self.ra.get("max_len", 640)
        self.spec = XV.load_spec(spec) if isinstance(spec, str) else spec
        from full import paths as P
        XV._init(self.spec, str(P.WORK / "hf/jina_tokenizer.json"))  # worker state for masked_items / render (same token counter as xv_views)
        # downstream (D-ss LR + cal threshold, fam3 galleries) from the run, or from head_run (E32 D2: the same
        # encoder, a run-layout dir with the D2 embeddings and its refit heads)
        self.head_run = Path(head_run).resolve() if head_run else None
        self.R = Run(self.head_run or self.run)
        self.Mo = Models(self.R)
        self._head_torch()
        self._fam_proto()

    # ---- text and embedding ----
    def text(self, atoms: dict, view: str) -> str:
        items = XV.masked_items({k: [list(x) for x in v] for k, v in atoms.items()}, view)
        t, _, _ = XV.render(items, view)
        return t

    def _ids(self, text: str, view: str):
        pfx = self.pre["static" if view == "static" else "net"]
        return self.M.tokenize(self.tok, [pfx + text], self.max_len)[0]

    def embed_text(self, text: str, view: str) -> np.ndarray:
        return self.M.embed_ids(self.model, self.tok, [self._ids(text, view)], self.dev, self.pool,
                                fp16=self.fp16)[0]

    def embed_atoms(self, atoms: dict, view: str) -> np.ndarray:
        return self.embed_text(self.text(atoms, view), view)

    def embed_texts(self, texts: list, view: str, max_tokens=16384) -> np.ndarray:
        ids = [self._ids(t, view) for t in texts]
        return self.M.embed_ids(self.model, self.tok, ids, self.dev, self.pool, max_tokens=max_tokens, fp16=self.fp16)

    # ---- attack API (adv/attack.py): state of an atom dict; defended scorers (adv/defend.py) give the same API ----
    def state(self, atoms: dict, need_z=True) -> dict:
        z = self.embed_text(self.text(atoms, "static"), "static")
        return {"logit": self.dss_logit(z), "prob": float(self.dss_prob(z)[0]), "detected": bool(self.dss_detected(z)),
                "z": z}

    def state_many(self, atoms_list: list) -> list:
        Z = self.embed_texts([self.text(x, "static") for x in atoms_list], "static")
        return [{"logit": self.dss_logit(z)} for z in Z]

    # ---- D-ss head as torch (standardize -> logistic) ----
    def _head_torch(self):
        import torch
        pipe = self.Mo.clf
        sc = pipe.named_steps["standardscaler"]
        lr = pipe.named_steps["logisticregression"]
        self.j = self.Mo.j  # index of class 1
        w = lr.coef_[0] / sc.scale_
        b = float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum())
        # class order: logit of class 1 is +w.z+b when classes_=[0,1]; predict_proba[:,j] matches
        sgn = 1.0 if list(lr.classes_).index(1) == 1 else -1.0
        self.w = torch.tensor(sgn * w, dtype=torch.float32, device=self.dev)
        self.b = torch.tensor(sgn * b, dtype=torch.float32, device=self.dev)
        self.thr = float(self.Mo.t)

    def dss_logit(self, z: np.ndarray) -> float:
        return float(np.asarray(z) @ self.w.detach().cpu().numpy() + self.b.item())

    def dss_prob(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return self.Mo.det(X)

    def dss_detected(self, z: np.ndarray) -> bool:
        return self.dss_prob(z)[0] >= self.thr

    # ---- family ----
    def _fam_proto(self):
        proto = {}
        gu, gX = self.Mo.fam_s
        for f in FAM3:
            idx = [i for i, u in enumerate(gu) if u["family"] == f]
            if idx:
                v = gX[idx].mean(0)
                proto[f] = v / max(1e-12, np.linalg.norm(v))
        self.proto = proto

    def family_knn(self, X: np.ndarray, gallery="static") -> list:
        gal = self.Mo.fam_s if gallery == "static" else self.Mo.fam_n
        return self.Mo.fam(gal, np.atleast_2d(X))

    def family_cos(self, z: np.ndarray) -> dict:
        return {f: float(np.asarray(z) @ p) for f, p in self.proto.items()}

    # ---- white-box gradient of the D-ss logit w.r.t. input embeddings ----
    def score_grad(self, text: str, view: str):
        """(logit, grad[n_pos, dim], token_ids, n_prefix): grad of the D-ss logit by input embedding position."""
        import torch
        import torch.nn.functional as F
        inner = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        emb_layer = inner.get_input_embeddings()
        tid = self._ids(text, view)
        pfx = self.pre["static" if view == "static" else "net"]
        npre = len(self.M.tokenize(self.tok, [pfx], self.max_len, append_eos=False)[0]) if False else \
            len(self.tok(pfx, add_special_tokens=True)["input_ids"])
        ids_t = torch.tensor([tid], device=self.dev)
        mask = torch.ones_like(ids_t)
        x = emb_layer(ids_t).float().detach().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            h = inner(inputs_embeds=x.to(emb_layer.weight.dtype) if not self.fp16 else x,
                      attention_mask=mask).last_hidden_state
        if self.pool == "mean":
            m = mask.unsqueeze(-1).to(h.dtype)
            z = (h * m).sum(1).float() / m.sum(1).float().clamp(min=1.0)
        else:
            z = h[:, -1].float()
        z = F.normalize(z, dim=-1)[0]
        logit = z @ self.w + self.b
        g, = torch.autograd.grad(logit, x)
        return float(logit), g[0].detach().cpu().numpy(), tid, npre

    # ---- verification ----
    def reproduce(self, n=50):
        """Cosine of embed_atoms vs the run's stored embedding, and D-ss pred agreement, on n stored static units."""
        import json
        U = [json.loads(x) for x in open(self.run / "units.jsonl")]
        su = {u["unit"]: u for u in U if u["view"] == "static"}
        from full.study import atoms as AT
        import gzip
        want = set(list(su)[:n])
        cos, agree, m = [], [], 0
        with gzip.open(AT.CACHE / "static.jsonl.gz", "rt") as fh:
            for ln in fh:
                if m >= n:
                    break
                d = json.loads(ln)
                if d["unit"] not in want or d["unit"] not in self.R.ES:
                    continue
                z = self.embed_atoms(d["atoms"], "static")
                z0 = self.R.ES[d["unit"]]
                cos.append(float(z @ z0 / (np.linalg.norm(z) * np.linalg.norm(z0))))
                agree.append(bool(self.dss_prob(z)[0] >= self.thr) == bool(self.dss_prob(z0)[0] >= self.thr))
                m += 1
        return {"n": len(cos), "cos_min": min(cos) if cos else None, "cos_mean": float(np.mean(cos)) if cos else None,
                "dss_agree": float(np.mean(agree)) if agree else None}


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    sc = Scorer(a.run, a.spec)
    if a.check:
        print(json.dumps(sc.reproduce(a.n), indent=1))
