"""Encoder helpers shared by embed_frozen.py, train.py and smoke.py.

Model: jinaai/jina-code-embeddings-0.5b (Qwen2 base, 24 layers, hidden 896). Plain transformers
code, no trust_remote_code. The model card uses last-token pooling with no EOS appended, and
task prefixes such as "Find the most relevant code snippet given the following query:\n".
Turing GPUs: fp16 weights + autocast fp16 (no bf16), sdpa attention (no FlashAttention-2).

Download once (needs network):  python src/feas/model.py download
Torch is imported lazily, so evaluate.py can import the data helpers without a GPU.
"""
import json
import os
import random
import re
import subprocess
import sys

MODEL = "jinaai/jina-code-embeddings-0.5b"
REVISION = "4db235132dafbe56a8b9c5f59b59795ecf58a4a7"  # pinned HF commit (2026-11-25 download)
HIDDEN = 896

# View-specific instruction prefixes. "jina": the card's query/passage style (static = query,
# network = passage). "desc": a neutral description of each view. Default: jina.
PREFIXES = {
    "jina": {
        "static": "Find the network traffic of the following IoT ELF binary:\n",
        "net": "Candidate network traffic of an IoT binary in a sandbox:\n",
    },
    "desc": {
        "static": "Static features of an IoT ELF binary:\n",
        "net": "Network traffic of an IoT binary in a sandbox:\n",
    },
    "none": {"static": "", "net": ""},
}
# Partner text for benign binaries in no-pcap mode C.
NULL_NET_TEXT = "no network traffic"

ATTN_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
ALL_LINEAR_TARGETS = ATTN_TARGETS + ["gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------- data contract
def load_jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def binary_key(r):
    """The pairing/split unit: the binary hash (sha256, else md5)."""
    return r.get("sha256") or r["md5"]


def git_hash(path=None):
    """Git commit of the code: git, else $FEAS_GIT, else a GIT_COMMIT file at the code root."""
    root = path or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        h = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=10).stdout.strip()
        if re.fullmatch(r"[0-9a-f]{40}", h):  # GPU-server copy without .git: git may print "HEAD"
            dirty = subprocess.run(["git", "-C", root, "status", "--porcelain"], capture_output=True,
                                   text=True, timeout=10).stdout.strip()
            return h + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    if os.environ.get("FEAS_GIT"):
        return os.environ["FEAS_GIT"]
    p = os.path.join(root, "GIT_COMMIT")
    if os.path.exists(p):
        return open(p).read().strip()
    return "unknown"


def seed_all(seed):
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def new_run_dir(runs_dir, name):
    """runs/<YYYY-MM-DD-HHMM>-<name>/; never reuses an existing dir (adds -2, -3, ...)."""
    import time
    base = os.path.join(runs_dir, time.strftime("%Y-%m-%d-%H%M") + "-" + name)
    d, k = base, 1
    while True:
        try:
            os.makedirs(d)
            return d
        except FileExistsError:
            k += 1
            d = f"{base}-{k}"


def write_split(rows, path):
    """split.json: {split: sorted binary hashes}, from the JSONL split field."""
    sp = {}
    for r in rows:
        sp.setdefault(r["split"], set()).add(binary_key(r))
    with open(path, "w") as f:
        json.dump({k: sorted(v) for k, v in sorted(sp.items())}, f)


META_FIELDS = ("id", "md5", "sha256", "corpus", "split", "arch", "family", "weak_family", "campaign",
               "run_id", "upx", "active", "source")


def write_meta(rows, path):
    """meta.jsonl: the rows without texts (+ has_net), so evaluate.py needs only the run dir."""
    with open(path, "w") as f:
        for r in rows:
            m = {k: r.get(k) for k in META_FIELDS}
            m["has_net"] = r.get("net_text") is not None
            f.write(json.dumps(m) + "\n")


def static_units(rows):
    """Unique binaries in file order: list of (key, row of the first occurrence)."""
    seen, out = set(), []
    for r in rows:
        k = binary_key(r)
        if k not in seen:
            seen.add(k)
            out.append((k, r))
    return out


def net_units(rows):
    """Rows with a network view (one per run): list of (row id, row)."""
    return [(r["id"], r) for r in rows if r.get("net_text") is not None]


# ---------------------------------------------------------------- tokenizer / model
def load_tokenizer(name=MODEL, revision=REVISION):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(name=MODEL, revision=REVISION, fp32=False, device=None):
    import torch
    from transformers import AutoModel
    m = AutoModel.from_pretrained(name, revision=revision, torch_dtype=torch.float32 if fp32 else torch.float16,
                                  attn_implementation="sdpa")
    m.config.use_cache = False
    if device is not None:
        m.to(device)
    return m


def tokenize(tok, texts, max_len, append_eos=False):
    """Token ids per text (prefix already in the text), truncated to max_len (right side cut)."""
    enc = tok(texts, add_special_tokens=True, truncation=True, max_length=max_len, padding=False)["input_ids"]
    if not append_eos:
        return enc
    eos = tok.eos_token_id
    return [ids if ids and ids[-1] == eos else ids[: max_len - 1] + [eos] for ids in enc]


def collate(ids_list, pad_id, device=None):
    """Left padding: the last position is the last real token of every row."""
    import torch
    n = max(len(x) for x in ids_list)
    ids = torch.full((len(ids_list), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(ids_list), n), dtype=torch.long)
    for i, x in enumerate(ids_list):
        ids[i, n - len(x):] = torch.tensor(x, dtype=torch.long)
        mask[i, n - len(x):] = 1
    if device is not None:
        ids, mask = ids.to(device), mask.to(device)
    return ids, mask


def pool(model, ids, mask, how="last"):
    """Pooled hidden state in fp32 (not normalized). last: last token (left padding); mean: masked mean."""
    h = model(input_ids=ids, attention_mask=mask).last_hidden_state
    if how == "mean":
        m = mask.unsqueeze(-1).to(h.dtype)
        return ((h * m).sum(1).float() / m.sum(1).float().clamp(min=1.0))
    return h[:, -1].float()


def length_batches(lengths, max_tokens, max_bs):
    """Index batches sorted by length (longest first); each batch has <= max_tokens padded tokens."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out, cur = [], []
    for i in order:
        if cur and ((len(cur) + 1) * lengths[cur[0]] > max_tokens or len(cur) >= max_bs):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def embed_ids(model, tok, ids_list, device, pool_how="last", max_tokens=16384, max_bs=64, fp16=True,
              head=None):
    """No-grad pooled embeddings for token id lists; returns fp32 numpy [n, d] in input order.
    Output: L2-normalized pooled vector; with head: normalize(head(normalized pooled vector))."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    if not ids_list:
        return np.zeros((0, HIDDEN), dtype=np.float32)
    out = [None] * len(ids_list)
    was = model.training
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
        for b in length_batches([len(x) for x in ids_list], max_tokens, max_bs):
            ids, mask = collate([ids_list[i] for i in b], tok.pad_token_id, device)
            z = F.normalize(pool(model, ids, mask, pool_how), dim=-1)
            if head is not None:
                z = F.normalize(head(z), dim=-1)
            z = z.float().cpu().numpy()
            for j, i in enumerate(b):
                out[i] = z[j]
    if was:
        model.train()
    return np.stack(out).astype(np.float32)


def view_texts(units, view, prefix_set):
    """Prefixed texts for (key, row) units of one view."""
    pre = PREFIXES[prefix_set][view]
    col = "static_text" if view == "static" else "net_text"
    return [pre + (r[col] or "") for _, r in units]


def embed_views(model, tok, rows, device, prefix_set, pool_how, max_static, max_net, append_eos=False,
                head=None, set_view=None, max_tokens=16384, views=("static", "net")):
    """Embeddings of all binaries (static view) and all runs (network view) in rows.
    set_view(view): optional hook (per-view LoRA adapters). views: subset of ("static", "net").
    Returns dict of arrays and id lists."""
    out = {}
    for view, units, max_len in (("static", static_units(rows), max_static), ("net", net_units(rows), max_net)):
        if view not in views:
            continue
        if set_view is not None:
            set_view(view)
        ids = tokenize(tok, view_texts(units, view, prefix_set), max_len, append_eos)
        out[f"emb_{view}"] = embed_ids(model, tok, ids, device, pool_how, max_tokens=max_tokens, head=head)
        out[f"ids_{view}"] = [k for k, _ in units]
        out[f"ntok_{view}"] = [len(x) for x in ids]
    return out


def save_views(run_dir, E, views=("static", "net")):
    import numpy as np
    for view in views:
        np.save(os.path.join(run_dir, f"emb_{view}.npy"), E[f"emb_{view}"])
        with open(os.path.join(run_dir, f"ids_{view}.json"), "w") as f:
            json.dump(E[f"ids_{view}"], f)
        with open(os.path.join(run_dir, f"ntok_{view}.json"), "w") as f:
            json.dump(E[f"ntok_{view}"], f)


class Tee:
    """print() to stdout and to <run>/log.txt."""

    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, *x):
        import time
        line = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def download():
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    from huggingface_hub import snapshot_download
    p = snapshot_download(MODEL, revision=REVISION)
    print(p)


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
    else:
        print(__doc__)
