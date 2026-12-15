"""Stage 1: static features of one ELF per JSON file. Static analysis only: bytes are parsed, never run.

Groups (each is an ablation unit; time per group is recorded in `_time_ms`):
  S1 header   ELF class, endian, machine, type, OS/ABI, flags, entry, interp, linkage, stripped, size
  S2 layout   section table (name, type, flags, size, entropy) and program headers (type, flags,
              filesz, memsz, entropy)
  S3 strings  printable ASCII strings (len >= 4) by category: ip, domain, url, user_agent, shell, path,
              credential, other. `decoded` holds the same categories for strings found after XOR 0x22
              (the Mirai string-table key 0xdeadbeef folds to 0x22); only non-"other" hits are kept.
  S4 symbols  function and object symbol names (.symtab/.dynsym), DT_NEEDED, interpreter
  S5 disasm   capstone; with symbols: the entry function + the top-N functions by size; without:
              linear sweep of the entry region. Normalized lines `mnem op,op` with immediates >= 0x100
              written as IMM and addresses as ADDR; plus a mnemonic histogram.
  S6 bytes    entropy, zero/printable/high-byte fractions, windowed-entropy quantiles
  S7 packer   UPX magic, UPX version, $Info marker, scrubbed-UPX heuristic

    python -I src/feas/extract_static.py --manifest data/subset/manifest.csv --bin-root data/bin \
        --out data/features/static --jobs 90
Input layout: <bin-root>/<corpus>/<hash>. Output: <out>/<hash>.json (skips existing files).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import struct
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

# elftools is imported lazily in parse_elf (extract only): the render path (study/atoms) imports this module
# but does not call the extractor, and the GPU python has no pyelftools.

MAX_STR_PER_CAT = 150
MAX_STR_LEN = 160
TOPN_FUNCS = 16
MAX_INSN_FUNC = 160
SWEEP_INSN = 1200

EM = {3: "x86", 62: "x86_64", 40: "arm", 8: "mips", 20: "ppc", 21: "ppc64", 183: "aarch64", 4: "m68k",
      42: "sh", 2: "sparc", 43: "sparcv9"}
OSABI = {0: "sysv", 3: "linux", 9: "freebsd", 97: "arm", 255: "standalone"}

# ---------- S3 string categories ----------
RE_ASCII = re.compile(rb"[\x20-\x7e\t]{4,}")
RE_IP = re.compile(r"(?<![\d.])((?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3})(?::\d{1,5})?(?![\d.])")
RE_URL = re.compile(r"(?i)\b(?:https?|ftp|tftp)://[^\s\"'<>]{3,}")
TLDS = ("com net org info biz ru cn xyz top pw cc tk ml ga cf gq io me us uk de nl fr su ws club online site "
        "space tech live host fun icu win bid party vip pro name mobi in jp kr br it pl ua cz eu ir tw hk sg "
        "vn id th my ph au ca mx ar co es se no fi dk ch at be pt gr ro hu bg lt lv ee sk si hr rs to gg "
        "ly la st nu sh ac lol ninja zone work link click download stream today network services cloud "
        "gov edu mil int arpa local lan duckdns ddns dyndns").split()
RE_DOMAIN = re.compile(r"(?i)\b((?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:" + "|".join(TLDS) + r"))\b")
RE_UA = re.compile(r"(?i)(mozilla/\d|user-agent|wget/|curl/|python-requests|opera/|applewebkit|msie \d)")
SHELL_WORDS = ("busybox", "wget ", "curl ", "tftp ", "chmod ", "/bin/sh", "/bin/bash", "rm -rf", "cd /tmp",
               "echo ", "killall", "kill -9", "pkill", "iptables", "crontab", "nohup", "> /dev/null", "2>&1",
               "sh -c", "cat /proc", "/dev/watchdog", "ulimit", "nc ", "telnetd", "dropbear", "ftpget", "enable",
               "system", "shell", "sh\x00", "exec ")
RE_PATH = re.compile(r"(?:^|\s)(/(?:[\w.+-]+/)*[\w.+-]+/?)")
CREDS = set("""admin root 1234 12345 123456 1234567 12345678 password pass default support user guest service
supervisor administrator 888888 666666 54321 xc3511 vizxv anko 7ujmko0admin 7ujmko0vizxv zlxx. zlxx juantech
klv123 klv1234 hi3518 jvbzd system meinsm smcadmin ubnt realtek 00000000 1111 11111 111111 1111111 tech
xmhdipc dreambox hunt5759 fucker ikwb oelinux123 grouter telnet changeme 4321 qwerty letmein toor alpine
cat1029 vstarcam2015 20080826 hg2x0 synnet t0talc0ntr0l4! zte e8ehome e8telnet telecomadmin nmgx_wapia
uClinux mother daemon bin""".lower().split())
# Mirai default-credential table entries are short tokens; a credential hit needs an exact table match.


def ent(b: bytes) -> float:
    if not b:
        return 0.0
    n = len(b)
    return round(-sum(v / n * math.log2(v / n) for v in Counter(b).values()), 3)


def categorize(s: str) -> str:
    low = s.lower()
    if RE_URL.search(s):
        return "url"
    if RE_UA.search(s):
        return "user_agent"
    if RE_IP.search(s):
        return "ip"
    if any(w in low for w in SHELL_WORDS) and (" " in s or s.startswith("/")):
        return "shell"
    if RE_DOMAIN.fullmatch(s.strip()) or (RE_DOMAIN.search(s) and len(s) < 64 and " " not in s.strip()):
        return "domain"
    if low.strip() in CREDS:
        return "credential"
    if RE_PATH.match(s) and s.count("/") >= 2:
        return "path"
    return "other"


def strings_of(d: bytes) -> list[str]:
    out = []
    for m in RE_ASCII.finditer(d):
        s = m.group().decode("ascii", "replace").strip()
        if len(s) >= 4:
            out.append(s[:MAX_STR_LEN])
    return out


def bucket_strings(strs, keep_other=True) -> dict:
    cats: dict[str, list] = {k: [] for k in ("ip", "domain", "url", "user_agent", "shell", "path", "credential",
                                             "other")}
    seen = set()
    n = Counter()
    for s in strs:
        if s in seen:
            continue
        seen.add(s)
        c = categorize(s)
        n[c] += 1
        if c == "other" and not keep_other:
            continue
        if len(cats[c]) < MAX_STR_PER_CAT:
            cats[c].append(s)
    if not keep_other:
        cats.pop("other")
    return {"cats": cats, "counts": dict(n)}


XOR22 = bytes(b ^ 0x22 for b in range(256))


def creds_short(strs) -> list[str]:
    """Credential tokens are often 3-char strings; scan the raw list (len >= 4 already) plus exact table."""
    return [s for s in strs if s.lower() in CREDS]


# ---------- S5 disassembly ----------
def cs_for(machine: int, bits: int, little: bool, entry: int):
    import capstone as cs
    end = cs.CS_MODE_LITTLE_ENDIAN if little else cs.CS_MODE_BIG_ENDIAN
    if machine == 3:
        return cs.Cs(cs.CS_ARCH_X86, cs.CS_MODE_32)
    if machine == 62:
        return cs.Cs(cs.CS_ARCH_X86, cs.CS_MODE_64)
    if machine == 40:
        return cs.Cs(cs.CS_ARCH_ARM, (cs.CS_MODE_THUMB if entry & 1 else cs.CS_MODE_ARM) | end)
    if machine == 183:
        return cs.Cs(cs.CS_ARCH_ARM64, cs.CS_MODE_ARM | end)
    if machine == 8:
        return cs.Cs(cs.CS_ARCH_MIPS, (cs.CS_MODE_MIPS64 if bits == 64 else cs.CS_MODE_MIPS32) | end)
    if machine in (20, 21):
        return cs.Cs(cs.CS_ARCH_PPC, (cs.CS_MODE_64 if machine == 21 else cs.CS_MODE_32) | end)
    if machine == 4:
        return cs.Cs(cs.CS_ARCH_M68K, cs.CS_MODE_M68K_040 | end)
    if machine == 2:
        return cs.Cs(cs.CS_ARCH_SPARC, end)
    return None


RE_HEX = re.compile(r"(?<![\w$])-?0x[0-9a-fA-F]+|(?<![\w$.])-?\d{3,}(?![\w.])")


def norm_ops(ops: str) -> str:
    def rep(m):
        t = m.group()
        try:
            v = int(t, 16) if "0x" in t.lower() else int(t)
        except ValueError:
            return "IMM"
        if abs(v) < 0x100:
            return t
        return "ADDR" if abs(v) >= 0x8000 else "IMM"
    return RE_HEX.sub(rep, ops.replace("#", "")).replace(" ", "")


def vaddr_reader(loads, d):
    def read(va, n):
        for vaddr, off, fsz in loads:
            if vaddr <= va < vaddr + fsz:
                o = off + (va - vaddr)
                return d[o:o + min(n, vaddr + fsz - va)]
        return b""
    return read


def disasm(md, code: bytes, va: int, limit: int):
    lines, mn = [], Counter()
    for i, ins in enumerate(md.disasm(code, va)):
        if i >= limit:
            break
        lines.append(f"{ins.mnemonic} {norm_ops(ins.op_str)}".strip())
        mn[ins.mnemonic] += 1
    return lines, mn


PT_NAME = {0: "PT_NULL", 1: "PT_LOAD", 2: "PT_DYNAMIC", 3: "PT_INTERP", 4: "PT_NOTE", 6: "PT_PHDR", 7: "PT_TLS",
           0x6474e551: "PT_GNU_STACK", 0x6474e552: "PT_GNU_RELRO", 0x6474e550: "PT_GNU_EH_FRAME"}


def raw_header(d: bytes) -> dict:
    """Minimal ELF header + program header parse (for files pyelftools rejects)."""
    if d[:4] != b"\x7fELF":
        raise ValueError("no ELF magic")
    bits = 64 if d[4] == 2 else 32
    little = d[5] != 2
    e = "<" if little else ">"
    etype, mnum = struct.unpack(e + "HH", d[16:20])
    if bits == 32:
        entry, phoff = struct.unpack(e + "II", d[24:32])
        phentsize, phnum = struct.unpack(e + "HH", d[42:46])
        fmt, keys = e + "8I", ("p_type", "p_offset", "p_vaddr", "p_paddr", "p_filesz", "p_memsz", "p_flags", "p_align")
    else:
        entry, phoff = struct.unpack(e + "QQ", d[24:40])
        phentsize, phnum = struct.unpack(e + "HH", d[54:58])
        fmt, keys = e + "IIQQQQQQ", ("p_type", "p_flags", "p_offset", "p_vaddr", "p_paddr", "p_filesz", "p_memsz",
                                     "p_align")
    phs = []
    size = struct.calcsize(fmt)
    for i in range(min(phnum, 64)):
        o = phoff + i * phentsize
        if o + size > len(d):
            break
        p = dict(zip(keys, struct.unpack(fmt, d[o:o + size])))
        p["p_type"] = PT_NAME.get(p["p_type"], hex(p["p_type"]))
        phs.append(p)
    return {"bits": bits, "little": little, "mnum": mnum, "etype": etype, "entry": entry, "phs": phs}


# ---------- main ----------
def extract(path: str) -> dict:
    with open(path, "rb") as fh:
        return extract_bytes(fh.read())


def extract_bytes(d: bytes) -> dict:
    """Same as extract(), for bytes already in memory (for example a zip member)."""
    T: dict[str, float] = {}
    out: dict = {"size": len(d)}
    errs = {}

    def timed(name, fn):
        t = time.perf_counter()
        try:
            out[name] = fn()
        except Exception as exc:  # noqa: BLE001  (malformed ELF: keep the other groups)
            out[name] = None
            errs[name] = f"{type(exc).__name__}: {exc}"[:160]
        T[name] = round((time.perf_counter() - t) * 1000, 2)

    elf = {}

    def s1():
        from elftools.elf.elffile import ELFFile
        f = ELFFile(io.BytesIO(d))
        elf["f"] = f
        h = f.header
        mach = f["e_machine"]
        mnum = {"EM_386": 3, "EM_X86_64": 62, "EM_ARM": 40, "EM_MIPS": 8, "EM_PPC": 20, "EM_PPC64": 21,
                "EM_AARCH64": 183, "EM_68K": 4, "EM_SH": 42, "EM_SPARC": 2}.get(mach, -1)
        elf.update(mnum=mnum, bits=f.elfclass, little=f.little_endian, entry=h["e_entry"])
        phs, interp = [], ""
        for seg in f.iter_segments():
            phs.append(seg)
            if seg["p_type"] == "PT_INTERP":
                try:
                    interp = seg.get_interp_name()
                except Exception:  # noqa: BLE001
                    interp = "?"
        elf["phs"] = phs
        try:  # sstripped / UPX files often keep e_shnum but lose the table: treat as "no sections"
            nsec = sum(1 for _ in f.iter_sections()) if f.num_sections() else 0
        except Exception:  # noqa: BLE001
            nsec = 0
        elf["nsec"] = nsec
        has_symtab = False
        if nsec:
            try:
                has_symtab = f.get_section_by_name(".symtab") is not None
            except Exception:  # noqa: BLE001
                pass
        dyn = any(p["p_type"] == "PT_DYNAMIC" for p in phs)
        return {"class": f"ELF{f.elfclass}", "endian": "little" if f.little_endian else "big",
                "machine": EM.get(mnum, mach), "type": h["e_type"], "osabi": h["e_ident"]["EI_OSABI"],
                "flags": hex(h["e_flags"]), "entry": hex(h["e_entry"]), "n_phdr": h["e_phnum"],
                "n_shdr": h["e_shnum"], "interp": interp, "linkage": "dynamic" if (interp or dyn) else "static",
                "stripped": not has_symtab, "has_shdr": bool(nsec), "size": len(d)}

    def s2():
        f = elf.get("f")
        secs = []
        if elf.get("nsec") and f is not None:
            for s in f.iter_sections():
                if not s.name and s["sh_type"] == "SHT_NULL":
                    continue
                sz = s["sh_size"]
                body = d[s["sh_offset"]:s["sh_offset"] + sz] if s["sh_type"] != "SHT_NOBITS" else b""
                fl = s["sh_flags"]
                secs.append({"name": s.name[:32], "type": str(s["sh_type"]).replace("SHT_", ""),
                             "flags": ("A" if fl & 2 else "") + ("W" if fl & 1 else "") + ("X" if fl & 4 else ""),
                             "size": sz, "entropy": ent(body)})
                if len(secs) >= 64:
                    break
        segs = []
        for p in elf["phs"][:32]:
            fl = p["p_flags"]
            body = d[p["p_offset"]:p["p_offset"] + p["p_filesz"]]
            segs.append({"type": str(p["p_type"]).replace("PT_", ""),
                         "flags": ("R" if fl & 4 else "") + ("W" if fl & 2 else "") + ("X" if fl & 1 else ""),
                         "filesz": p["p_filesz"], "memsz": p["p_memsz"], "entropy": ent(body)})
        return {"sections": secs, "segments": segs}

    def s3():
        strs = strings_of(d)
        r = bucket_strings(strs)
        r["n_strings"] = len(strs)
        # 0x00 XOR 0x22 = '"': split on it, so each decoded table entry is one string
        dec = [p.strip() for x in strings_of(d.translate(XOR22)) for p in x.split('"')]
        dec = [x for x in dec if len(x) >= 4]
        r["decoded"] = bucket_strings(dec, keep_other=False)
        return r

    def s4():
        f = elf.get("f")
        funcs, objs, needed = [], [], []
        if elf.get("nsec") and f is not None:
            for sec in f.iter_sections():
                try:  # truncated tables: keep the symbols read before the error
                    if sec["sh_type"] in ("SHT_SYMTAB", "SHT_DYNSYM"):
                        for sym in sec.iter_symbols():
                            nm = sym.name
                            if not nm:
                                continue
                            t = sym["st_info"]["type"]
                            if t == "STT_FUNC":
                                funcs.append((sym["st_size"], nm, sym["st_value"]))
                            elif t == "STT_OBJECT":
                                objs.append(nm)
                    elif sec["sh_type"] == "SHT_DYNAMIC":
                        for tag in sec.iter_tags():
                            if tag.entry.d_tag == "DT_NEEDED":
                                needed.append(tag.needed)
                except Exception:  # noqa: BLE001
                    elf["s4_partial"] = True
        seen, fl = set(), []
        for sz, nm, va in sorted(funcs, key=lambda x: -x[0]):
            if nm not in seen:
                seen.add(nm)
                fl.append([nm, sz, va])
        elf["funcs"] = fl
        return {"functions": [x[0] for x in fl[:600]], "n_functions": len(fl),
                "objects": sorted(set(objs))[:200], "n_objects": len(set(objs)), "needed": needed,
                "interp": (out.get("S1") or {}).get("interp", "")}

    def s5():
        md = cs_for(elf["mnum"], elf["bits"], elf["little"], elf["entry"])
        if md is None:
            return {"mode": "unsupported", "functions": [], "histogram": {}}
        loads = [(p["p_vaddr"], p["p_offset"], p["p_filesz"]) for p in elf["phs"] if p["p_type"] == "PT_LOAD"]
        read = vaddr_reader(loads, d)
        entry = elf["entry"] & ~1 if elf["mnum"] == 40 else elf["entry"]
        hist, fns = Counter(), []
        funcs = elf.get("funcs") or []
        if funcs:
            ent_fn = next((f for f in funcs if f[2] & ~1 == entry), None)
            pick = ([ent_fn] if ent_fn else []) + [f for f in funcs if f is not ent_fn and f[1] > 0][:TOPN_FUNCS]
            if not ent_fn:
                pick.insert(0, ["_entry", 0, entry])
            for nm, sz, va in pick:
                code = read(va & ~1 if elf["mnum"] == 40 else va, min(sz or 4 * MAX_INSN_FUNC, 4 * MAX_INSN_FUNC * 2))
                lines, mn = disasm(md, code, va, MAX_INSN_FUNC)
                hist.update(mn)
                fns.append({"name": nm, "size": sz, "n_insn": len(lines), "insns": lines})
            mode = "symbols"
        else:
            code = read(entry, SWEEP_INSN * 4)
            lines, mn = disasm(md, code, entry, SWEEP_INSN)
            hist.update(mn)
            fns.append({"name": "_entry_sweep", "size": len(code), "n_insn": len(lines), "insns": lines})
            mode = "sweep"
        return {"mode": mode, "functions": fns, "histogram": dict(hist.most_common(60))}

    def s6():
        n = len(d) or 1
        c = Counter(d)
        w = [ent(d[i:i + 4096]) for i in range(0, len(d), 4096)] or [0.0]
        ws = sorted(w)
        return {"entropy": ent(d), "frac_zero": round(c[0] / n, 4),
                "frac_printable": round(sum(v for k, v in c.items() if 32 <= k < 127) / n, 4),
                "frac_high": round(sum(v for k, v in c.items() if k >= 128) / n, 4),
                "win_entropy_q": [ws[0], ws[len(ws) // 4], ws[len(ws) // 2], ws[3 * len(ws) // 4], ws[-1]],
                "frac_win_gt7": round(sum(x > 7.0 for x in w) / len(w), 4)}

    def s7():
        m = re.search(rb"UPX (\d+\.\d+[\w.]*)", d)
        e = ent(d)
        loads = [p for p in (elf.get("phs") or []) if p["p_type"] == "PT_LOAD"]
        ratio = max((p["p_memsz"] / max(p["p_filesz"], 1) for p in loads), default=0)
        magic = d.count(b"UPX!")
        heur = magic == 0 and e > 7.2 and not elf.get("nsec") and len(loads) <= 3 and ratio > 2
        return {"upx_magic": magic > 0, "upx_magic_count": magic, "upx_version": m.group(1).decode() if m else "",
                "upx_info": b"$Info: This file is packed with the UPX" in d, "packed_heuristic": bool(heur),
                "upx": bool(magic or m or heur), "max_mem_file_ratio": round(ratio, 2)}

    timed("S1", s1)
    if out.get("S1") is None:  # pyelftools failed: raw header + program headers
        t = time.perf_counter()
        try:
            elf.update(raw_header(d))
            out["S1"] = {"class": f"ELF{elf['bits']}", "endian": "little" if elf["little"] else "big",
                         "machine": EM.get(elf["mnum"], str(elf["mnum"])), "type": elf["etype"],
                         "entry": hex(elf["entry"]), "n_phdr": len(elf["phs"]), "linkage": "static",
                         "stripped": True, "has_shdr": False, "size": len(d), "raw_parse": True}
            errs.pop("S1", None)
        except Exception as exc:  # noqa: BLE001
            elf.update(phs=[], mnum=-1, bits=32, little=True, entry=0)
            errs["S1_raw"] = f"{type(exc).__name__}: {exc}"[:160]
        T["S1"] += round((time.perf_counter() - t) * 1000, 2)
        elf.setdefault("nsec", 0)
    timed("S2", s2)
    timed("S3", s3)
    timed("S4", s4)
    timed("S5", s5)
    timed("S6", s6)
    timed("S7", s7)
    out["_time_ms"] = T
    out["_errors"] = errs
    return out


def _job(args):
    h, src, dst = args
    if os.path.exists(dst):
        return h, "skip", 0.0
    t = time.perf_counter()
    try:
        r = {"hash": h, **extract(src)}
    except Exception as exc:  # noqa: BLE001
        r = {"hash": h, "_fatal": f"{type(exc).__name__}: {exc}"[:200]}
    tmp = dst + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(r, fh, separators=(",", ":"))
    os.replace(tmp, dst)
    return h, "fatal" if "_fatal" in r else ("err" if r.get("_errors") else "ok"), time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--bin-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="first N per corpus (smoke test)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(a.manifest)))
    if a.limit:
        per = Counter()
        sel = []
        for r in rows:
            if per[r["corpus"]] < a.limit:
                per[r["corpus"]] += 1
                sel.append(r)
        rows = sel
    jobs = [(r["hash"], os.path.join(a.bin_root, r["corpus"], r["hash"]), os.path.join(a.out, r["hash"] + ".json"))
            for r in rows]
    st = Counter()
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (h, s, dt) in enumerate(ex.map(_job, jobs, chunksize=2)):
            st[s] += 1
            if s == "fatal":
                print("fatal", h, file=sys.stderr)
            if i % 500 == 0:
                print(f"{i}/{len(jobs)} {dict(st)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    print(f"done {len(jobs)} {dict(st)} {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
