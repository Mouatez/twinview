"""Bridge atoms (study): static atoms that link to the network view without C2 identity, and a network
behaviour sequence. Static analysis only: the code reads the ELF bytes and disassembles them; it never runs
a sample. UPX-packed binaries are decompressed with a static `upx -d` (statx.upx_d), as in P1.

Static (one JSON per analysed sha256 in WORK/data/study/bridge/<sha256>.json):
  SB1 syscall profile. Syscall sites are found by byte patterns (x86 `int 0x80`, x86_64 `syscall`, arm
      `svc` (EABI r7 / OABI 0x900000+n, ARM and Thumb), mips `syscall`, ppc `sc`, sh `trapa`, m68k
      `trap #0`). A capstone backward scan of the instructions before the site finds the last write of the
      number register (immediate, or a pc-relative literal on arm/sh). The number maps to the Linux syscall
      name of the ISA (strace 6.12 tables, syscalls.json) and then to a canonical name (stat64 -> stat,
      _newselect -> select, mmap2 -> mmap, rt_sigaction -> sigaction, socketcall subcalls -> socket names).
      Dynamic imports with a syscall-wrapper name (socket, connect, fork, ...) are added to the bag.
      Atoms: SB1.bag (names, count bins), SB1.seq (order-2 sequence of the resolved sites in address order).
  SB2 network constants. Socket wrappers (socket, connect, bind, sendto, setsockopt, listen, recvfrom) come
      from the symbol tables and from the SB1 sites (function start = the nearest direct-call target before
      the site; socketcall ISAs: the subcall immediate before each call of the socketcall wrapper). For each
      direct call of a wrapper, the immediates of the 16 instructions before the call give: well-known ports
      (raw or htons byte-swapped), small constants (AF_*, SOCK_*, IPPROTO_*: 0..20 and 255). Values above
      0xffff are never kept, so no IPv4 address can enter. Atom SB2.net.
  SB3 attack-table shape. Strings after XOR 0x22 (the S3.xor decoding), split at '"': counts and length
      profile, word-like share, category counts (S3 categories); the content is not kept. Atom SB3.shape.
Ghidra (Ghidra subset only): SB4.pcode = P-code op 3-grams inside each function (GhidraAtoms.java
  `pcode_ngrams`, WORK/data/study/ghidra_pc/<sha256>.json; top 300 n-grams, count share bins).
Network: NB1.seq = ordered behaviour events of one run from the kept packets (rows store) and the
  behaviour tags (src/full/behaviour.py): dns, scan-<proto>/<port>, telnet-auth, http-req, c2-syn, c2-est,
  c2-send, c2-recv, flood-<proto>; each event once, in the order of its first packet (first 50 000 kept
  packets), + order-2 bigrams.

    python -I src/full/study/bridge.py tables --strace <strace-6.12 src dir>    # -> src/full/study/syscalls.json
    python -I src/full/study/bridge.py build --jobs 80 [--limit N]             # D-small static units
    python -I src/full/study/bridge.py build --dsmall data/full/units_all.json --pair-unpacked \
        --report logs/bridge_build_full.json                                    # F0: all full-phase units
    python -I src/full/study/bridge.py check [--n 400]                          # resolve rates per ISA/corpus
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import struct
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = P.WORK / "data/study/bridge"
GHIDRA_PC = P.WORK / "data/study/ghidra_pc"
TABLES = HERE / "syscalls.json"

# ---------------------------------------------------------------- syscall tables
STRACE = {"x86": "i386/syscallent.h", "x86_64": "x86_64/syscallent.h", "arm": "arm/syscallent.h",
          "mips": "mips/syscallent-o32.h", "ppc": "powerpc/syscallent.h", "sh": "sh/syscallent.h",
          "m68k": "m68k/syscallent.h"}
RE_ENT = re.compile(r'^\[\s*(?:BASE_NR\s*\+\s*)?(\d+)\s*\]\s*=\s*\{[^}]*"([^"]+)"')


def cmd_tables(a):
    out = {"source": "strace-6.12 src/linux/<arch>/syscallent*.h", "base": {"mips": 4000}, "tables": {}}
    for isa, f in STRACE.items():
        base = 4000 if isa == "mips" else 0
        t = {}
        for ln in open(Path(a.strace) / f):
            m = RE_ENT.match(ln)
            if m:
                t[str(base + int(m.group(1)))] = m.group(2)
        out["tables"][isa] = t
        print(isa, len(t))
    json.dump(out, open(TABLES, "w"), indent=0, sort_keys=True)


SOCKETCALL = {1: "socket", 2: "bind", 3: "connect", 4: "listen", 5: "accept", 6: "getsockname", 7: "getpeername",
              8: "socketpair", 9: "sendto", 10: "recvfrom", 11: "sendto", 12: "recvfrom", 13: "shutdown",
              14: "setsockopt", 15: "getsockopt", 16: "sendmsg", 17: "recvmsg", 18: "accept"}
CANON = {"_newselect": "select", "pselect6": "select", "_llseek": "lseek", "llseek": "lseek", "mmap2": "mmap",
         "old_mmap": "mmap", "waitpid": "wait4", "send": "sendto", "recv": "recvfrom", "ugetrlimit": "getrlimit",
         "umount2": "umount", "oldumount": "umount", "fadvise64_64": "fadvise64", "accept4": "accept",
         "vfork": "fork", "clone": "fork", "sigreturn": "sigreturn", "signal": "sigaction", "uname": "uname",
         "olduname": "uname", "oldolduname": "uname", "readdir": "getdents", "sendfile64": "sendfile",
         "newfstatat": "fstatat", "fstatat64": "fstatat", "execveat": "execve", "dup3": "dup2", "pipe2": "pipe",
         "wait": "wait4", "socket_subcall": "socket"}
RE_SFX = re.compile(r"^(stat|fstat|lstat|fcntl|truncate|ftruncate|getdents|statfs|fstatfs|sendfile)64$")
RE_32 = re.compile(r"^(\w+?)32$")


def canon(n: str) -> str:
    n = n.lstrip("_") if n.startswith("__") else n
    if n.startswith("rt_"):
        n = n[3:]
    m = RE_SFX.match(n)
    if m:
        n = m.group(1)
    m = RE_32.match(n)
    if m and m.group(1) in ("getuid", "geteuid", "getgid", "getegid", "setuid", "setgid", "setreuid", "setregid",
                            "setresuid", "setresgid", "getresuid", "getresgid", "chown", "fchown", "lchown",
                            "getgroups", "setgroups", "setfsuid", "setfsgid"):
        n = m.group(1)
    if n.startswith("old") and n not in CANON:
        n = n[3:]
    return CANON.get(n, n)


_T: dict = {}


def tables():
    if not _T:
        d = json.load(open(TABLES))
        _T.update({isa: {int(k): v for k, v in t.items()} for isa, t in d["tables"].items()})
        _T["_names"] = {canon(v) for t in d["tables"].values() for v in t.values()}
    return _T


# ---------------------------------------------------------------- ELF
def elf_info(d: bytes) -> dict | None:
    """machine, endian, entry, exec segments [(vaddr, off, filesz)], loads, symbols {name: addr},
    undefined function imports (names)."""
    from elftools.elf.elffile import ELFFile
    try:
        e = ELFFile(io.BytesIO(d))
        machine = e.header["e_machine"]
        mach = {"EM_386": 3, "EM_X86_64": 62, "EM_ARM": 40, "EM_MIPS": 8, "EM_PPC": 20, "EM_SH": 42,
                "EM_68K": 4}.get(machine, machine if isinstance(machine, int) else -1)
        little = e.little_endian
        loads, ex = [], []
        for s in e.iter_segments():
            if s["p_type"] == "PT_LOAD":
                loads.append((s["p_vaddr"], s["p_offset"], s["p_filesz"]))
                if s["p_flags"] & 1:
                    ex.append((s["p_vaddr"], s["p_offset"], s["p_filesz"]))
        syms, imports, gp_sym = {}, set(), None
        tabs = [sec for sec in e.iter_sections() if sec["sh_type"] in ("SHT_SYMTAB", "SHT_DYNSYM")]
        if not any(sec["sh_type"] == "SHT_DYNSYM" for sec in tabs):  # no section headers: PT_DYNAMIC symbols
            tabs += [s for s in e.iter_segments() if s["p_type"] == "PT_DYNAMIC"]
        for sec in tabs:
            try:
                for sy in sec.iter_symbols():
                    if sy.name == "_gp" and sy["st_value"]:
                        gp_sym = sy["st_value"]
                    if not sy.name:
                        continue
                    nm = sy.name.split("@")[0]
                    if sy["st_shndx"] == "SHN_UNDEF" and sy["st_info"]["type"] in ("STT_FUNC", "STT_NOTYPE"):
                        imports.add(nm)
                    if sy["st_info"]["type"] != "STT_FUNC":
                        continue
                    if sy["st_value"]:
                        syms.setdefault(nm, sy["st_value"])
            except Exception:  # noqa: BLE001  (broken symbol tables)
                continue
        gp = gp_sym
        if gp is None:
            got = e.get_section_by_name(".got")
            gp = got["sh_addr"] + 0x7FF0 if got is not None else None
        return {"machine": mach, "gp": gp, "little": little, "bits": e.elfclass, "entry": e.header["e_entry"],
                "loads": loads, "exec": ex, "syms": syms, "imports": sorted(imports)}
    except Exception:  # noqa: BLE001
        return elf_raw(d)


def elf_raw(d: bytes) -> dict | None:
    """Fallback for files pyelftools rejects (broken section headers): program headers only, no symbols."""
    from feas.extract_static import raw_header
    try:
        h = raw_header(d)
    except Exception:  # noqa: BLE001
        return None
    loads = [(p["p_vaddr"], p["p_offset"], p["p_filesz"]) for p in h["phs"] if p["p_type"] == "PT_LOAD"]
    ex = [(p["p_vaddr"], p["p_offset"], p["p_filesz"]) for p in h["phs"] if p["p_type"] == "PT_LOAD" and p["p_flags"] & 1]
    return {"machine": h["mnum"], "gp": None, "little": h["little"], "bits": h["bits"], "entry": h["entry"],
            "loads": loads, "exec": ex, "syms": {}, "imports": [], "raw": True}


ISA = {3: "x86", 62: "x86_64", 40: "arm", 8: "mips", 20: "ppc", 42: "sh", 4: "m68k"}
NUMREG = {"x86": {"eax", "ax", "al"}, "x86_64": {"eax", "rax", "ax", "al"}, "arm": {"r7"}, "mips": {"$v0", "$2"},
          "ppc": {"r0"}, "sh": {"r3"}, "m68k": {"d0"}}
SCARG = {"x86": {"ebx", "bx", "bl"}, "arm": {"r0"}, "mips": {"$a0", "$4"}, "ppc": {"r3"}, "sh": {"r4"}, "m68k": {"d1"},
         "x86_64": {"edi", "rdi"}}
DEST_LAST = {"sh", "m68k"}
NOWRITE = ("st", "sw", "sh", "sb", "sd", "cmp", "cmn", "tst", "teq", "test", "push", "b", "j", "svc", "sc", "int",
           "syscall", "trap", "nop", "tw", "mt")


def md_for(isa: str, little: bool, thumb: bool = False):
    import capstone as cs
    end = cs.CS_MODE_LITTLE_ENDIAN if little else cs.CS_MODE_BIG_ENDIAN
    return {"x86": lambda: cs.Cs(cs.CS_ARCH_X86, cs.CS_MODE_32),
            "x86_64": lambda: cs.Cs(cs.CS_ARCH_X86, cs.CS_MODE_64),
            "arm": lambda: cs.Cs(cs.CS_ARCH_ARM, (cs.CS_MODE_THUMB if thumb else cs.CS_MODE_ARM) | end),
            "mips": lambda: cs.Cs(cs.CS_ARCH_MIPS, cs.CS_MODE_MIPS32 | end),
            "ppc": lambda: cs.Cs(cs.CS_ARCH_PPC, cs.CS_MODE_32 | end),
            "sh": lambda: cs.Cs(cs.CS_ARCH_SH, cs.CS_MODE_SH4 | end),
            "m68k": lambda: cs.Cs(cs.CS_ARCH_M68K, cs.CS_MODE_M68K_040 | end)}[isa]()


def split_ops(s: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


RE_INT = re.compile(r"^#?(-?)(?:\$([0-9a-fA-F]+)|(0x[0-9a-fA-F]+)|(\d+))$")


def to_int(t: str):
    m = RE_INT.match(t.strip())
    if not m:
        return None
    v = int(m.group(2), 16) if m.group(2) else int(m.group(3), 16) if m.group(3) else int(m.group(4))
    return -v if m.group(1) else v


class Image:
    def __init__(self, d: bytes, info: dict):
        self.d, self.info = d, info
        self.little = info["little"]

    def read(self, va: int, n: int) -> bytes:
        for vaddr, off, fsz in self.info["loads"]:
            if vaddr <= va < vaddr + fsz:
                o = off + (va - vaddr)
                return self.d[o:o + min(n, vaddr + fsz - va)]
        return b""

    def word(self, va: int, n: int = 4, signed: bool = False):
        b = self.read(va, n)
        if len(b) < n:
            return None
        return int.from_bytes(b, "little" if self.little else "big", signed=signed)


def window(md, img: Image, site: int, nins: int, var: bool, width: int):
    """Instructions before `site` (oldest first). Fixed width: decode [site - nins*width, site).
    Variable width (x86, m68k): the start offset whose decode ends exactly at the site."""
    if not var:
        lo = site - nins * width
        code = img.read(lo, site - lo)
        if len(code) < site - lo:
            return []
        return list(md.disasm(code, lo))
    span = nins * 4
    lo0 = site - span
    code = img.read(lo0, span)
    if len(code) < span:
        return []
    step = 2 if width == 2 else 1
    for k in range(0, 16, step):
        ins = list(md.disasm(code[k:], lo0 + k))
        if ins and ins[-1].address + ins[-1].size == site:
            return ins
    return []


def reg_imm(isa: str, img: Image, ins, regs: set):
    """Walk back; -> (value | None) of the last write to one of regs; 'nowrite' when no write is seen."""
    pending_pop = False
    for x in reversed(ins):
        mn, ops = x.mnemonic, split_ops(x.op_str)
        if not ops:
            continue
        if isa in ("x86", "x86_64"):
            if mn == "pop" and ops[0] in regs:
                pending_pop = True
                continue
            if pending_pop:
                if mn == "push":
                    return to_int(ops[0])
                continue
        dest = ops[-1] if isa in DEST_LAST else ops[0]
        if dest not in regs or mn.startswith(NOWRITE) and not (isa == "mips" and mn in ("sll", "srl", "sra", "sltu",
                                                                                         "slt", "subu", "sub")):
            continue
        src = ops[0] if isa in DEST_LAST else (ops[-1] if len(ops) > 1 else "")
        if isa == "arm":
            if mn.startswith(("mov", "mvn")) and src.startswith("#"):
                v = to_int(src)
                return None if v is None else (~v & 0xFFFFFFFF if mn.startswith("mvn") else v)
            m = re.match(r"\[pc(?:, #(-?0x[0-9a-f]+|-?\d+))?\]", src)
            if mn.startswith("ldr") and m:
                return img.word(x.address + 8 + (int(m.group(1), 0) if m.group(1) else 0))
            return None
        if isa == "mips":
            if mn in ("addiu", "ori", "addi", "li") and (len(ops) == 2 or ops[1] in ("$zero", "$0")):
                return to_int(ops[-1])
            return None
        if isa == "ppc":
            if mn == "li":
                return to_int(ops[-1])
            return None
        if isa == "sh":
            if mn == "mov" and src.startswith("#"):
                return to_int(src)
            if mn in ("mov.w", "mov.l"):
                a = to_int(src)
                if a is not None:
                    return img.word(a, 2 if mn == "mov.w" else 4, signed=mn == "mov.w")
            return None
        if isa == "m68k":
            if mn in ("moveq", "move.l", "move.w") and src.startswith("#"):
                return to_int(src)
            return None
        if isa in ("x86", "x86_64"):
            if mn == "mov":
                return to_int(src)
            if mn == "xor" and len(ops) == 2 and ops[0] == ops[1]:
                return 0
            return None
    return "nowrite"


# ---------------------------------------------------------------- pattern scans
def _words(code: bytes, little: bool, size: int):
    n = len(code) // size
    dt = {2: "u2", 4: "u4"}[size]
    return np.frombuffer(code[: n * size], dtype=("<" if little else ">") + dt)


def syscall_sites(isa: str, img: Image, thumb: bool):
    """[(site va, kind)] kind = 'reg' (number in a register) or ('imm', n) (arm OABI)."""
    out = []
    for vaddr, off, fsz in img.info["exec"]:
        code = img.d[off:off + fsz]
        if isa in ("x86", "x86_64"):
            pat = b"\xcd\x80" if isa == "x86" else b"\x0f\x05"
            i = code.find(pat)
            while i >= 0:
                out.append((vaddr + i, "reg"))
                i = code.find(pat, i + 1)
        elif isa == "arm":
            if thumb:
                h = _words(code, img.little, 2)
                for i in np.where((h & 0xFF00) == 0xDF00)[0]:
                    out.append((vaddr + 2 * int(i), "reg") if (h[i] & 0xFF) == 0 else (vaddr + 2 * int(i), None))
            w = _words(code, img.little, 4)
            for i in np.where((w & 0xFF000000) == 0xEF000000)[0]:
                imm = int(w[i]) & 0xFFFFFF
                out.append((vaddr + 4 * int(i), "reg" if imm == 0 else ("imm", imm - 0x900000) if imm >= 0x900000
                            else None))
        elif isa == "mips":
            w = _words(code, img.little, 4)
            out += [(vaddr + 4 * int(i), "reg") for i in np.where((w & 0xFC00003F) == 0x0C)[0]]
        elif isa == "ppc":
            w = _words(code, img.little, 4)
            out += [(vaddr + 4 * int(i), "reg") for i in np.where(w == 0x44000002)[0]]
        elif isa == "sh":
            h = _words(code, img.little, 2)
            out += [(vaddr + 2 * int(i), "reg") for i in np.where((h & 0xFF00) == 0xC300)[0]]
        elif isa == "m68k":
            h = _words(code, img.little, 2)
            out += [(vaddr + 2 * int(i), "reg") for i in np.where(h == 0x4E40)[0]]
    return [(s, k) for s, k in out if k is not None]


def call_sites(isa: str, img: Image):
    """[(call va, target va)] of direct calls (pattern scan of the exec segments)."""
    out = []
    lo_hi = [(v, v + f) for v, _, f in img.info["exec"]]

    def inside(t):
        return any(a <= t < b for a, b in lo_hi)
    for vaddr, off, fsz in img.info["exec"]:
        code = img.d[off:off + fsz]
        if isa in ("x86", "x86_64"):
            b = np.frombuffer(code, np.uint8)
            for i in np.where(b[:-4] == 0xE8)[0]:
                i = int(i)
                t = vaddr + i + 5 + struct.unpack_from("<i", code, i + 1)[0]
                if inside(t):
                    out.append((vaddr + i, t))
        elif isa == "arm":
            w = _words(code, img.little, 4)
            idx = np.where(((w >> 24) & 0xF) == 0xB)[0]
            for i in idx:
                x = int(w[i])
                if x >> 28 == 0xF:
                    continue
                imm = x & 0xFFFFFF
                imm = imm - (1 << 24) if imm & 0x800000 else imm
                out.append((vaddr + 4 * int(i), vaddr + 4 * int(i) + 8 + imm * 4))
        elif isa == "mips":
            w = _words(code, img.little, 4)
            for i in np.where((w >> 26) == 3)[0]:
                pc = vaddr + 4 * int(i)
                out.append((pc, ((pc + 4) & 0xF0000000) | ((int(w[i]) & 0x3FFFFFF) << 2)))
            # PIC calls: `lw $t9, off($gp)` (GOT slot, gp = .got + 0x7ff0 or _gp) or `lui/addiu $t9` + `jalr $t9`
            gp = img.info.get("gp")
            for i in np.where(w == 0x0320F809)[0]:
                pc = vaddr + 4 * int(i)
                hi = None
                for j in range(int(i) - 1, max(-1, int(i) - 9), -1):
                    x = int(w[j])
                    if (x & 0xFFFF0000) == 0x8F990000 and gp is not None:
                        off = x & 0xFFFF
                        t = img.word(gp + (off - 0x10000 if off & 0x8000 else off))
                        if t is not None:
                            out.append((pc, t))
                        break
                    if (x & 0xFFFF0000) == 0x27390000 and hi is None:
                        lo = x & 0xFFFF
                        hi = lo - 0x10000 if lo & 0x8000 else lo
                    elif (x & 0xFFFF0000) == 0x3C190000 and hi is not None:
                        out.append((pc, ((x & 0xFFFF) << 16) + hi))
                        break
            for i in np.where((w >> 16) == 0x0411)[0]:  # bal
                pc = vaddr + 4 * int(i)
                imm = int(w[i]) & 0xFFFF
                imm = imm - (1 << 16) if imm & 0x8000 else imm
                out.append((pc, pc + 4 + imm * 4))
        elif isa == "ppc":
            w = _words(code, img.little, 4)
            for i in np.where(((w >> 26) == 18) & ((w & 3) == 1))[0]:
                pc = vaddr + 4 * int(i)
                li = int(w[i]) & 0x3FFFFFC
                li = li - (1 << 26) if li & 0x2000000 else li
                out.append((pc, pc + li))
        elif isa == "sh":
            h = _words(code, img.little, 2)
            for i in np.where((h & 0xF000) == 0xB000)[0]:
                pc = vaddr + 2 * int(i)
                d = int(h[i]) & 0xFFF
                d = d - (1 << 12) if d & 0x800 else d
                out.append((pc, pc + 4 + 2 * d))
        elif isa == "m68k":
            h = _words(code, img.little, 2)
            for i in np.where(h == 0x4EB9)[0]:
                pc = vaddr + 2 * int(i)
                t = img.word(pc + 2, 4)
                if t is not None:
                    out.append((pc, t))
            for i in np.where((h & 0xFF00) == 0x6100)[0]:
                pc = vaddr + 2 * int(i)
                lo8 = int(h[i]) & 0xFF
                if lo8 == 0:
                    d = img.word(pc + 2, 2, signed=True)
                elif lo8 == 0xFF:
                    d = img.word(pc + 2, 4, signed=True)
                else:
                    d = lo8 - 256 if lo8 & 0x80 else lo8
                if d is not None:
                    out.append((pc, pc + 2 + d))
    return [(c, t) for c, t in out if inside(t)]


# ---------------------------------------------------------------- SB1 + SB2
NET_CALLS = ("socket", "connect", "bind", "sendto", "setsockopt", "listen", "recvfrom", "send", "recv")
PORTS = {21, 22, 23, 25, 37, 53, 67, 69, 80, 81, 110, 123, 137, 143, 161, 389, 443, 445, 502, 554, 1023, 1433,
         1723, 1900, 2000, 2222, 2323, 3074, 3306, 3389, 3702, 5060, 5222, 5358, 5431, 5555, 6379, 6667, 7547, 8000,
         8001, 8080, 8081, 8088, 8443, 8888, 9000, 9527, 11211, 19058, 20000, 37215, 49152, 52869, 60001}
NWIN = 16
SMALL = set(range(0, 21)) | {255}
RE_IMM = re.compile(r"#?-?(?:\$[0-9a-fA-F]+|0x[0-9a-fA-F]+|\b\d+\b)")


def swap16(v: int) -> int:
    return ((v & 0xFF) << 8) | (v >> 8)


def static_bridge(d: bytes) -> dict:
    info = elf_info(d)
    if info is None:
        return {"status": "noelf"}
    isa = ISA.get(info["machine"])
    if isa is None:
        return {"status": "isa_unsupported", "machine": info["machine"]}
    if isa in ("x86_64",) and info["bits"] != 64:
        isa = "x86"
    T = tables()
    tab = T["arm" if isa == "arm" else isa]
    thumb = isa == "arm" and bool(info["entry"] & 1)
    img = Image(d, info)
    md = md_for(isa, info["little"], thumb)
    var = isa in ("x86", "x86_64", "m68k")
    width = {"arm": 2 if thumb else 4, "sh": 2, "m68k": 2}.get(isa, 4)
    sites = syscall_sites(isa, img, thumb)[:4000]
    res = []  # (site, name or None)
    sc_wrappers = []
    for s, kind in sites:
        if isinstance(kind, tuple):
            n = kind[1]
        else:
            ins = window(md, img, s, 8, var, width)
            n = reg_imm(isa, img, ins, NUMREG[isa]) if ins else None
            if n == "nowrite":
                n = None
        name = tab.get(n) if isinstance(n, int) else None
        if name == "socketcall":
            ins = window(md, img, s, 8, var, width)
            sub = reg_imm(isa, img, ins, SCARG.get(isa, set())) if ins else None
            if isinstance(sub, int) and sub in SOCKETCALL:
                name = SOCKETCALL[sub]
            else:
                sc_wrappers.append(s)
        res.append((s, canon(name) if name else None))
    resolved = [(s, n) for s, n in res if n]
    names = set(T["_names"])
    imports = [canon(x) for x in info["imports"] if canon(x) in names]
    # SB2: wrappers
    calls = call_sites(isa, img)
    targets = np.array(sorted({t for _, t in calls}), dtype=np.int64) if calls else np.zeros(0, np.int64)

    def fn_start(site):
        if not len(targets):
            return None
        k = np.searchsorted(targets, site, side="right") - 1
        return int(targets[k]) if k >= 0 and site - targets[k] <= 512 else None
    wrap = {}
    for nm, addr in info["syms"].items():
        c = canon(nm.lstrip("_"))
        if c in NET_CALLS or nm in ("socketcall", "__socketcall"):
            wrap.setdefault(int(addr) & ~1, "socketcall" if "socketcall" in nm else canon(c))
    for s, n in resolved:
        if n in NET_CALLS:
            f = fn_start(s)
            if f is not None:
                wrap.setdefault(f, n)
    for s in sc_wrappers:
        f = fn_start(s)
        if f is not None:
            wrap.setdefault(f, "socketcall")
    by_t = defaultdict(list)
    for c, t in calls:
        if t in wrap:
            by_t[t].append(c)
    # socketcall ISAs: the subcall immediate before each call of the socketcall wrapper
    for t in [t for t, n in wrap.items() if n == "socketcall"]:
        for c in by_t.get(t, [])[:200]:
            ins = window(md, img, c, 6, var, width)
            sub = None
            for x in reversed(ins):
                for tok in RE_IMM.findall(x.op_str):
                    v = to_int(tok)
                    if v in SOCKETCALL:
                        sub = v
                        break
                if sub:
                    break
            f = fn_start(c)
            if sub and f is not None and f not in wrap:
                wrap[f] = SOCKETCALL[sub]
                by_t[f] = [cc for cc, tt in calls if tt == f]
    net = Counter()
    ncalls = Counter()
    for t, nm in wrap.items():
        if nm == "socketcall":
            continue
        for c in by_t.get(t, [])[:200]:
            ncalls[nm] += 1
            ins = window(md, img, c, NWIN, var, width)
            seen = set()
            for x in ins:
                for tok in RE_IMM.findall(x.op_str):
                    v = to_int(tok)
                    if v is None or v < 0 or v > 0xFFFF:
                        continue
                    if v in PORTS and v > 20:
                        seen.add(f"{nm}:port:{v}")
                    elif swap16(v) in PORTS and swap16(v) != v and v > 255:
                        seen.add(f"{nm}:port:{swap16(v)}")
                    elif v in SMALL:
                        seen.add(f"{nm}:k:{v}")
            net.update(seen)
    return {"status": "ok", "isa": isa, "thumb": thumb, "n_sites": len(sites), "n_resolved": len(resolved),
            "seq": [n for _, n in sorted(resolved)], "imports": sorted(set(imports)),
            "n_calls": len(calls), "wrappers": sorted({f"{n}@{'sym' if a in info['syms'].values() else 'inf'}"
                                                       for a, n in wrap.items()}),
            "net_calls": dict(ncalls), "net": dict(net)}


# ---------------------------------------------------------------- SB3
XOR22 = bytes(b ^ 0x22 for b in range(256))
RE_PR = re.compile(rb"[\x20-\x7e]{4,}")


def sb3_shape(d: bytes) -> dict:
    from feas.extract_static import categorize
    dec = [p.strip() for m in RE_PR.finditer(d.translate(XOR22)) for p in m.group().decode("ascii").split('"')]
    dec = [x for x in dec if len(x) >= 4]
    lens = Counter()
    for x in dec:
        lens[next(b for b in (4, 6, 8, 12, 16, 24, 32, 64, 10 ** 9) if len(x) <= b)] += 1
    wordy = [x for x in dec if sum(c.isalpha() for c in x) >= 0.6 * len(x)]
    cats = Counter(categorize(x) for x in dec)
    return {"n": len(dec), "n_wordy": len(wordy), "len_bins": {str(k): v for k, v in sorted(lens.items())},
            "cats": dict(cats), "max_len": max((len(x) for x in dec), default=0)}


# ---------------------------------------------------------------- atoms
def _cbin(n: int) -> str:
    for b in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        if n <= b:
            return str(b)
    return "many"


def bridge_atoms(bj: dict | None, pc: dict | None = None) -> dict:
    A = {}
    if bj and bj.get("status") == "ok":
        sb1 = bj["sb1"]
        # one key for site and import names, no counts: a dynamic binary (imports only) and a static one (sites)
        # give the same token for the same syscall
        bag = [("SB1", "sys", n) for n in sorted(set(sb1.get("seq") or []) | set(sb1.get("imports") or []))]
        A["SB1.bag"] = bag or [("SB1", "sys", "none")]
        seq = sb1.get("seq", [])
        bi = Counter(f"{a}>{b}" for a, b in zip(seq, seq[1:]) if a != b)
        A["SB1.seq"] = [("SB1", "bi", k) for k, _ in bi.most_common(200)] or [("SB1", "bi", "none")]
        net = bj["sb2"].get("net", {})
        items = [("SB2", "call", f"{n} {_cbin(k)}") for n, k in sorted(bj["sb2"].get("net_calls", {}).items())]
        items += [("SB2", "const", k) for k in sorted(net)]
        A["SB2.net"] = items or [("SB2", "const", "none")]
        s3 = bj["sb3"]
        sh = [("SB3", "n", _cbin(s3["n"])), ("SB3", "wordy", _cbin(s3["n_wordy"])),
              ("SB3", "maxlen", _cbin(s3["max_len"]))]
        sh += [("SB3", "len", f"<={k} {_cbin(v)}") for k, v in s3["len_bins"].items()]
        sh += [("SB3", "cat", f"{k} {_cbin(v)}") for k, v in sorted(s3["cats"].items())]
        A["SB3.shape"] = sh
    if pc and pc.get("pcode_ngrams"):
        ng = pc["pcode_ngrams"]
        tot = max(1, sum(ng.values()))
        A["SB4.pcode"] = [("SB4", "pc3", f"{k} {v / tot:.3f}") for k, v in sorted(ng.items(), key=lambda x: -x[1])][:300]
    return A


# ---------------------------------------------------------------- NB1
NB1_ROWS = 50_000


def nb1_items(rows: list, js: dict) -> list:
    """Ordered behaviour events of one run (kept packets in capture order)."""
    from full.behaviour import tags as btags
    from full.study import pkttext as PT
    t = btags(js)
    scan = set(t["scan_ports"].split())
    c2 = {e.rsplit("/", 1)[0] for e in t["c2_endpoints"].split()}
    ev = []
    sec, cnt, flooded = None, Counter(), False

    def add(e):
        if e not in ev:
            ev.append(e)
    for r in rows[:NB1_ROWS]:
        (tr, remote, rp, _lp), out = PT._flow(r)
        protos = r["frame.protocols"].split(":")
        syn = r.get("tcp.flags.syn") in ("1", "True")
        ack = r.get("tcp.flags.ack") in ("1", "True")
        pay = PT._payload(r)
        has_pay = pay is PT.CUT or bool(pay)
        try:
            s = int(float(r["frame.time_relative"] or 0))
        except ValueError:
            s = 0
        if out and not flooded and t["ddos"]:
            if s != sec:
                sec, cnt = s, Counter()
            cnt[tr + ("/syn" if syn and not ack else "")] += 1
            if sum(cnt.values()) >= 100:
                add(f"flood-{cnt.most_common(1)[0][0]}")
                flooded = True
        if "dns" in protos:
            if out:
                add("dns")
            continue
        key = f"{remote}:{rp}"
        if f"{tr}/{rp}" in scan and out and (syn or tr == "udp"):
            add(f"scan-{tr}/{rp}")
        elif key in c2:
            if out and syn and not ack:
                add("c2-syn")
            elif not out and syn and ack:
                add("c2-est")
            elif has_pay:
                add("c2-send" if out else "c2-recv")
        elif tr == "tcp" and rp in (23, 2323) and out and has_pay:
            add("telnet-auth")
        elif out and has_pay and isinstance(pay, bytes) and pay[:4] in (b"GET ", b"POST", b"HEAD"):
            add("http-req")
    items = [("NB1", "ev", e) for e in ev] or [("NB1", "ev", "none")]
    items += [("NB1", "bi", f"{a}>{b}") for a, b in zip(ev, ev[1:])]
    return items


# ---------------------------------------------------------------- build
_Z: dict = {}


def _read(zname, member):
    if zname not in _Z:
        _Z[zname] = zipfile.ZipFile(P.raw(zname))
    return _Z[zname].read(member)


def analyse(d: bytes, tag: str) -> dict:
    upx = False
    if b"UPX!" in d[:4096] or b"UPX!" in d[-4096:]:
        from full import statx
        u, rc, msg = statx.upx_d(d, "br" + tag[:12])
        if u is not None:
            d, upx = u, True
    t = time.perf_counter()
    sb1 = static_bridge(d)
    out = {"status": sb1.get("status"), "upx_unpacked": upx, "sb1": {k: sb1.get(k) for k in
           ("isa", "thumb", "n_sites", "n_resolved", "seq", "imports")},
           "sb2": {k: sb1.get(k) for k in ("n_calls", "wrappers", "net_calls", "net")}, "sb3": sb3_shape(d)}
    out["ms"] = round(1000 * (time.perf_counter() - t))
    return out


def _job(r):
    dst = OUT / f"{r['sha256']}.json"
    if dst.exists():
        return r["sha256"], "skip"
    try:
        js = analyse(_read(r["zip"], r["member"]), r["sha256"])
    except Exception as exc:  # noqa: BLE001
        js = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
    js.update(corpus=r["corpus"], id=r["id"])
    tmp = f"{dst}.{os.getpid()}.tmp"
    json.dump(js, open(tmp, "w"))
    os.replace(tmp, dst)
    return r["sha256"], js["status"]


def dsmall_rows(dsmall=None, pair_unpacked=False):
    """Static units of the unit set with their zip member. pair_unpacked: an iotmalx_unpacked unit (no member of
    its own) reads the member of its packed pair; analyse() unpacks it with the static upx -d, and the JSON is
    keyed by the unpacked sha256 (the static_index sha256 of the upx -d output)."""
    from full.study import atoms as AT
    want = AT.load_dsmall(dsmall)
    rows = AT.manifest_rows(want)
    if pair_unpacked:
        need = {r["pair"] for r in rows if r["corpus"] == "iotmalx_unpacked" and r["pair"]}
        packed = {r["id"]: r for r in csv.DictReader(open(P.BUILD / "manifest.csv"))
                  if r["corpus"] == "iotmalx_packed" and r["id"] in need}
        for r in rows:
            q = packed.get(r["pair"]) if r["corpus"] == "iotmalx_unpacked" else None
            if q is not None and not r["member"]:
                r["zip"], r["member"], r["via_pair"] = q["zip"], q["member"], True
    sha = AT.static_sha(rows)
    out = {}
    for r in rows:
        k = (r["corpus"], r["id"])
        if k in sha and r["zip"] and r["member"] and (r["corpus"] != "iotmalx_unpacked" or r.get("via_pair")):
            out.setdefault(sha[k], {"sha256": sha[k], "zip": r["zip"], "member": r["member"], "corpus": r["corpus"],
                                    "id": r["id"], "isa": r["isa"], "linkage": r["linkage"]})
    return list(out.values())


def cmd_build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = dsmall_rows(a.dsmall, a.pair_unpacked)
    if a.limit:
        rows = rows[: a.limit]
    t0 = time.time()
    st = Counter()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (_, s) in enumerate(ex.map(_job, rows, chunksize=4)):
            st[s] += 1
            if i % 1000 == 0:
                print(f"{i}/{len(rows)} {time.time() - t0:.0f}s {dict(st)}", flush=True)
    json.dump({"made": time.strftime("%Y-%m-%dT%H:%M:%S"), "n": len(rows), "status": dict(st),
               "seconds": round(time.time() - t0), "git": (P.REPO / "GIT_COMMIT").read_text().strip()
               if (P.REPO / "GIT_COMMIT").exists() else "", "dsmall": str(a.dsmall)},
              open(a.report or OUT / "_build.json", "w"), indent=1)
    print(json.dumps(dict(st)), round(time.time() - t0))


def cmd_check(a):
    """Resolve rates and coverage per (corpus, ISA, linkage) from the built JSON."""
    rows = dsmall_rows(a.dsmall, a.pair_unpacked)
    agg = defaultdict(Counter)
    top = defaultdict(Counter)
    for r in rows:
        f = OUT / f"{r['sha256']}.json"
        if not f.exists():
            continue
        js = json.load(open(f))
        k = (r["corpus"], r["isa"], r["linkage"])
        g = agg[k]
        g["n"] += 1
        g["ok"] += js.get("status") == "ok"
        if js.get("status") != "ok":
            continue
        sb1, sb2 = js["sb1"], js["sb2"]
        g["sites"] += sb1["n_sites"] or 0
        g["resolved"] += sb1["n_resolved"] or 0
        g["has_sb1"] += bool(sb1["seq"] or sb1["imports"])
        g["has_sb2"] += bool(sb2["net"])
        g["upx"] += js.get("upx_unpacked", False)
        top[r["isa"]].update(sb1["seq"])
    w = csv.writer(sys.stdout, delimiter="\t")
    w.writerow(["corpus", "isa", "linkage", "n", "ok", "upx", "sites", "resolved_share", "has_sb1", "has_sb2"])
    for k in sorted(agg):
        g = agg[k]
        w.writerow(list(k) + [g["n"], g["ok"], g["upx"], g["sites"], round(g["resolved"] / max(1, g["sites"]), 2),
                              g["has_sb1"], g["has_sb2"]])
    for isa, c in sorted(top.items()):
        print(isa, c.most_common(12))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tables")
    p.add_argument("--strace", required=True)
    for n in ("build", "check"):
        p = sub.add_parser(n)
        p.add_argument("--dsmall", default=None)
        p.add_argument("--jobs", type=int, default=80)
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--pair-unpacked", action="store_true",
                       help="iotmalx_unpacked units: read the packed pair member and unpack it (static upx -d)")
        p.add_argument("--report", default=None, help="build summary JSON (default <bridge dir>/_build.json)")
    a = ap.parse_args()
    {"tables": cmd_tables, "build": cmd_build, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
