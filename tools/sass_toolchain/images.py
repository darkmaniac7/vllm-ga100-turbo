"""Read raw SASS images and the NASM host objects that embed them."""
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import tempfile


@dataclass
class Image:
    path: Path
    data: bytes
    entries: list  # (byte offset within extracted image, kernel name)
    raw: bool


def read_image(path):
    if path.suffix != ".o":
        return Image(path, path.read_bytes(), [(0, path.stem)], True)
    syms = subprocess.check_output(["nm", "-n", "--defined-only", path], text=True)
    defined = [(int(addr, 16), kind, name) for addr, kind, name in
               re.findall(r"^([\da-fA-F]+)\s+(\w)\s+(\S+)$", syms, re.M)]
    ro = {name: addr for addr, kind, name in defined if kind in ("R", "r")}
    entries = sorted((addr, name) for addr, kind, name in defined
                     if kind == "R" and name.startswith("k_"))
    ranges = [("sass_kernels_start", "sass_kernels_end"),
              ("sass_q4k_kernels_start", "sass_q4k_kernels_end"),
              ("sass_begin", "sass_end"), ("sass_hello_kernel", "sass_hello_end")]
    candidates = [(ro[a], ro[b]) for a,b in ranges if a in ro and b in ro]
    if not candidates:
        if entries or any(a in ro or b in ro for a,b in ranges):
            raise ValueError(f"missing SASS image bounds in {path}")
        return None
    start = min(a for a,b in candidates)
    end = max(b for a,b in candidates)
    if "sass_hello_kernel" in ro:
        entries.append((ro["sass_hello_kernel"], "sass_hello_kernel"))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "payload"
        subprocess.run(["objcopy", "-O", "binary", "-j", ".rodata", path, out], check=True)
        data = out.read_bytes()
    if not entries or not 0 <= start < end <= len(data) or entries[0][0] != start:
        raise ValueError(f"inconsistent SASS entry table in {path}")
    for i, (addr, name) in enumerate(entries):
        if addr % 16 or addr >= end or (i and addr == entries[i-1][0]):
            raise ValueError(f"invalid SASS entry {name} at {addr:#x}")
    return Image(path, data[start:end], [(a-start,n) for a,n in entries], False)


def inventory(paths):
    files = set()
    for path in paths:
        if path.is_dir():
            files.update(p for p in path.rglob("*") if p.is_file() and p.suffix in (".o", ".bin"))
        else:
            files.add(path)
    return sorted(files)
