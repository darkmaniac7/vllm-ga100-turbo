#!/usr/bin/env python3
"""Assemble, disassemble, or audit native SM86/SM89 instructions on the CPU."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from codec import Control, assemble, encode, instructions
from hazards import audit
from images import inventory, read_image


def differential(image, arch, executable):
    """Use only the schedule from raw bytes; rebuild operands from NVIDIA's text."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "code.bin"
        path.write_bytes(image.data)
        text = subprocess.check_output([executable, "-b", arch, "-hex", path], text=True)
    rows = re.findall(r"/\*([0-9a-f]+)\*/\s*([^;\n]+?)\s*;\s*/\* (0x[0-9a-f]+) \*/"
                      r"\s*/\* (0x[0-9a-f]+) \*/", text, re.I)
    if len(rows)*16 != len(image.data):
        raise ValueError(f"{image.path}: nvdisasm decoded {len(rows)} of {len(image.data)//16} slots")
    for i, (addr, asm, lo, hi) in enumerate(rows):
        pc = 16*i
        word = int.from_bytes(image.data[pc:pc+16], "little")
        if pc != int(addr,16) or word != (int(hi,16) << 64 | int(lo,16)):
            raise ValueError(f"{image.path}+{pc:#x}: nvdisasm address/hex mismatch")
        # nvdisasm also decorates register operands with the schedule's reuse bits.
        derived = encode(asm.replace(".reuse", ""), pc, {}, Control.decode(word), arch)
        if derived != word:
            raise ValueError(f"{image.path}+{pc:#x}: cannot reproduce NVIDIA instruction {asm}")


def verify(image, arch, oracle=None):
    if not image.data:
        raise ValueError(f"{image.path}: empty SASS image")
    ops = list(instructions(image.data, arch=arch))
    source = "\n".join(op.text(arch) for op in ops)
    if assemble(source, arch=arch) != image.data:
        raise ValueError(f"{image.path}: textual round trip lost instruction bits")
    if oracle:
        differential(image, arch, oracle)
    findings = []
    for i, (start, name) in enumerate(image.entries):
        stop = image.entries[i+1][0] if i+1 < len(image.entries) else len(image.data)
        for f in audit(ops[start//16:stop//16], all_entries=image.raw):
            findings.append(dict(kernel=name, **asdict(f)))
    return dict(path=str(image.path), kernels=len(image.entries), slots=len(ops),
                roundtrip_bytes=len(image.data), nvdisasm=bool(oracle),
                counts=dict(Counter(f["code"] for f in findings)), findings=findings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("asm", help="compile .sass source to a raw little-endian image")
    d = sub.add_parser("dis", help="emit reassemblable text")
    v = sub.add_parser("verify", help="audit raw images or directories of NASM objects")
    for sp in (a,d,v):
        sp.add_argument("--arch", choices=["SM80", "SM86", "SM89"], default="SM86", type=str.upper)
    for sp in (a,d):
        sp.add_argument("input", type=Path)
        sp.add_argument("-o", "--output", type=Path, required=sp == a)
    v.add_argument("inputs", type=Path, nargs="+")
    v.add_argument("--nvdisasm", metavar="EXEC", help="also reconstruct every word from NVIDIA's disassembly")
    v.add_argument("--json", action="store_true", help="emit complete findings as JSON lines")
    args = p.parse_args()
    if args.command == "asm":
        args.output.write_bytes(assemble(args.input.read_text(), arch=args.arch))
        return 0
    if args.command == "dis":
        image = read_image(args.input)
        if image is None:
            raise ValueError(f"{args.input}: no embedded SASS")
        output = "".join(i.text(args.arch) + "\n" for i in instructions(image.data, arch=args.arch))
        if args.output:
            args.output.write_text(output)
        else:
            sys.stdout.write(output)
        return 0
    audited = skipped = kernels = slots = errors = warnings = notes = 0
    for path in inventory(args.inputs):
        image = read_image(path)
        if image is None:
            skipped += 1
            continue
        evidence = verify(image, args.arch, args.nvdisasm)
        audited += 1
        kernels += evidence["kernels"]
        slots += evidence["slots"]
        counts = Counter(f["severity"] for f in evidence["findings"])
        errors += counts["error"]
        warnings += counts["warning"]
        notes += counts["note"]
        if args.json:
            print(json.dumps(evidence))
        else:
            print(f"{path}: {evidence['kernels']} entries, {evidence['slots']} instructions"
                  f" | {dict(counts)}")
            # Show a location for each class; --json includes every occurrence.
            seen = set()
            for f in evidence["findings"]:
                if f["code"] not in seen:
                    print(f"  {f['kernel']} at image offset {f['pc']:#x} {f['code']}: {f['detail']}")
                    seen.add(f["code"])
    summary = dict(arch=args.arch, images=audited, host_objects=skipped, kernels=kernels,
                   slots=slots, errors=errors, warnings=warnings, notes=notes)
    print(json.dumps(dict(summary=summary)) if args.json else summary)
    return 2 if not audited else int(errors != 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"sass: {exc}", file=sys.stderr)
        sys.exit(2)
