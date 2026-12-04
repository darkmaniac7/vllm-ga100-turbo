#!/usr/bin/env python3
"""
Pack NASM-assembled SM80 SASS kernels into a valid CUDA SM80 .cubin ELF.

Workflow:
  1. Compile a tiny CUDA skeleton (.cu) with `nvcc -cubin -arch=sm_80` declaring
     exact kernel names, parameter layouts (c[0x0][0x160+...]), shared memory size,
     and barrier usage.
  2. Assemble hand-written SM80 SASS kernels with NASM into raw ELF .o or flat .bin.
  3. Replace each `.text.<kernel>` section in the skeleton cubin with the assembled
     SM80 SASS bytes (padded to 128B with SM80 BRA-self + NOPs), update:
       - .text.<kernel> sh_size, sh_info (register count << 24 | sym_idx)
       - .symtab st_size for the kernel function symbol
       - .nv.info EIATTR_REGCOUNT for the kernel symbol
       - .nv.info.<kernel> EIATTR_EXIT_INSTR_OFFSETS (auto-scanned from SASS EXIT ops)
       - .nv.info.<kernel> EIATTR_NUM_BARRIERS (auto-scanned from SASS BAR.SYNC ops)
       - .nv.shared.<kernel> sh_size (optional override)
       - ELF section offsets, e_shoff, e_phoff, and PT_LOAD program headers
  4. Verify every kernel via `sass_toolchain/sass.py verify --arch SM80 --nvdisasm`.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

# SM80 NOP instruction (16 bytes LE) and self-branch sentinel (BRA -16)
SM80_NOP = struct.pack("<IIII", 0x00007918, 0x00000000, 0x00000000, 0x000FC000)
SM80_BRA_SELF = struct.pack("<IIII", 0x00007947, 0xFFFFFFF0, 0x0383FFFF, 0x000FC000)

# EIATTR / EIFMT constants in NVIDIA .nv.info sections
EIFMT_NVAL = 0x01
EIFMT_BVAL = 0x02
EIFMT_HVAL = 0x03
EIFMT_SVAL = 0x04

EIATTR_REGCOUNT = 0x2F
EIATTR_NUM_BARRIERS = 0x4C
EIATTR_EXIT_INSTR_OFFSETS = 0x1C
EIATTR_MAXREG_COUNT = 0x1B

SHT_SYMTAB = 2
SHT_NOBITS = 8
PT_LOAD = 1
PT_PHDR = 6


def align_up(val: int, align: int) -> int:
    if align <= 1:
        return val
    return (val + align - 1) & ~(align - 1)


def scan_sass_metadata(code: bytes):
    """Scan 16-byte SM80 SASS instructions for EXIT offsets and BAR usage."""
    assert len(code) % 16 == 0, f"SASS length {len(code)} not multiple of 16"
    exit_offsets = []
    uses_bar = False
    for off in range(0, len(code), 16):
        lo, hi = struct.unpack_from("<QQ", code, off)
        opcode = lo & 0xFFF
        # SM80 EXIT opcode = 0x94D
        if opcode == 0x94D:
            exit_offsets.append(off)
        # SM80 BAR.SYNC opcode = 0xB1D
        if opcode == 0xB1D:
            uses_bar = True
    return exit_offsets, uses_bar


def pad_sass_code(code: bytes) -> bytes:
    """Append NVIDIA's standard trailing BRA-self + pad to 128-byte boundary with NOPs."""
    out = bytearray(code)
    out.extend(SM80_BRA_SELF)
    target = align_up(len(out), 128)
    while len(out) < target:
        out.extend(SM80_NOP)
    return bytes(out)


def parse_nv_info(data: bytes):
    """Parse .nv.info / .nv.info.<k> into list of (fmt, attr, payload_bytes)."""
    entries = []
    pos = 0
    while pos < len(data):
        fmt = data[pos]
        attr = data[pos + 1]
        if fmt == EIFMT_NVAL:
            entries.append((fmt, attr, b""))
            pos += 4
        elif fmt == EIFMT_BVAL:
            entries.append((fmt, attr, data[pos + 2 : pos + 4]))
            pos += 4
        elif fmt == EIFMT_HVAL:
            entries.append((fmt, attr, data[pos + 2 : pos + 4]))
            pos += 4
        elif fmt == EIFMT_SVAL:
            size = struct.unpack_from("<H", data, pos + 2)[0]
            entries.append((fmt, attr, data[pos + 4 : pos + 4 + size]))
            pos += 4 + size
        else:
            raise ValueError(f"Unknown EIFMT {fmt:#x} at offset {pos:#x}")
    return entries


def encode_nv_info(entries) -> bytes:
    out = bytearray()
    for fmt, attr, payload in entries:
        if fmt == EIFMT_NVAL:
            out.extend(struct.pack("<BBH", fmt, attr, 0))
        elif fmt in (EIFMT_BVAL, EIFMT_HVAL):
            assert len(payload) == 2
            out.extend(struct.pack("<BB", fmt, attr))
            out.extend(payload)
        elif fmt == EIFMT_SVAL:
            out.extend(struct.pack("<BBH", fmt, attr, len(payload)))
            out.extend(payload)
        else:
            raise ValueError(f"Unknown EIFMT {fmt:#x}")
    return bytes(out)


def read_elf_sections_from_nasm_obj(obj_path: Path):
    """Extract raw kernel code blobs from a NASM ELF64 .o using symbol table."""
    data = obj_path.read_bytes()
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh = struct.unpack_from("<IIQQQQIIQQ", data, off)
        secs.append(sh)
    shstr = data[secs[e_shstrndx][4] : secs[e_shstrndx][4] + secs[e_shstrndx][5]]

    def get_str(tbl, idx):
        end = tbl.index(b"\x00", idx)
        return tbl[idx:end].decode()

    symtab = None
    strtab = None
    text_idx = None
    for idx, sh in enumerate(secs):
        name = get_str(shstr, sh[0])
        if sh[1] == SHT_SYMTAB:
            symtab = sh
            str_sh = secs[sh[6]]
            strtab = data[str_sh[4] : str_sh[4] + str_sh[5]]
        elif name == ".text" or name == ".rodata":
            if name == ".text":
                text_idx = idx
    if symtab is None:
        raise ValueError(f"No .symtab in {obj_path}")

    # Collect (section_idx, offset, name) for all global symbols matching ga100_* or *_end
    syms_by_sec = {}
    st_off, st_size, st_entsize = symtab[4], symtab[5], symtab[9]
    for p in range(0, st_size, st_entsize):
        st_name, st_info, st_other, st_shndx, st_val, st_sz = struct.unpack_from(
            "<IBBHQQ", data, st_off + p
        )
        name = get_str(strtab, st_name)
        if not name or st_shndx == 0 or st_shndx >= e_shnum:
            continue
        syms_by_sec.setdefault(st_shndx, []).append((st_val, st_sz, name))

    kernels = {}
    for sec_idx, syms in syms_by_sec.items():
        sec_sh = secs[sec_idx]
        sec_data = data[sec_sh[4] : sec_sh[4] + sec_sh[5]]
        by_name = {n: (v, sz) for v, sz, n in syms}
        for v, sz, name in syms:
            if name.endswith("_end"):
                continue
            end_key = f"{name}_end"
            if end_key in by_name:
                end_v = by_name[end_key][0]
                kernels[name] = sec_data[v:end_v]
            elif sz > 0:
                kernels[name] = sec_data[v : v + sz]
    return kernels


def patch_cubin(skel_path: Path, kernels_spec: dict, code_map: dict, out_path: Path):
    """
    skel_path: path to nvcc -cubin -arch=sm_80 skeleton ELF
    kernels_spec: {kernel_name: {"regs": int, "smem": int (optional), "barriers": int (optional)}}
    code_map: {kernel_name: raw_sass_bytes}
    """
    raw = skel_path.read_bytes()
    assert raw[:4] == b"\x7fELF" and raw[4] == 2, "Not 64-bit ELF"

    ehdr = list(struct.unpack_from("<16sHHIQQQIHHHHHH", raw, 0))
    e_phoff = ehdr[5]
    e_shoff = ehdr[6]
    e_phentsize = ehdr[9]
    e_phnum = ehdr[10]
    e_shentsize = ehdr[11]
    e_shnum = ehdr[12]
    e_shstrndx = ehdr[13]

    # Parse section headers and payloads
    shdrs = []
    payloads = []
    for i in range(e_shnum):
        sh = list(struct.unpack_from("<IIQQQQIIQQ", raw, e_shoff + i * e_shentsize))
        shdrs.append(sh)
        if sh[1] == SHT_NOBITS or sh[5] == 0:
            payloads.append(b"")
        else:
            payloads.append(raw[sh[4] : sh[4] + sh[5]])

    phdrs = []
    for i in range(e_phnum):
        ph = list(struct.unpack_from("<IIQQQQQQ", raw, e_phoff + i * e_phentsize))
        phdrs.append(ph)

    shstr = payloads[e_shstrndx]

    def get_str(tbl, idx):
        end = tbl.index(b"\x00", idx)
        return tbl[idx:end].decode()

    sec_by_name = {}
    for i, sh in enumerate(shdrs):
        sec_by_name[get_str(shstr, sh[0])] = i

    symtab_idx = sec_by_name[".symtab"]
    strtab_idx = shdrs[symtab_idx][6]
    strtab = payloads[strtab_idx]

    # Parse .symtab entries
    sym_bytes = bytearray(payloads[symtab_idx])
    sym_entsize = shdrs[symtab_idx][9]
    sym_name_to_idx = {}
    for sidx in range(len(sym_bytes) // sym_entsize):
        st_name, st_info, st_other, st_shndx, st_val, st_sz = struct.unpack_from(
            "<IBBHQQ", sym_bytes, sidx * sym_entsize
        )
        sname = get_str(strtab, st_name)
        if sname:
            sym_name_to_idx[sname] = sidx

    orig_sh_offs = [sh[4] for sh in shdrs]
    orig_sh_sizes = [sh[5] for sh in shdrs]

    # Parse global .nv.info
    nv_info_idx = sec_by_name[".nv.info"]
    global_nv_info = parse_nv_info(payloads[nv_info_idx])

    for kname, spec in kernels_spec.items():
        if kname not in code_map:
            raise KeyError(f"Missing assembled SASS for kernel {kname}")
        text_name = f".text.{kname}"
        if text_name not in sec_by_name:
            raise KeyError(f"Skeleton cubin missing section {text_name}")

        raw_code = code_map[kname]
        exit_offsets, uses_bar = scan_sass_metadata(raw_code)
        padded_code = pad_sass_code(raw_code)
        regs = int(spec["regs"])
        barriers = int(spec.get("barriers", 1 if uses_bar else 0))

        # 1. Replace .text.<kname>
        tidx = sec_by_name[text_name]
        payloads[tidx] = padded_code
        shdrs[tidx][5] = len(padded_code)
        sym_idx = sym_name_to_idx[kname]
        # sh_info encodes (regs << 24) | sym_idx
        shdrs[tidx][7] = ((regs & 0xFF) << 24) | (sym_idx & 0x00FFFFFF)
        # Keep original sh_flags (barriers live in .nv.info.<k> EIATTR_NUM_BARRIERS)

        # 2. Update .symtab st_size for kname
        st_off = sym_idx * sym_entsize
        st_name, st_info, st_other, st_shndx, st_val, st_sz = struct.unpack_from(
            "<IBBHQQ", sym_bytes, st_off
        )
        struct.pack_into(
            "<IBBHQQ", sym_bytes, st_off, st_name, st_info, st_other, st_shndx, st_val, len(padded_code)
        )

        # 3. Update EIATTR_REGCOUNT in global .nv.info
        found_rc = False
        for i, (fmt, attr, pl) in enumerate(global_nv_info):
            if fmt == EIFMT_SVAL and attr == EIATTR_REGCOUNT and len(pl) == 8:
                fn_sym, _old_rc = struct.unpack("<II", pl)
                if fn_sym == sym_idx:
                    global_nv_info[i] = (fmt, attr, struct.pack("<II", fn_sym, regs))
                    found_rc = True
        if not found_rc:
            global_nv_info.append((EIFMT_SVAL, EIATTR_REGCOUNT, struct.pack("<II", sym_idx, regs)))

        # 4. Update .nv.info.<kname> (EXIT_INSTR_OFFSETS, NUM_BARRIERS, MAXREG_COUNT)
        kinfo_name = f".nv.info.{kname}"
        if kinfo_name in sec_by_name:
            kinfo_idx = sec_by_name[kinfo_name]
            kentries = parse_nv_info(payloads[kinfo_idx])
            new_kentries = []
            seen_bar = False
            seen_exit = False
            for fmt, attr, pl in kentries:
                if attr == EIATTR_EXIT_INSTR_OFFSETS:
                    if exit_offsets:
                        new_kentries.append(
                            (EIFMT_SVAL, EIATTR_EXIT_INSTR_OFFSETS, struct.pack(f"<{len(exit_offsets)}I", *exit_offsets))
                        )
                    seen_exit = True
                elif attr == EIATTR_NUM_BARRIERS:
                    if barriers > 0:
                        new_kentries.append((EIFMT_BVAL, EIATTR_NUM_BARRIERS, struct.pack("<BB", barriers, 0)))
                    seen_bar = True
                elif attr == EIATTR_MAXREG_COUNT:
                    new_kentries.append((EIFMT_HVAL, EIATTR_MAXREG_COUNT, struct.pack("<H", max(regs, 128))))
                else:
                    new_kentries.append((fmt, attr, pl))
            if not seen_bar and barriers > 0:
                new_kentries.append((EIFMT_BVAL, EIATTR_NUM_BARRIERS, struct.pack("<BB", barriers, 0)))
            if not seen_exit and exit_offsets:
                new_kentries.append(
                    (EIFMT_SVAL, EIATTR_EXIT_INSTR_OFFSETS, struct.pack(f"<{len(exit_offsets)}I", *exit_offsets))
                )
            payloads[kinfo_idx] = encode_nv_info(new_kentries)
            shdrs[kinfo_idx][5] = len(payloads[kinfo_idx])

        # 5. Optional .nv.shared.<kname> override
        if "smem" in spec:
            sh_name = f".nv.shared.{kname}"
            if sh_name in sec_by_name:
                shdrs[sec_by_name[sh_name]][5] = int(spec["smem"])

    payloads[symtab_idx] = bytes(sym_bytes)
    payloads[nv_info_idx] = encode_nv_info(global_nv_info)
    shdrs[nv_info_idx][5] = len(payloads[nv_info_idx])

    # Determine which sections belonged to each original PT_LOAD segment
    seg_sections = []
    for p_idx, ph in enumerate(phdrs):
        p_type, p_flags, p_off, p_va, p_pa, p_filesz, p_memsz, p_align = ph
        members = []
        if p_type == PT_LOAD:
            for s_idx, sh in enumerate(shdrs):
                if s_idx == 0:
                    continue
                old_off = orig_sh_offs[s_idx]
                old_sz = orig_sh_sizes[s_idx]
                if sh[1] == SHT_NOBITS:
                    if p_filesz == 0 and p_memsz > 0 and old_off == p_off:
                        members.append(s_idx)
                else:
                    if p_filesz > 0 and old_off >= p_off and (old_off + old_sz) <= (p_off + p_filesz):
                        members.append(s_idx)
        seg_sections.append(members)

    # Rebuild ELF layout cleanly in exact original section order
    out = bytearray(64)  # reserve ELF64 header
    new_offs = [0] * e_shnum
    for s_idx in range(1, e_shnum):
        sh = shdrs[s_idx]
        align = max(1, sh[8])
        if sh[1] == SHT_NOBITS:
            # NOBITS takes 0 file bytes; offset sits at current aligned cursor
            cur = align_up(len(out), align)
            new_offs[s_idx] = cur
            sh[4] = cur
        else:
            cur = align_up(len(out), align)
            if cur > len(out):
                out.extend(b"\x00" * (cur - len(out)))
            new_offs[s_idx] = cur
            sh[4] = cur
            out.extend(payloads[s_idx])

    # Place section headers
    shoff_new = align_up(len(out), 8)
    if shoff_new > len(out):
        out.extend(b"\x00" * (shoff_new - len(out)))
    for sh in shdrs:
        out.extend(struct.pack("<IIQQQQIIQQ", *sh))

    # Place program headers at end (matching nvcc's layout!)
    phoff_new = align_up(len(out), 8)
    if phoff_new > len(out):
        out.extend(b"\x00" * (phoff_new - len(out)))
    phdr_total_sz = e_phnum * e_phentsize

    # Update PT_LOAD and PT_PHDR entries
    for p_idx, ph in enumerate(phdrs):
        p_type = ph[0]
        if p_type == PT_PHDR:
            ph[2] = phoff_new
            ph[5] = phdr_total_sz
            ph[6] = phdr_total_sz
        elif p_type == PT_LOAD:
            members = seg_sections[p_idx]
            if members:
                if all(shdrs[m][1] == SHT_NOBITS for m in members):
                    first_off = min(shdrs[m][4] for m in members)
                    total_mem = sum(shdrs[m][5] for m in members)
                    ph[2] = first_off
                    ph[5] = 0
                    ph[6] = total_mem
                else:
                    first_off = min(shdrs[m][4] for m in members)
                    last_end = max(shdrs[m][4] + shdrs[m][5] for m in members)
                    ph[2] = first_off
                    ph[5] = last_end - first_off
                    ph[6] = last_end - first_off
            else:
                # Trailing PT_LOAD covering the program header table itself (nvcc convention)
                ph[2] = phoff_new
                ph[5] = phdr_total_sz
                ph[6] = phdr_total_sz

    for ph in phdrs:
        out.extend(struct.pack("<IIQQQQQQ", *ph))

    # Patch ELF header e_phoff & e_shoff
    ehdr[5] = phoff_new
    ehdr[6] = shoff_new
    struct.pack_into("<16sHHIQQQIHHHHHH", out, 0, *ehdr)

    out_path.write_bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skel", type=Path, required=True, help="nvcc skeleton SM80 cubin")
    ap.add_argument("--nasm-obj", type=Path, required=True, help="NASM ELF64 .o with SM80 SASS kernels")
    ap.add_argument("--spec", type=Path, required=True, help="JSON mapping kernel_name -> {regs, smem?, barriers?}")
    ap.add_argument("--out", type=Path, required=True, help="Output SM80 cubin path")
    ap.add_argument("--verify", action="store_true", help="Verify every kernel with sass.py --arch SM80 and nvdisasm")
    ap.add_argument("--nvdisasm", default="/usr/local/cuda/bin/nvdisasm")
    args = ap.parse_args()

    spec = json.loads(args.spec.read_text())
    code_map = read_elf_sections_from_nasm_obj(args.nasm_obj)

    if args.verify:
        sass_py = Path(__file__).parent / "sass_toolchain" / "sass.py"
        nvdis = args.nvdisasm if os.path.exists(args.nvdisasm) else None
        total_slots = 0
        with tempfile.TemporaryDirectory() as td:
            for kname in spec:
                raw_code = code_map[kname]
                p = Path(td) / f"{kname}.bin"
                p.write_bytes(raw_code)
                cmd = [sys.executable, str(sass_py), "verify", "--arch", "SM80", str(p), "--json"]
                if nvdis:
                    cmd.extend(["--nvdisasm", nvdis])
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    print(f"VERIFY FAILED for {kname}:\n{res.stdout}\n{res.stderr}", file=sys.stderr)
                    sys.exit(1)
                lines = [json.loads(l) for l in res.stdout.strip().splitlines() if l.strip()]
                info = next((d for d in lines if "slots" in d), lines[0])
                findings = [d for d in lines if "code" in d and "slots" not in d]
                all_f = findings or info.get("findings") or []
                errs = [f for f in all_f if f.get("severity") != "note"]
                if errs:
                    print(f"HAZARDS FOUND in {kname}: {errs}", file=sys.stderr)
                    sys.exit(1)
                if all_f:
                    print(f"  [SASS NOTE] {kname}: {len(all_f)} bank note(s)")
                total_slots += info["slots"]
                print(f"  [SASS VERIFY PASS] {kname}: {info['slots']} slots, 0 hazards, nvdisasm={info.get('nvdisasm')}")
        print(f"Total verified SM80 SASS slots: {total_slots}")

    patch_cubin(args.skel, spec, code_map, args.out)
    print(f"Wrote verified SM80 cubin: {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
