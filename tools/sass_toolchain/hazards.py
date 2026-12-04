"""Control-flow-aware scoreboard checks and advisory scheduling diagnostics."""
from collections import deque
from dataclasses import dataclass

from isa import FIELDS


@dataclass(frozen=True, order=True)
class Finding:
    pc: int
    severity: str
    code: str
    detail: str


def registers(start, width):
    if start == 255:
        return 0
    return ((1 << width) - 1) << start


@dataclass
class Effects:
    pipe: str
    reads: int
    writes: int
    sources: list
    accumulator: int
    malformed: list


def operands(ins):
    name = ins.form.name
    f = ins.values
    tensor = name.startswith(("HMMA.", "IMMA.", "QMMA."))
    load = name.startswith(("LDG.", "LDS"))
    store = name.startswith(("STG.", "STS"))
    xu = name.startswith(("F2I.", "I2F", "I2IP.", "F2FP.", "POPC"))
    widths = {}
    if tensor:
        widths.update(D=4, A=4, B=2, C=4)
    if name.startswith(("IMAD.WIDE", "LDG.", "STG.")):
        widths["A" if load or store else "D"] = 2
        if not load and not store:
            widths["C"] = 2
    if load or store:
        width = 4 if ".128" in name else 2 if ".64" in name else 1
        if name.startswith("LDSM."):
            width = int(name.split(".")[-1])
        widths["B" if store else "D"] = width
    reads = writes = 0
    sources = []
    malformed = []
    for key, value in f.items():
        kind = FIELDS[key].kind
        if kind == "reg":
            width = widths.get(key, 1)
            if value != 255 and width > 1 and (value % width or value + width > 255):
                malformed.append(f"R{value} is not a valid {width}-register bundle")
            bits = registers(value, width)
            if key == "D":
                writes |= bits
            else:
                reads |= bits
                if value != 255:
                    sources.append((key, value))
        elif kind == "pred" and value != 7:
            if key == "P":
                writes |= 1 << (256 + value)
            else:
                reads |= 1 << (256 + value)
    if ins.guard & 7 != 7:
        reads |= 1 << (256 + (ins.guard & 7))
    if tensor:
        pipe = name.split(".")[0]
    elif load or store:
        pipe = "LSU"
    elif name.startswith("MUFU."):
        pipe = "SFU"
    elif xu:
        pipe = "XU"
    elif name == "S2R" or name.startswith("SHFL."):
        pipe = "OTHER_VARIABLE"
    else:
        pipe = "ALU"
    accumulator = registers(f["C"], 4) if tensor else 0
    return Effects(pipe, reads, writes, sources, accumulator, malformed)


# Six write-barrier register sets, six read-barrier register sets, XU live
# barrier mask, then remaining issue cycles -> pending tensor result registers.
# Pointwise union merges predecessors. Every component has finite height.
TENSOR_LATENCY = 24
EMPTY = (0,) * (13 + TENSOR_LATENCY)


def reg_list(bits):
    result = []
    while bits:
        bit = bits & -bits
        i = bit.bit_length() - 1
        result.append(f"P{i-256}" if i >= 256 else f"R{i}")
        bits ^= bit
    return ",".join(result)


def audit(insns, all_entries=False):
    """Analyze a kernel; for raw concatenated images seed all potential entries."""
    if not insns:
        raise ValueError("empty kernel")
    base = insns[0].pc
    effects = list(map(operands, insns))
    edges = []
    found = set()

    def report(ins, category, detail, level="warning"):
        found.add(Finding(ins.pc, level, category, detail))

    for idx, (ins, effect) in enumerate(zip(insns, effects)):
        name = ins.form.name
        c = ins.control
        if c.stall >= 12 and not c.yield_hint:
            report(ins, "stall-yield", "stall 12..15 with the no-yield bit", "error")
        if c.wr == 6 or c.rd == 6:
            report(ins, "barrier-index", "barrier 6 is reserved", "error")
        if c.wr < 6 and c.wr == c.rd:
            report(ins, "barrier-alias", "same read and write barrier on one instruction")
        for problem in effect.malformed:
            report(ins, "register-bundle", problem, "error")
        if effect.pipe in ("XU", "SFU", "LSU", "OTHER_VARIABLE") and effect.writes and c.wr == 7:
            report(ins, "untracked-result", f"{effect.pipe} result has no write barrier")
        # Three distinct scalar sources in one two-port bank are a potential
        # throughput cost. Reuse/cache state is not recoverable from raw SASS.
        if effect.pipe == "ALU":
            for parity in (0, 1):
                same = {v for _, v in effect.sources if v % 2 == parity}
                if len(same) > 2:
                    report(ins, "register-bank", f"same-bank sources {sorted(same)}", "note")
        successors = []
        if name == "BRA" and ins.guard != 15:
            target = ins.branch_target()
            delta = target - base
            if delta % 16 or not 0 <= delta < len(insns)*16:
                report(ins, "branch-target", f"outside kernel or misaligned: {target:#x}", "error")
            else:
                successors.append(delta // 16)
        if (name not in ("BRA", "EXIT") or ins.guard != 7) and idx+1 < len(insns):
            successors.append(idx+1)
        edges.append(successors)

    incoming = [None] * len(insns)
    entries = range(len(insns)) if all_entries else (0,)
    queue = deque(entries)
    queued = set(entries)
    for i in entries:
        incoming[i] = EMPTY
    while queue:
        i = queue.popleft()
        queued.discard(i)
        ins, effect = insns[i], effects[i]
        c = ins.control
        state = list(incoming[i])
        state[12] &= ~c.wait
        for b in range(6):
            if c.wait & (1 << b):
                state[b] = state[b+6] = 0
        if ins.guard != 15:
            for b in range(6):
                raw = state[b] & effect.reads
                waw = state[b] & effect.writes
                war = state[b+6] & effect.writes
                for reason, bits in (("RAW", raw), ("WAW", waw), ("WAR", war)):
                    if bits:
                        report(ins, "scoreboard-" + reason, f"B{b}: {reg_list(bits)}")
            if c.wr < 6:
                if state[12] & (1 << c.wr):
                    report(ins, "xu-barrier-reuse", f"B{c.wr} reassigned before wait", "error")
                state[c.wr] |= effect.writes
                if effect.pipe in ("XU", "SFU"):
                    state[12] |= 1 << c.wr
            if c.rd < 6:
                state[c.rd+6] |= effect.reads
            # MMA has a dedicated accumulator bypass. Early reads through A/B
            # or a non-MMA instruction still need the complete result.
            ordinary = effect.reads
            if effect.pipe in ("HMMA", "IMMA", "QMMA"):
                ordinary = (ordinary & ~effect.accumulator |
                            registers(ins.values["A"],4) | registers(ins.values["B"],2))
            for regs in state[13:]:
                if regs & ordinary:
                    report(ins, "tensor-latency",
                           f"{reg_list(regs & ordinary)} inside {TENSOR_LATENCY}-cycle issue window")
            if effect.pipe in ("HMMA", "IMMA", "QMMA"):
                state[-1] |= effect.writes
        # Static stall is a lower bound on issue spacing. Hardware issue delays,
        # stalls for waits, and path predicate correlations can reduce warnings.
        advance = max(c.stall, 1)
        state[13:] = state[13+advance:] + [0] * advance
        out = tuple(state)
        for nxt in edges[i]:
            old = incoming[nxt]
            merged = out if old is None else tuple(a | b for a,b in zip(old,out))
            if old != merged:
                incoming[nxt] = merged
                if nxt not in queued:
                    queue.append(nxt)
                    queued.add(nxt)
    return sorted(found)
