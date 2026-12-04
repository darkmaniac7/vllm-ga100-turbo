"""Two-pass text assembler and lossless decoder for the shared instruction set."""
from dataclasses import dataclass
import re

from isa import FIELDS, FORMS, NOT_SM80, OPCODES, Form


@dataclass(frozen=True)
class Control:
    stall: int = 1
    yield_hint: int = 0
    wr: int = 7
    rd: int = 7
    wait: int = 0
    reuse: int = 0

    def word(self):
        return (self.stall << 105 | (1 - self.yield_hint) << 109 | self.wr << 110 |
                self.rd << 113 | self.wait << 116 | self.reuse << 122)

    @classmethod
    def decode(cls, word):
        return cls(word >> 105 & 15, 1 - (word >> 109 & 1), word >> 110 & 7,
                   word >> 113 & 7, word >> 116 & 63, word >> 122 & 15)

    @classmethod
    def parse(cls, text):
        values = {}
        limits = {"stall":15, "yield":1, "wr":7, "rd":7, "wait":63, "reuse":15}
        for token in text.split():
            key, sep, value = token.partition("=")
            if not sep or key not in limits or key in values:
                raise ValueError(f"unknown or duplicate control {token!r}")
            n = 7 if value == "-" and key in ("wr", "rd") else int(value, 0)
            if not 0 <= n <= limits[key]:
                raise ValueError(f"control {token} outside encoded range")
            values[key] = n
        if "yield" in values:
            values["yield_hint"] = values.pop("yield")
        return cls(**values)

    def __str__(self):
        args = [f"stall={self.stall}"]
        if self.yield_hint:
            args.append("yield=1")
        for name in ("wr", "rd"):
            if getattr(self, name) != 7:
                args.append(f"{name}={getattr(self, name)}")
        if self.wait:
            args.append(f"wait={self.wait:#x}")
        if self.reuse:
            args.append(f"reuse={self.reuse:#x}")
        return " ".join(args)


@dataclass
class Instruction:
    pc: int
    form: Form
    values: dict
    guard: int
    control: Control

    def text(self, arch="SM86"):
        operands = self.form.template.format(**{
            k: FIELDS[k].format(v, self.pc) for k, v in self.values.items()})
        operands = operands.replace("+-", "-").replace("+0x0]", "]")
        pred = "PT" if self.guard & 7 == 7 else f"P{self.guard & 7}"
        guard = "" if self.guard == 7 else ("@!" if self.guard & 8 else "@") + pred + " "
        name = self.form.name
        if arch == "SM89" and name == "F2FP.PACK_AB":
            name = "F2FP.F16.F32.PACK_AB"
        return f"{guard}{name} {operands}".rstrip() + " | " + str(self.control)

    def branch_target(self):
        return int(FIELDS["T"].format(self.values["T"], self.pc), 0)


def decode(word, pc, arch="SM86"):
    for form in OPCODES.get(word & 0xfff, ()):
        if (arch == "SM89" or not form.ada_only) and not (arch == "SM80" and form.name in NOT_SM80) \
                and word & form.fixed == form.base:
            fields = {k: (word & FIELDS[k].mask) >> FIELDS[k].pos for k in form.keys}
            return Instruction(pc, form, fields, word >> 12 & 15, Control.decode(word))
    raise ValueError(f"{pc:#x}: unknown encoding {word:032x}")


def instructions(data, base=0, arch="SM86"):
    if len(data) % 16:
        raise ValueError("truncated 16-byte instruction")
    for offset in range(0, len(data), 16):
        yield decode(int.from_bytes(data[offset:offset+16], "little"), base + offset, arch)


def memory_operand(m):
    value = m[1].replace(" ", "")
    if not value.startswith(("R", "r")):
        return "[RZ+" + value + "]"
    parts = re.fullmatch(r"(R(?:Z|\d+)(?:\.64)?)([+-].+)?", value, re.I)
    if not parts:
        raise ValueError(f"invalid address [{value}]")
    offset = parts[2] or "+0"
    return "[" + parts[1] + "+" + offset.lstrip("+") + "]"


def encode(op, pc, labels, control, arch="SM86"):
    m = re.fullmatch(r"(?:@(!?)(P[0-6]|PT)\s+)?([\w.]+)(?:\s+(.*))?", op, re.I)
    if not m:
        raise ValueError(f"expected instruction, got {op!r}")
    name = m[3].upper()
    operands = re.sub(r"\s*,\s*", ", ", (m[4] or "").strip())
    if name.startswith(("LD", "ST")):
        operands = re.sub(r"\[([^\]]+)\]", memory_operand, operands)
    guard = 7 if not m[2] or m[2].upper() == "PT" else int(m[2][1])
    if m[1]:
        guard |= 8
    # nvdisasm selects SHL and MOV aliases for some IMAD operand values.
    if name == "F2FP.F16.F32.PACK_AB":
        name = "F2FP.PACK_AB"
    if name == "IMAD.SHL.U32":
        name = "IMAD.U32"
    if name == "MOV":
        dst, sep, src = operands.partition(", ")
        if not sep:
            raise ValueError("MOV takes two operands")
        if re.fullmatch(r"R(?:Z|\d+)", src, re.I):
            name, operands = "IADD3", f"{dst}, {src}, RZ, RZ"
        else:
            name, operands = "IMAD.MOV.U32", f"{dst}, RZ, RZ, {src}"
    forms = FORMS.get(name, ())
    if name == "IMAD.MOV.U32":
        # IMAD can also spell MOV when both multiplicands are RZ.
        forms = [*forms, *FORMS["IMAD.U32"]]
    for form in forms:
        if form.ada_only and arch != "SM89":
            raise ValueError(f"{name} requires SM89")
        if arch == "SM80" and form.name in NOT_SM80:
            raise ValueError(f"{name} requires SM86 or later")
        match = form.operands.fullmatch(operands)
        if match is None:
            continue
        if not form.guarded and guard != 7:
            raise ValueError(f"predication unsupported for {name}")
        word = form.base | control.word()
        if form.guarded:
            word |= guard << 12
        for key, token in match.groupdict().items():
            field = FIELDS[key]
            word |= field.parse(token, pc, labels) << field.pos
        return word
    raise ValueError(f"unknown instruction or operand form {op!r}")


def assemble(text, base=0, arch="SM86"):
    labels = {}
    lines = []
    pc = base
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.partition("//")[0].strip()
        label = re.match(r"^([A-Za-z_]\w*):", line)
        if label:
            if label[1] in labels:
                raise ValueError(f"line {lineno}: duplicate label {label[1]}")
            labels[label[1]] = pc
            line = line[label.end():].strip()
        if line:
            lines.append((lineno, pc, line))
            pc += 16
    code = bytearray()
    for lineno, pc, line in lines:
        # A single '|' is also the absolute value operator in FMNMX.
        parts = re.split(r"\s+\|\s+", line.rstrip(";"), maxsplit=1)
        try:
            ctrl = Control.parse(parts[1]) if len(parts) == 2 else Control()
            word = encode(parts[0].rstrip("; "), pc, labels, ctrl, arch)
        except (ValueError, OverflowError) as e:
            raise ValueError(f"line {lineno}: {e}") from e
        code.extend(word.to_bytes(16, "little"))
    return bytes(code)
