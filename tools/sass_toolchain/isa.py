"""Shared SM86/SM89 instruction forms. Offsets count bits from the low word."""
from dataclasses import dataclass
import re
import struct

FULL = (1 << 128) - 1
SCHEDULE = ((1 << 21) - 1) << 105
GUARD = 15 << 12
SPECIAL = {0: "SR_LANEID", 33: "SR_TID.X", 34: "SR_TID.Y", 35: "SR_TID.Z",
           37: "SR_CTAID.X", 38: "SR_CTAID.Y", 39: "SR_CTAID.Z"}
NUMBER = r"[+-]?(?:0x[0-9a-f]+|\d+)"
FLOAT = r"[+-]?(?:0x[0-9a-f]+|(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?|inf)"
REGISTER = r"R(?:Z|\d+)"
PREDICATE = r"P(?:T|[0-6])"


@dataclass(frozen=True)
class Field:
    pos: int
    width: int
    kind: str

    @property
    def mask(self):
        return ((1 << self.width) - 1) << self.pos

    def parse(self, token, pc, labels):
        upper = token.upper()
        if self.kind == "reg":
            n = 255 if upper == "RZ" else int(token[1:])
        elif self.kind == "pred":
            n = 7 if upper == "PT" else int(token[1:])
        elif self.kind == "special":
            n = next((i for i, name in SPECIAL.items() if name == upper), None)
            if n is None:
                raise ValueError(f"unknown special register {token}")
        elif self.kind == "float" and "0x" not in token.lower():
            n, = struct.unpack("<I", struct.pack("<f", float(token)))
        elif self.kind == "target" and token in labels:
            n = labels[token]
        else:
            n = int(token, 0)
        if self.kind == "cbuf":
            if n % 4:
                raise ValueError(f"unaligned constant address {token}")
            n //= 4
        if self.kind == "target":
            n -= pc + 16
            if n % 16:
                raise ValueError(f"unaligned branch target {token}")
        signed = self.kind in ("target", "offset", "imm")
        limit = 1 << self.width
        lower = -(limit // 2) if signed else 0
        upper_bound = limit // 2 if self.kind in ("target", "offset") else limit
        if not lower <= n < upper_bound:
            raise ValueError(f"{token} exceeds {self.width}-bit {self.kind} field")
        return n % limit

    def format(self, n, pc):
        if self.kind == "reg":
            return "RZ" if n == 255 else f"R{n}"
        if self.kind == "pred":
            return "PT" if n == 7 else f"P{n}"
        if self.kind == "special":
            if n not in SPECIAL:
                raise ValueError(f"unsupported S2R special register {n:#x}")
            return SPECIAL[n]
        if self.kind in ("target", "offset") and n >> (self.width - 1):
            n -= 1 << self.width
        if self.kind == "target":
            n += pc + 16
        if self.kind == "cbuf":
            n *= 4
        # Hex FP32 spelling preserves all bits, including signed zero and NaNs.
        return hex(n)


FIELDS = {key: Field(pos, width, kind) for key, pos, width, kind in (
    ("D",16,8,"reg"), ("A",24,8,"reg"), ("B",32,8,"reg"), ("C",64,8,"reg"),
    ("I",32,32,"imm"), ("F",32,32,"float"), ("O",40,24,"offset"),
    ("K",40,14,"cbuf"), ("L",72,8,"uint"), ("H",32,16,"uint"),
    ("N",32,5,"uint"), ("J",53,5,"uint"), ("T",32,50,"target"),
    ("P",81,3,"pred"), ("Q",87,3,"pred"), ("S",72,8,"special"))}
PATTERNS = {"reg": REGISTER, "pred": PREDICATE, "special": r"SR_[\w.]+",
            "float": FLOAT, "target": rf"(?:{NUMBER}|[A-Za-z_]\w*)"}
FORMS = {}
OPCODES = {}


class Form:
    def __init__(self, name, lo, hi, template="", guarded=True, ada_only=False):
        self.name = name
        self.base = lo | (hi << 64)
        self.template = template
        self.guarded = guarded
        self.ada_only = ada_only
        self.keys = re.findall(r"\{(\w)\}", template)
        pattern = re.escape(template).replace(r"\ ", r"\s*")
        mask = SCHEDULE | (GUARD if guarded else 0)
        for key in self.keys:
            field = FIELDS[key]
            mask |= field.mask
            value = PATTERNS.get(field.kind, NUMBER)
            pattern = pattern.replace(r"\{" + key + r"\}", f"(?P<{key}>{value})")
        self.operands = re.compile(pattern, re.I)
        self.fixed = FULL ^ mask
        assert self.base & mask == 0, (name, template)
        FORMS.setdefault(name, []).append(self)
        OPCODES.setdefault(lo & 0xfff, []).append(self)


def form(name, lo, hi, template="", guarded=True, ada_only=False):
    Form(name, lo, hi, template, guarded, ada_only)


form("NOP", 0x7918, 0, guarded=False)
form("EXIT", 0x094d, 0x3800000)
form("BRA", 0x0947, 0x3800000, "{T}")
form("BAR.SYNC", 0x7b1d, 0, "0x0", guarded=False)
form("WARPSYNC", 0xffffffff00007948, 0x3800000, "0xffffffff", guarded=False)
form("S2R", 0x0919, 0, "{D}, {S}")
form("IMAD.MOV.U32", 0xff000624, 0x78e00ff, "{D}, RZ, RZ, c[0x0][{K}]")
form("IMAD.MOV.U32", 0xff000424, 0x78e00ff, "{D}, RZ, RZ, {I}")
form("IADD3", 0x0210, 0x7ffe000, "{D}, {A}, {B}, {C}")
form("IADD3", 0x0810, 0x7ffe000, "{D}, {A}, {I}, {C}")
form("IADD3", 0x0210, 0x7ffe800, "{D}, {A}, {B}, -{C}")
for name, opcode in [("IMAD.U32", 0x224), ("IMAD.WIDE.U32", 0x225)]:
    form(name, opcode, 0x78e0000, "{D}, {A}, {B}, {C}")
    form(name, opcode + 0x600, 0x78e0000, "{D}, {A}, {I}, {C}")

form("LOP3.LUT", 0x0212, 0x78e0000, "{D}, {A}, {B}, {C}, {L}, !PT")
form("LOP3.LUT", 0x0812, 0x78e0000, "{D}, {A}, {I}, {C}, {L}, !PT")
form("SHF.R.U32.HI", 0x0819, 0x11600, "{D}, {A}, {N}, {C}")
form("SHF.R.U32", 0x0819, 0x1600, "{D}, {A}, {N}, {C}")
form("SHF.L.U32", 0x0219, 0x600, "{D}, {A}, {B}, {C}")
form("PRMT", 0x0816, 0, "{D}, {A}, {H}, {C}")
form("IDP.4A.S8.S8", 0x0226, 0x600, "{D}, {A}, {B}, {C}")
form("IMMA.16832.S8.S8", 0x0237, 0x405c00, "{D}, {A}.ROW, {B}.COL, {C}")
# Ada FP8 forms from ptxas 12.8 sm_89 (m16n8k32 with FP32 accumulation).
for a, a_flag in [("E4M3", 0), ("E5M2", 0x4000)]:
    for b, b_flag in [("E4M3", 0), ("E5M2", 0x8000)]:
        form(f"QMMA.16832.F32.{a}.{b}", 0x027a, 0x2c00 | a_flag | b_flag,
             "{D}, {A}.ROW, {B}.COL, {C}", ada_only=True)
form("HMMA.16816.F32", 0x023c, 0x1800, "{D}, {A}, {B}, {C}")
form("I2IP.S8.S32.SAT", 0x0239, 0x1000, "{D}, {A}, {B}, {C}")
form("F2FP.PACK_AB", 0x023e, 0xff, "{D}, {A}, {B}")
for pred, bit in [("PT", 0x3800000), ("!PT", 0x7800000)]:
    form("IMNMX", 0x0817, bit | 0x200, "{D}, {A}, {I}, " + pred)
    form("IMNMX.U32", 0x0217, bit, "{D}, {A}, {B}, " + pred)
    form("FMNMX", 0x0209, bit, "{D}, {A}, {B}, " + pred)
    form("FMNMX", (1 << 62) | 0x0209, bit, "{D}, {A}, |{B}|, " + pred)
for cmp, cond in enumerate(("LT", "EQ", "LE", "GT", "NE", "GE"), 1):
    for suffix, sign in [(".U32", 0), ("", 0x200)]:
        name = f"ISETP.{cond}{suffix}.AND"
        hi = 0x3f00070 | sign | cmp << 12
        form(name, 0x020c, hi, "{P}, PT, {A}, {B}, PT")
        form(name, 0x080c, hi, "{P}, PT, {A}, {I}, PT")
    form(f"FSETP.{cond}.AND", 0x020b, 0x3f00000 | cmp << 12, "{P}, PT, {A}, {B}, PT")

for name, opcode, hi in [("I2FP.F32.S32",0x245,0x201400),
                          ("F2I.NTZ",0x305,0x203100), ("POPC",0x309,0)]:
    form(name, opcode, hi, "{D}, {B}")
for code, name in enumerate(("COS", "SIN", "EX2", "LG2", "RCP", "RSQ")):
    form("MUFU." + name, 0x308, code << 10, "{D}, {B}")
for name, opcode in [("SEL",0x207), ("FSEL",0x208)]:
    form(name, opcode, 0, "{D}, {A}, {B}, {Q}")
form("VOTE.ANY", 0x806, 0x100, "{D}, {P}, {Q}")
# SM80: I2F (XU pipe, variable latency); I2FP.F32.S32 is SM86+.
form("I2F", 0x306, 0x201400, "{D}, {B}")
NOT_SM80 = {"I2FP.F32.S32"}

for name, opcode, hi in [("FADD",0x221,0), ("FMUL",0x220,0x400000)]:
    form(name, opcode, hi, "{D}, {A}, {B}")
    form(name, 0x421 if name == "FADD" else 0x820, hi, "{D}, {A}, {F}")
form("FADD", (1 << 63) | 0x221, 0, "{D}, {A}, -{B}")
form("FFMA", 0x223, 0, "{D}, {A}, {B}, {C}")
form("FFMA", 0x223, 0x100, "{D}, -{A}, {B}, {C}")
form("FFMA", 0x223, 0x800, "{D}, {A}, {B}, -{C}")
form("FFMA", 0x823, 0, "{D}, {A}, {F}, {C}")
form("HADD2", 0x230, 0, "{D}, {A}, {B}")
form("HFMA2", 0x231, 0, "{D}, {A}, {B}, {C}")
form("HFMA2", 0x231, 0x100000, "{D}, {A}, {B}, -{C}")
form("HMUL2", 0x232, 0, "{D}, {A}, {B}")
for half, lo in enumerate([0x20000000ff000230, 0x30000000ff000230]):
    form("HADD2.F32", lo, 0x4100, "{D}, -RZ, {B}" + f".H{half}_H{half}")
for name, mode in [("BFLY", 3 << 58), ("IDX", 0)]:
    form("SHFL." + name, mode | 0x1f0000000f89, 0xe0000, "PT, {D}, {A}, {J}, 0x1f")

for suffix, size in [(".U8",0), (".S8",1), (".U16",2), ("",4), (".64",5), (".128",6)]:
    form("LDG.E" + suffix, 0x3f00000981, 0xc1e1100 | size << 9, "{D}, [{A}.64+{O}]")
    if suffix != ".S8":
        form("STG.E" + suffix, 0x986, 0xc10113f | size << 9, "[{A}.64+{O}], {B}")
    if size >= 2:
        form("LDS" + suffix, 0x984, size << 9, "{D}, [{A}+{O}]")
        form("STS" + suffix, 0x388, size << 9, "[{A}+{O}], {B}")
for suffix, size in [("",4), (".64",5), (".128",6)]:
    form("LDG.E" + suffix + ".STRONG.SYS", 0x3f00000981, 0xc1f5100 | size << 9, "{D}, [{A}.64+{O}]")
    form("STG.E" + suffix + ".STRONG.SYS", 0x986, 0xc11513f | size << 9, "[{A}.64+{O}], {B}")
form("MEMBAR.ALL.SYS", 0x992, 0xb000, "")
form("ERRBAR", 0x9ab, 0, "")
form("CCTL.IVALL", 0xff00098f, 0x2000000, "")
for transpose, flag in [("M88",0), ("MT88",0x4000)]:
    for width in (2, 4):
        form(f"LDSM.16.{transpose}.{width}", 0x83b, flag | width << 7, "{D}, [{A}+{O}]")
