"""Model 1 of serde_json 1.0.154 reading a document (`from_slice`, with `float_roundtrip`: ADR 0004) as the types bodh's
readers take, and of bayan 1.11.1's whole-document refusals (ADR 0002 row 16). validate.py's model 2 is one
type-guided stream (pramana's); this one reads in two passes, so the two share no structure.

Pass 1 parses the bytes by serde_json's grammar for a value it skips (`ignore_value`): RFC 8259, whitespace being
space, tab, LF and CR; a string's escapes checked for form only (`ignore_str`: no UTF-8, no surrogate pairing; a raw
byte below 0x20 refuses); a number checked for form only. A document that fails pass 1 is refused whatever the type:
serde_json reads or skips every byte before `end()`. The tree keeps each string's raw bytes and each number's text, and
pass 1 notes what bayan refuses anywhere: nesting past 128 levels, a duplicate key in any object (keys compared
decoded), a lone surrogate escape in any string.

Pass 2 reads the tree as the type, by serde's rules (serde_json's `deserialize_*` and serde derive's visitors):
- an f64 or f32: a number token, its exact value correctly rounded once to the format (`float_roundtrip`; an integer
  through `u64 as f64` / `i64 as f32` and the like, one rounding as well), its sign kept on a zero (`-0` is −0.0), and
  refused when it rounds to ±∞ ("number out of range");
- a usize: an integer token without a sign, 0 … 2^64 − 1 (serde_json's ParserNumber::U64);
- a String: its escapes decoded and checked (`parse_str` with validation: a lone surrogate refuses), then its bytes
  checked as UTF-8;
- a Vec<f64>: an array of f64s;
- a struct: an array of exactly its fields' count, in order; or an object, each key decoded and checked (the unknown
  ones too), a known field read once (a second time refuses), an unknown one skipped, a missing one refused;
- an enum: a unit variant as "Name" or {"Name": null}; a newtype variant as {"Name": value}, its bare "Name" refused.
"""
from fractions import Fraction

WS = b" \t\n\r"
U64_MAX = (1 << 64) - 1


class Refuse(Exception):
    """serde_json refuses the document."""


# ── pass 1: the grammar, the tree, bayan's notes ──


class Pass1:
    def __init__(self, doc):
        self.b = doc
        self.i = 0
        self.bayan = None

    def note(self, why):
        if self.bayan is None:
            self.bayan = why

    def at(self, k=0):
        j = self.i + k
        return self.b[j] if j < len(self.b) else -1

    def ws(self):
        while self.at() != -1 and self.at() in WS:
            self.i += 1

    def parse(self):
        self.ws()
        node = self.value(0)
        self.ws()
        if self.i != len(self.b):
            raise Refuse("trailing characters")
        return node

    def value(self, depth):
        c = self.at()
        if c in (0x7B, 0x5B):
            if depth + 1 > 128:
                self.note("nesting past 128 levels")
            return self.container(c, depth + 1)
        if c == 0x22:
            return ("str", self.string())
        if c == 0x2D or 0x30 <= c <= 0x39:
            return ("num", self.number())
        for lit in (b"null", b"true", b"false"):
            if self.b[self.i:self.i + len(lit)] == lit:
                self.i += len(lit)
                return ("lit", lit)
        raise Refuse("expected a value")

    def container(self, c, depth):
        close = 0x7D if c == 0x7B else 0x5D
        self.i += 1
        items, keys = [], set()
        self.ws()
        if self.at() == close:
            self.i += 1
            return ("obj" if c == 0x7B else "arr", items)
        while True:
            self.ws()
            if c == 0x7B:
                if self.at() != 0x22:
                    raise Refuse("a key must be a string")
                raw = self.string()
                dk = lenient_decode(raw, self)
                if dk in keys:
                    self.note("a duplicate key")
                keys.add(dk)
                self.ws()
                if self.at() != 0x3A:
                    raise Refuse("expected a colon")
                self.i += 1
                self.ws()
                items.append((raw, self.value(depth)))
            else:
                items.append(self.value(depth))
            self.ws()
            d = self.at()
            self.i += 1
            if d == close:
                return ("obj" if c == 0x7B else "arr", items)
            if d != 0x2C:
                raise Refuse("expected a comma or the close")

    def string(self):
        """The raw bytes between the quotes, checked as ignore_str checks them."""
        self.i += 1
        start = self.i
        while True:
            c = self.at()
            if c == -1:
                raise Refuse("EOF in a string")
            if c < 0x20:
                raise Refuse("a control byte in a string")
            self.i += 1
            if c == 0x22:
                raw = self.b[start:self.i - 1]
                return raw
            if c == 0x5C:
                e = self.at()
                if e == -1:
                    raise Refuse("EOF in an escape")
                self.i += 1
                if e == 0x75:
                    h = self.b[self.i:self.i + 4]
                    if len(h) != 4 or any(chr(x) not in "0123456789abcdefABCDEF" for x in h):
                        raise Refuse("a bad \\u escape")
                    self.i += 4
                elif e not in b'"\\/bfnrt':
                    raise Refuse("an invalid escape")

    def number(self):
        start = self.i
        if self.at() == 0x2D:
            self.i += 1
        if self.at() == 0x30:
            self.i += 1
            if 0x30 <= self.at() <= 0x39:
                raise Refuse("a leading zero")
        elif 0x31 <= self.at() <= 0x39:
            while 0x30 <= self.at() <= 0x39:
                self.i += 1
        else:
            raise Refuse("no digit")
        if self.at() == 0x2E:
            self.i += 1
            if not 0x30 <= self.at() <= 0x39:
                raise Refuse("no digit after the point")
            while 0x30 <= self.at() <= 0x39:
                self.i += 1
        if self.at() in (0x65, 0x45):
            self.i += 1
            if self.at() in (0x2B, 0x2D):
                self.i += 1
            if not 0x30 <= self.at() <= 0x39:
                raise Refuse("no exponent digit")
            while 0x30 <= self.at() <= 0x39:
                self.i += 1
        return self.b[start:self.i].decode("ascii")


ESC = {0x22: 0x22, 0x5C: 0x5C, 0x2F: 0x2F, 0x62: 8, 0x66: 12, 0x6E: 10, 0x72: 13, 0x74: 9}


def _units(raw):
    """The raw string as a list of ('b', byte) and ('u', code unit) items, its escapes decoded."""
    out, k = [], 0
    while k < len(raw):
        c = raw[k]
        if c != 0x5C:
            out.append(("b", c))
            k += 1
            continue
        e = raw[k + 1]
        if e == 0x75:
            out.append(("u", int(raw[k + 2:k + 6], 16)))
            k += 6
        else:
            out.append(("b", ESC[e]))
            k += 2
    return out


def lenient_decode(raw, p1):
    """A key's decoded bytes as bayan compares them: surrogate pairs joined, a lone surrogate noted (bayan refuses the
    document) and kept as its code unit."""
    out, us, k = bytearray(), _units(raw), 0
    while k < len(us):
        kind, v = us[k]
        if kind == "b":
            out.append(v)
        elif 0xD800 <= v <= 0xDBFF and k + 1 < len(us) and us[k + 1][0] == "u" and 0xDC00 <= us[k + 1][1] <= 0xDFFF:
            out += chr(0x10000 + ((v - 0xD800) << 10) + (us[k + 1][1] - 0xDC00)).encode("utf-8")
            k += 1
        elif 0xD800 <= v <= 0xDFFF:
            p1.note("a lone surrogate escape")
            out += chr(v).encode("utf-8", "surrogatepass")
        else:
            out += chr(v).encode("utf-8")
        k += 1
    return bytes(out)


def scan_lone_surrogates(node, p1):
    """Notes a lone surrogate escape in any string of the tree (keys are noted as pass 1 decodes them)."""
    stack = [node]
    while stack:
        kind, body = stack.pop()
        if kind == "str":
            lenient_decode(body, p1)
        elif kind == "arr":
            stack.extend(body)
        elif kind == "obj":
            stack.extend(v for _, v in body)


# ── pass 2: serde's rules for each type ──


def strict_decode(raw):
    """A string serde_json reads (`parse_str`, validating): escapes decoded, a lone surrogate refused, the bytes UTF-8."""
    out, us, k = bytearray(), _units(raw), 0
    while k < len(us):
        kind, v = us[k]
        if kind == "b":
            out.append(v)
        elif 0xDC00 <= v <= 0xDFFF:
            raise Refuse("a lone trailing surrogate")
        elif 0xD800 <= v <= 0xDBFF:
            if not (k + 1 < len(us) and us[k + 1][0] == "u" and 0xDC00 <= us[k + 1][1] <= 0xDFFF):
                raise Refuse("a lone leading surrogate")
            out += chr(0x10000 + ((v - 0xD800) << 10) + (us[k + 1][1] - 0xDC00)).encode("utf-8")
            k += 1
        else:
            out += chr(v).encode("utf-8")
        k += 1
    try:
        bytes(out).decode("utf-8", "strict")
    except UnicodeDecodeError:
        raise Refuse("not UTF-8")
    return bytes(out)


def _decimal(text):
    """(negative, digits without leading zeros, exponent of the last digit) of a number token: its value is
    ±int(digits)·10^exponent."""
    neg = text.startswith("-")
    t = text[1:] if neg else text
    mant, _, exp = t.replace("E", "e").partition("e")
    ip, _, fp = mant.partition(".")
    e = int(exp) if exp else 0
    digits = (ip + fp).lstrip("0")
    return neg, digits, e - len(fp)


def number_value(node, kind):
    """The number node read as kind ("f64" or "f32"): a float, or Refuse past the format's range."""
    if node[0] != "num":
        raise Refuse("invalid type")
    neg, digits, ex = _decimal(node[1])
    if not digits:
        return -0.0 if neg else 0.0
    lead = ex + len(digits) - 1                     # the decimal exponent of the first digit
    if lead > 400:
        raise Refuse("number out of range")
    if lead < -400:
        return -0.0 if neg else 0.0
    q = Fraction(int(digits)) * (Fraction(10) ** ex)
    r = round_f64(q) if kind == "f64" else round_f32(q)
    if r is None:
        raise Refuse("number out of range")
    return -r if neg else r


def round_f64(q):
    """The positive q correctly rounded to binary64 (CPython's int / int is), or None past f64's range."""
    try:
        return q.numerator / q.denominator
    except OverflowError:
        return None


def _f32_of(pat):
    import struct
    return struct.unpack("<f", struct.pack("<I", pat))[0]


def _f32_pat(x):
    import struct
    return struct.unpack("<I", struct.pack("<f", x))[0]


def round_f32(q):
    """The positive q rounded to binary32, nearest, ties to the even pattern, or None when that is ∞: the candidates
    around q's nearest f64 compared exactly, +∞'s pattern standing for 2^128."""
    import math
    x = q.numerator / q.denominator if q < Fraction(2) ** 1000 else math.inf
    if x == math.inf or x >= 2.0 ** 128:
        base = 0x7F800000
    else:
        try:
            base = _f32_pat(x)
        except OverflowError:
            base = 0x7F800000
    best = None
    for pat in range(max(base - 2, 0), min(base + 2, 0x7F800000) + 1):
        val = Fraction(2) ** 128 if pat == 0x7F800000 else Fraction(_f32_of(pat))
        key = (abs(val - q), pat % 2)
        if best is None or key < best[0]:
            best = (key, pat)
    pat = best[1]
    return None if pat == 0x7F800000 else _f32_of(pat)


def usize_value(node):
    if node[0] != "num":
        raise Refuse("invalid type")
    t = node[1]
    if t.startswith("-") or "." in t or "e" in t or "E" in t:
        raise Refuse("invalid type or value")
    n = int(t)
    if n > U64_MAX:
        raise Refuse("a float to serde_json")
    return n


def string_value(node):
    if node[0] != "str":
        raise Refuse("invalid type")
    return strict_decode(node[1])


def read(ty, node):
    """The golden tokens of the type read from the node, as ("f", x) / ("i", n) / ("v", n) / ("e", enum, variant)."""
    if ty in ("f64", "f32"):
        return [("f", number_value(node, ty))]
    if ty == "usize":
        return [("i", usize_value(node))]
    if ty == "String":
        return [("s", string_value(node))]
    if ty == "Vec<f64>":
        if node[0] != "arr":
            raise Refuse("invalid type")
        return [("v", len(node[1]))] + [("f", number_value(x, "f64")) for x in node[1]]
    if ty in STRUCTS:
        return read_struct(STRUCTS[ty], node)
    if ty in UNIT_ENUMS:
        return read_unit_enum(ty, UNIT_ENUMS[ty], node)
    if ty in NEWTYPE_ENUMS:
        return read_newtype_enum(NEWTYPE_ENUMS[ty], node)
    raise ValueError(f"model 1 has no rule for {ty}")


def read_struct(fields, node):
    if node[0] == "arr":
        if len(node[1]) != len(fields):
            raise Refuse("invalid length")
        return [t for (_, ty), x in zip(fields, node[1]) for t in read(ty, x)]
    if node[0] != "obj":
        raise Refuse("invalid type")
    got = {}
    names = {n.encode(): (n, ty) for n, ty in fields}
    for raw, val in node[1]:
        key = strict_decode(raw)
        if key not in names:
            continue
        if key in got:
            raise Refuse("duplicate field")
        got[key] = read(names[key][1], val)
    if len(got) != len(fields):
        raise Refuse("missing field")
    return [t for n, _ in fields for t in got[n.encode()]]


def read_unit_enum(name, variants, node):
    if node[0] == "str":
        key = strict_decode(node[1])
    elif node[0] == "obj" and len(node[1]) == 1:
        raw, val = node[1][0]
        key = strict_decode(raw)
        if key.decode("utf-8") not in variants:
            raise Refuse("unknown variant")
        if val != ("lit", b"null"):
            raise Refuse("a unit variant takes null")
    else:
        raise Refuse("expected an enum")
    k = key.decode("utf-8")
    if k not in variants:
        raise Refuse("unknown variant")
    return [("e", name, k)]


def read_newtype_enum(spec, node):
    variants, payload, out = spec
    if node[0] != "obj" or len(node[1]) != 1:
        raise Refuse("expected {\"Variant\": value}")
    raw, val = node[1][0]
    k = strict_decode(raw).decode("utf-8")
    if k not in variants:
        raise Refuse("unknown variant")
    read(payload, val)
    return out(variants.index(k))


# The types the golden rows read: 1.1.0's BodhError (its variants' order is the codes', 1 … 4; the message is read and
# dropped), and two harness-only shapes that hold every kind 1.1.0's structs and enums use, until their own types
# land (M2–M5): Probe {a: f64, b: f32, n: usize, v: Vec<f64>} and Level {Low, Mid, High}.
STRUCTS = {"Probe": [("a", "f64"), ("b", "f32"), ("n", "usize"), ("v", "Vec<f64>")]}
UNIT_ENUMS = {"Level": ["Low", "Mid", "High"]}
NEWTYPE_ENUMS = {}


def set_error_variants(names):
    """BodhError's variants, read from rust-old/src/error.rs by the emitter."""
    NEWTYPE_ENUMS["BodhError"] = (list(names), "String", lambda k: [("i", k + 1)])


def serde_read(ty, doc):
    """(tokens, bayan): what serde_json reads from doc as ty (["E", "Deserialize"] for a refusal), and, when it reads
    it, why bayan refuses the whole document (None when it doesn't)."""
    p1 = Pass1(doc)
    try:
        tree = p1.parse()
        scan_lone_surrogates(tree, p1)
        toks = read(ty, tree)
    except Refuse:
        return [("E", "Deserialize")], None
    return toks, p1.bayan
