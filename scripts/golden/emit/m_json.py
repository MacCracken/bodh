"""`json.tsv` (M1 part 3a): serde_json 1.0.154's text for the scalar kinds bodh's types hold, and BodhError's document.

serde_json writes an f64 and an f32 with zmij 1.0.23 (the version bodh 1.1.0's Cargo.lock resolves), read here from
its source as text (`zmij-1.0.23/src/lib.rs`: `write`, `FIXED_DEC_EXP`, `ExpStringTable`):
- the digits are the shortest decimal that reads back to the value (Schubfach), the closest to it among those, a tie
  going to the even digit; this model finds them by exact rational search, not by porting Schubfach;
- the layout: positional when the decimal exponent of the first digit is in −5 … 15 (f64) or −6 … 12 (f32), with ".0"
  on an integer; otherwise `d.ddde±x`, the exponent signed and unpadded; `0.0` / `-0.0` for the zeros; and serde_json
  writes `null` for NaN and ±∞ (its serialize_f32 / serialize_f64).
An integer (usize, u32) is its unsigned decimal; a Vec<f64> is `[a,b]`; BodhError is `{"Variant":"message"}`, which the
port writes with an empty message (ADR 0002 row 9) and refuses for a code 1.1.0 has no variant for.

Rows (class A): `json::f64` f:x → s:text; `json::f32` f:x (an f32, as its exact f64 widening) → s:text; `json::u64`
i:n → s:text; `json::vec_f64` v:n f… → s:text; `json::err` i:code → s:text or E:InvalidParameter.

**Reading** (M1 part 3b): `json::read::<type>` s:document → the value's tokens, or E:Deserialize when serde_json
refuses the document. The verdicts are model 1's (`serde_read.py`: serde_json 1.0.154's `from_slice` with
`float_roundtrip`, so every float correctly rounded, an f32 once). The types: f64, f32 (f: its exact widening), usize
(i:), Vec<f64> (v:n f…), BodhError (i:code, the message dropped: ADR 0002 row 9), and two harness shapes holding every
kind 1.1.0's types use, Probe {a: f64, b: f32, n: usize, v: Vec<f64>} and Level {Low, Mid, High} (e:Level.<name>).
A document serde_json reads but bayan refuses whole (a duplicate key, nesting past 128 levels or a lone surrogate
escape, in a member serde_json skips) keeps serde_json's value, its note starting `ADR 0002 row 16`, which the
harness reads to accept the port's refusal."""
import math
import struct
from fractions import Fraction

from . import semantics as S
from . import serde_read as R
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng, pow2
from .m_error import variants as error_variants
from .tsv import Module, bits, err, f, from_bits, i, s, v

F32_MAX = 3.4028234663852886e38
FORMATS = {"f64": (53, -1022, 1023, (-5, 15), 17), "f32": (24, -126, 127, (-6, 12), 9)}


def _floor_log10(q):
    """⌊log10 q⌋ for a positive Fraction, exactly."""
    e = len(str(q.numerator)) - len(str(q.denominator))
    while Fraction(10) ** e > q:
        e -= 1
    while Fraction(10) ** (e + 1) <= q:
        e += 1
    return e


def interval(x, kind):
    """(lo, hi, inclusive) of the reals that round to the positive finite x in the format (round to nearest even)."""
    prec, emin, emax, _, _ = FORMATS[kind]
    q = Fraction(x)
    e = _floor_log2(q)
    e = max(e, emin)
    ulp = Fraction(2) ** (e - prec + 1)
    m = q / ulp                                   # the integer significand
    assert m.denominator == 1
    m = m.numerator
    below = ulp
    if m == 2 ** (prec - 1) and e > emin:         # a power of two: the gap below is half
        below = ulp / 2
    return q - below / 2, q + ulp / 2, m % 2 == 0


def _floor_log2(q):
    e = q.numerator.bit_length() - q.denominator.bit_length()
    if Fraction(2) ** e > q:
        e -= 1
    return e


def shortest(x, kind):
    """(digits, ex): the shortest decimal digits (no trailing zeros) in x's rounding interval, the closest to x, ties to
    even; ex is the decimal exponent of the first digit. x positive and finite."""
    lo, hi, incl = interval(x, kind)
    q = Fraction(x)
    top = _floor_log10(hi)
    for n in range(1, FORMATS[kind][4] + 1):
        best = None
        for E in (top, top - 1):
            scale = Fraction(10) ** (E - n + 1)
            dlo = lo / scale
            dhi = hi / scale
            a = math.ceil(dlo)
            if a == dlo and not incl:
                a += 1
            b = math.floor(dhi)
            if b == dhi and not incl:
                b -= 1
            a = max(a, 10 ** (n - 1))
            b = min(b, 10 ** n - 1)
            for d in range(a, b + 1) if b - a < 4 else (a, a + 1, b - 1, b, math.floor(q / scale), math.floor(q / scale) + 1):
                if not (a <= d <= b):
                    continue
                dist = abs(d * scale - q)
                key = (dist, d % 2)                # closest; a tie to the even digit
                if best is None or key < best[0]:
                    best = (key, d, E)
        if best is not None:
            _, d, E = best
            ds = str(d).rstrip("0")
            return ds, E
    raise AssertionError(f"no {kind} digits found for {x!r}")


def layout(neg, ds, ex, kind):
    lo_fix, hi_fix = FORMATS[kind][3]
    n = len(ds)
    if lo_fix <= ex <= hi_fix:
        if n - 1 <= ex:
            body = ds + "0" * (ex + 1 - n) + ".0"
        elif ex >= 0:
            body = ds[: ex + 1] + "." + ds[ex + 1:]
        else:
            body = "0." + "0" * (-ex - 1) + ds
    else:
        body = ds[0] + ("." + ds[1:] if n > 1 else "") + "e" + ("+" if ex >= 0 else "-") + str(abs(ex))
    return ("-" if neg else "") + body


def json_float(x, kind):
    if x != x or math.isinf(x):
        return "null"
    neg = math.copysign(1.0, x) < 0
    if x == 0.0:
        return "-0.0" if neg else "0.0"
    ds, ex = shortest(abs(x), kind)
    return layout(neg, ds, ex, kind)


def f64_values():
    xs = [0.0, -0.0, 1.0, -1.0, 0.5, 0.1, 0.2, 0.3, 1.5, 2.0, 10.0, 100.0, 0.88, 0.61, 0.69, 0.28, 2.25, MAXF, -MAXF,
          MIN_POSITIVE, TINY, from_bits(0x000FFFFFFFFFFFFF), INF, -INF, NAN, 2.0 ** 53, 2.0 ** 53 + 2, 1e15, 1e16, 1e17,
          123456789012345680.0, 9007199254740993.0, 1.0 / 3.0, 2.0 / 3.0, math.pi, math.e]
    for k in range(-8, 19):                       # the layout's edges, ±1 ulp
        p = float(f"1e{k}")
        xs += [p, from_bits(bits(p) - 1), from_bits(bits(p) + 1), p * 1.5, 9.5 * p]
    for k in range(-1074, 1024):                  # every power of two: where exact ties live (2^-25: …5312e-8)
        xs.append(pow2(k))
    r = Rng(0x15F4)
    xs += [r.signed_log_uniform(-320.0, 308.0) for _ in range(1500)]
    xs += [from_bits(r.next_u64() & 0x7FFFFFFFFFFFFFFF) for _ in range(500)]
    xs += [float(r.int(0, 1 << 20)) / 8.0 for _ in range(200)]
    return [x for x in xs if not (x == x and math.isinf(x) and False)]


def f32_values():
    raw = [0.0, -0.0, 1.0, -1.0, 0.5, 0.1, 0.2, 0.3, 1.5, 5.0, 7.0, 1.0 / 3.0, 0.7, 0.25, 16777216.0, 16777217.0,
           F32_MAX, -F32_MAX, 1.1754943508222875e-38, 1.401298464324817e-45, INF, -INF, NAN, 3.4e38, 1e-45, 123456.789]
    for k in range(-10, 16):                      # the layout's edges, ±1 ulp of the f32
        raw += [float(f"1e{k}"), 1.5 * float(f"1e{k}"), 9.5 * float(f"1e{k}")]
    xs = [S.to_f32(x) for x in raw]
    out = []
    for x in xs:
        out.append(x)
        if x == x and not math.isinf(x) and x != 0.0:
            b = struct.unpack("<I", struct.pack("<f", x))[0]
            for d in (-1, 1):
                y = struct.unpack("<f", struct.pack("<I", (b + d) & 0xFFFFFFFF))[0]
                if y == y and not math.isinf(y):
                    out.append(y)
    for k in range(-149, 128):                    # powers of two
        out.append(S.to_f32(2.0 ** k))
    r = Rng(0xF32A)
    for _ in range(2000):                         # every binade, every bit pattern
        w = r.next_u64() & 0xFFFFFFFF
        y = struct.unpack("<f", struct.pack("<I", w))[0]
        out.append(y)
    for k in range(1, 11):                        # Likert scales and quarter points
        for j in range(0, 4 * k + 1):
            out.append(S.to_f32(j / 4.0))
    return out


def emit():
    m = Module("json")
    for x in f64_values():
        m.row("json::f64", "A", [f(x)], [s(json_float(x, "f64"))])
    for x in f32_values():
        m.row("json::f32", "A", [f(x)], [s(json_float(x, "f32"))])
    U = (1 << 64) - 1
    r = Rng(0x0464)
    ints = [0, 1, 9, 10, 99, 100, 12345, (1 << 32) - 1, 1 << 32, (1 << 53) + 1, (1 << 63) - 1, 1 << 63, U]
    ints += [r.next_u64() >> r.int(0, 63) for _ in range(100)]
    for n in ints:
        m.row("json::u64", "A", [i(n)], [s(str(n))])
    vecs = [[], [0.5], [1.0, 2.5, -0.0], [NAN, INF, 1e-300], [0.1] * 5]
    for _ in range(20):
        vecs.append([r.signed_log_uniform(-10.0, 10.0) for _ in range(r.int(0, 12))])
    for xs in vecs:
        m.row("json::vec_f64", "A", [v(len(xs))] + [f(x) for x in xs],
              [s("[" + ",".join(json_float(x, "f64") for x in xs) + "]")])
    names = {1: "InvalidParameter", 2: "ModelFailed", 3: "MeasurementError", 4: "ComputationError"}
    for code in (-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 99):
        if code in names:
            m.row("json::err", "A", [i(code)], [s('{"%s":""}' % names[code])])
        else:
            m.row("json::err", "A", [i(code)], [err("InvalidParameter")])
    read_rows(m)
    return m


# ── reading ──


def _dyadic_text(q):
    """The exact decimal text of the positive dyadic rational q (its denominator a power of two)."""
    k = q.denominator.bit_length() - 1
    assert q.denominator == 1 << k
    n = q.numerator * 5 ** k
    if k == 0:
        return str(n)
    d = str(n).rjust(k + 1, "0")
    return d[:-k] + "." + d[-k:]


def _nudged(text, up, places=24):
    """text (a positive plain decimal) moved by 10^-(its places + `places`): just above or just below, by far less than
    any binary64 ulp near it."""
    ip, _, fp = text.partition(".")
    k = len(fp) + places
    n = int(ip + fp) * 10 ** places + (1 if up else -1)
    d = str(n).rjust(k + 1, "0")
    return d[:-k] + "." + d[-k:]


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _f32_from_bits(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def _sci(text):
    """A plain decimal in scientific form (`d.ddd e±x`), the same value."""
    ip, _, fp = text.partition(".")
    digits = (ip + fp).lstrip("0")
    ex = len(ip.lstrip("0")) - 1 if ip.lstrip("0") else -(len(fp) - len(fp.lstrip("0")) + 1)
    body = digits.rstrip("0") or "0"
    return body[0] + ("." + body[1:] if len(body) > 1 else "") + "e" + str(ex)


def number_docs():
    """Documents holding one number (and the malformed ones), each read as an f64, an f32 and a usize."""
    two64 = 1 << 64
    hand = ["0", "-0", "0.0", "-0.0", "0e0", "-0e-0", "1", "-1", "1.5", "-1.5", "0.1", "-0.1", "1e2", "1E2", "1e+2",
            "1e-2", "1.5e3", "1.5E-3", "123456789", "4294967295", "4294967296", "9007199254740992", "9007199254740993",
            str((1 << 63) - 1), str(1 << 63), str(two64 - 1), str(two64), str(two64 + 1), str(-(1 << 63)),
            str(-(1 << 63) - 1), "-" + str(two64 - 1), "123456789012345678901234567890", "1" + "0" * 400,
            "-1" + "0" * 400, "0.000000000000000000000000000000000000001", "1e308", "1.7976931348623157e308",
            "1.7976931348623158e308", "1.7976931348623159e308", "-1.7976931348623159e308", "2.2250738585072014e-308",
            "2.2250738585072011e-308", "4.9e-324", "5e-324", "2.4703282292062327e-324", "2.4703282292062328e-324",
            "1e-400", "-1e-400", "1e400", "-1e400", "1e0000001", "1e-0000001", "0e999999999", "-0e999999999",
            "1e999999999", "1e-999999999", "1e1000000", "-1e-1000000", "1.5e1000000", "0.0000000000000000000000000000001e30",
            "100000000000000000000000.0e-23", "3.4028234663852886e38", "3.4028235677973365e38",
            "3.4028235677973366e38", "3.4028235677973367e38", "340282356779733661637539395458142568448",
            "340282356779733661637539395458142568447", "-340282356779733661637539395458142568449",
            "1.1754943508222875e-38", "1.401298464324817e-45", "7.006492321624085e-46", "7.0064923216240854e-46",
            "7.0064923216240853e-46", "2.1019476964872256e-45", "1e-46", "16777217", "16777219", "-16777217",
            "16777217.0000000000000000000001", "16777216.9999999999999999999999", " 1 ", "\t1\n", "\r\n-2.5\r\n",
            "", " ", "01", "-01", "00", "1.", ".1", "+1", "-", "--1", "1e", "1e+", "1.e5", "0x10", "1_000",
            "Infinity", "-Infinity", "NaN", "nan", "null", "true", "false", "\"1\"", "[1]", "{}", "1 1", "1,", "1]",
            "1.5e3.2", "1e5e5", "- 1", "1 .5", "1\x00", "\x001", "\xef\xbb\xbf1", "1\x0b", "\x0c1"]
    docs = [h.encode("latin-1") for h in hand]
    r = Rng(0x3B5A)
    for x in f64_values()[::7]:                      # the writer's texts read back
        if x == x and not math.isinf(x):
            docs.append(json_float(x, "f64").encode())
    for y in f32_values()[::5]:
        if y == y and not math.isinf(y):
            docs.append(json_float(y, "f32").encode())
    for _ in range(400):                             # decimals of 1 … 40 digits, every exponent
        nd = r.int(1, 40)
        digits = "".join(str(r.int(0, 9)) for _ in range(nd))
        ex = r.int(-345, 320)
        sign = "-" if r.next_u64() & 1 else ""
        form = r.int(0, 3)
        if form == 0:
            text = digits.lstrip("0") or "0"
            text += "e%d" % ex
        elif form == 1:
            cut = r.int(1, nd)
            text = (digits[:cut].lstrip("0") or "0") + "." + digits[cut:] + ("E%+d" % ex if r.int(0, 1) else "")
            if text.endswith("."):
                text += "0"
        elif form == 2:
            text = "0." + "0" * r.int(0, 30) + digits + "e" + str(ex)
        else:
            text = digits.lstrip("0") or "0"
        docs.append((sign + text).encode())
    for _ in range(90):                              # f64 midpoints: exact (to even), and just above and below
        x = abs(from_bits(r.next_u64() & 0x7FEFFFFFFFFFFFFF))
        nxt = from_bits(bits(x) + 1)
        mid = (Fraction(x) + Fraction(nxt)) / 2
        t = _dyadic_text(mid)
        for u in (t, _nudged(t, True), _nudged(t, False)):
            docs.append((_sci(u) if r.int(0, 2) == 0 else u).encode())
    for k in range(-149, 128, 3):                    # f32 midpoints in every binade: the f64 nearest is the midpoint
        for _ in range(2):
            if k < -126:                             # a subnormal binade: the top bit k + 149 of the field
                pat = r.int(1 << (k + 149), (1 << (k + 150)) - 1)
            else:
                pat = ((k + 127) << 23) | r.int(0, (1 << 23) - 1)
            a = _f32_from_bits(pat)
            b = _f32_from_bits(pat + 1)
            if math.isinf(b):
                continue
            mid = (Fraction(a) + Fraction(b)) / 2
            t = _dyadic_text(mid)
            ulp64 = Fraction(from_bits(bits(float(mid)) + 1)) - Fraction(float(mid))
            far = mid + ulp64 * 3 / 4                # past the f64 neighbour: no midpoint step
            for u in (t, _nudged(t, True), _nudged(t, False), _dyadic_text(far)):
                docs.append((_sci(u) if r.int(0, 3) == 0 else u).encode())
    mx = Fraction(F32_MAX)
    over = mx + Fraction(2) ** 103                   # the overflow threshold: f32::MAX and 2^128's midpoint
    for u in (_dyadic_text(over), _nudged(_dyadic_text(over), True), _nudged(_dyadic_text(over), False)):
        docs.append(u.encode())
    for e in range(54, 64):                          # u64 → f32 midpoints past 2^53: as integers, ±1
        for _ in range(4):
            pat = ((e + 127) << 23) | r.int(0, (1 << 23) - 2)
            mid = (Fraction(_f32_from_bits(pat)) + Fraction(_f32_from_bits(pat + 1))) / 2
            n = int(mid)
            docs += [str(n - 1).encode(), str(n).encode(), str(n + 1).encode()]
    for _ in range(80):                              # integers of every size
        docs.append(str(r.next_u64() >> r.int(0, 63)).encode())
        docs.append(("-" + str(r.next_u64() >> r.int(0, 63))).encode())
    seen, out = set(), []
    for d in docs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def vec_docs(r):
    hand = [b"[]", b"[ ]", b"[1]", b"[1,2.5,-0]", b" [ 1 , 2 ] ", b"[1e400]", b"[1,null]", b"[null]", b"[1,]", b"[,1]",
            b"[1 2]", b"[[1]]", b"{}", b"1", b"null", b"[\"1\"]", b"[1", b"[1]]", b"[-0.0,0.0]", b"[1e-400,-1e-400]",
            b"[" + b",".join(b"%d" % k for k in range(200)) + b"]", b"[true]", b"[01]", b"[1.]"]
    docs = list(hand)
    for _ in range(40):
        n = r.int(0, 12)
        xs = [json_float(r.signed_log_uniform(-12.0, 12.0), "f64") for _ in range(n)]
        sep = [",", " , ", ",\n"][r.int(0, 2)]
        docs.append(("[" + sep.join(xs) + "]").encode())
    return docs


def err_docs(names):
    msgs = [b"", b"overflow", b"x must be finite, got NaN", b'\\"\\\\\\/\\b\\f\\n\\r\\t', b"\\u00e9",
            b"\\ud83d\\ude00", b"\\ud83d", b"\\ude00", b"\\ud83dx", b"\\ud83d\\u0041", b"caf\xc3\xa9",
            b"\xff", b"\xc0\xaf", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xe2\x82", b"\\x", b"\\u12",
            b"\\u12G4", b"\x01", b"\x7f", b"\\u0000", b"a\\/b", b"\x1f"]
    docs = []
    for name in names:
        for msg in msgs:
            docs.append(b'{"' + name.encode() + b'":"' + msg + b'"}')
    odd_names = [b"invalidParameter", b"OutOfMemory", b"Deserialize", b"", b"InvalidParameter ", b"Inv\\u0061lidParameter",
                 b"\\u0049nvalidParameter", b"ModelFailed\\u0000", b"\xffModelFailed"]
    for name in odd_names:
        docs.append(b'{"' + name + b'":""}')
    n0 = names[0].encode()
    docs += [b' {\t"' + n0 + b'" :\n"m" } ', b'{"' + n0 + b'":null}', b'{"' + n0 + b'":1}', b'{"' + n0 + b'":[]}',
             b'{"' + n0 + b'":{}}', b'{"' + n0 + b'":true}', b'"' + n0 + b'"', b'{"' + n0 + b'":"m","' + n0 + b'":"m"}',
             b'{"' + n0 + b'":"m","ModelFailed":"m"}', b"{}", b"[]", b'["' + n0 + b'",""]', b"null", b"1",
             b'{"' + n0 + b'":"m"} x', b'{"' + n0 + b'":"m"', b'{"' + n0 + b'":"m",}', b'{"' + n0 + b'" "m"}',
             b'{' + n0 + b':"m"}', b"", b'{"' + n0 + b'":"m"}\x00']
    return docs


def _probe_parts(r):
    a = json_float(r.signed_log_uniform(-5.0, 5.0), "f64")
    b = json_float(S.to_f32(r.signed_log_uniform(-4.0, 4.0)), "f32")
    n = str(r.next_u64() >> r.int(0, 63))
    v = "[" + ",".join(json_float(r.signed_log_uniform(-3.0, 3.0), "f64") for _ in range(r.int(0, 6))) + "]"
    return {"a": a, "b": b, "n": n, "v": v}


SKIPS = ["1e400", '"\xff"', '"\\ud800"', '"\\udc00x"', '{"k":1,"k":2}', '[1,2,]', '"\x01"', '"\\q"', "01", "-",
         "tru", '{"k":[{"k":{}}]}', '"\\u00e9"', "null", "true", "false", "-0", "123456789012345678901234567890",
         "1.5e-999999", "[" * 127 + "]" * 127, "[" * 128 + "]" * 128, "[" * 129 + "]" * 129, '{"x":' * 128 + "1" + "}" * 128,
         '"\\ud83d\\ude00"', '{"\\ud800":1}', '{"a":1,"\\u0061":2}', '[{"z":1},{"z":1}]']


def probe_docs(r):
    docs = []
    names = ["a", "b", "n", "v"]

    def obj(pairs, sep=","):
        return ("{" + sep.join('"%s":%s' % (k, x) for k, x in pairs) + "}").encode("latin-1")

    for _ in range(60):
        p = _probe_parts(r)
        order = names[:]
        for k in range(3, 0, -1):
            j = r.int(0, k)
            order[k], order[j] = order[j], order[k]
        docs.append(obj([(k, p[k]) for k in names]))
        docs.append(obj([(k, p[k]) for k in order], sep=[",", " , ", ",\n  "][r.int(0, 2)]))
        docs.append(("[" + ",".join(p[k] for k in names) + "]").encode())
    p = _probe_parts(r)
    base = [(k, p[k]) for k in names]
    for k in range(4):
        docs.append(obj(base[:k] + base[k + 1:]))                  # a field missing
        docs.append(obj(base + [base[k]]))                         # a field twice
    for skip in SKIPS:
        docs.append(obj(base[:2] + [("zz", skip)] + base[2:]))
    docs.append(obj([("zz", "1")] + base + [("zz", "2")]))         # an unknown key twice
    docs.append(obj([("\\u0061", p["a"])] + base[1:]))           # a known key, escaped
    docs.append(obj(base + [("\xff", "1")]))                      # an unknown key that is not UTF-8
    docs.append(obj(base + [("\\udc00", "1")]))                  # one with a lone surrogate
    for k, bad in [("a", "null"), ("a", '"1"'), ("a", "[1]"), ("a", "true"), ("a", "1e400"), ("b", "1e39"), ("b", "null"),
                   ("b", "3.4028235677973367e38"), ("n", "-1"), ("n", "1.0"), ("n", "1e2"), ("n", "18446744073709551616"),
                   ("n", "-0"), ("v", "[null]"), ("v", "1"), ("v", "[[1]]"), ("v", "{}"), ("v", "[1,]")]:
        docs.append(obj([(x, bad if x == k else p[x]) for x in names]))
    docs.append(("[" + ",".join(p[k] for k in names[:3]) + "]").encode())
    docs.append(("[" + ",".join(p[k] for k in names) + ",1]").encode())
    docs += [b"[]", b"{}", b"1", b"null", b'"x"', b"", b" \n" + obj(base) + b" \t"]
    pristine = docs[:150]
    pool = b'{}[],:"\\ 0123456789eE.-+tnfu\x00\x1f\xff'
    for d in pristine:                                             # one-byte mutations
        for _ in range(3):
            if not d:
                continue
            k = r.int(0, len(d) - 1)
            op = r.int(0, 2)
            c = pool[r.int(0, len(pool) - 1):][:1]
            if op == 0:
                docs.append(d[:k] + d[k + 1:])
            elif op == 1:
                docs.append(d[:k] + c + d[k:])
            else:
                docs.append(d[:k] + c + d[k + 1:])
    return docs


def level_docs():
    return [b'"Low"', b'"Mid"', b'"High"', b' "Mid" ', b'{"Low":null}', b'{ "High" : null }', b'{"Low":1}',
            b'{"Low":null,"Mid":null}', b'{"Low":{}}', b'{}', b'"low"', b'""', b'0', b'1', b'null', b'["Low"]',
            b'"Lo\\u0077"', b'"\\u004c\\u006f\\u0077"', b'"Low\xff"', b'"\\ud800"', b'{"\\ud800":null}', b'"Low',
            b'"Low" x', b'{"Low":null', b'{"Low" null}', b'{"Mid":null} ', b'"High\\u0000"', b'{"Nope":null}',
            b'{"Low":nul}', b'{"Low":null,}', b'"Low"\x00']


def read_rows(m):
    """The reader rows (above). A document's bytes are its `s:` input, percent-encoded."""
    names = [n for n, _ in error_variants()]
    R.set_error_variants(names)
    r = Rng(0x5E4D)

    def row(ty, doc):
        toks, bayan = R.serde_read(ty, doc)
        outs = [err("Deserialize") if t[0] == "E" else
                f(t[1]) if t[0] == "f" else i(t[1]) if t[0] == "i" else v(t[1]) if t[0] == "v" else ("e", t[1], t[2])
                for t in toks]
        note = None if bayan is None else "ADR 0002 row 16: bayan refuses the document (%s)" % bayan
        m.row("json::read::" + ty.replace("<f64>", "_f64").replace("Vec", "vec"), "A", [s(doc)], outs, note)

    for doc in number_docs():
        for ty in ("f64", "f32", "usize"):
            row(ty, doc)
    big = b"0." + b"0" * 999999 + b"15e1000000"         # an exponent of 7 digits, in range: 1.5 (ledger L9)
    row("f64", big)
    for doc in vec_docs(r):
        row("Vec<f64>", doc)
    for doc in err_docs(names):
        row("BodhError", doc)
    for doc in probe_docs(r):
        row("Probe", doc)
    for doc in level_docs():
        row("Level", doc)
