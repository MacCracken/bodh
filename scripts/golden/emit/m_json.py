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
i:n → s:text; `json::vec_f64` v:n f… → s:text; `json::err` i:code → s:text or E:InvalidParameter."""
import math
import struct
from fractions import Fraction

from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng, pow2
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
    return m
