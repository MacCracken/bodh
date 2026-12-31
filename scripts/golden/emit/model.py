"""gen.py's model of what every science module shares (M2 on): 1.1.0's error.rs validators in their check order, its
math.rs primitives correctly rounded by MPFR (ADR 0003), the edge grid, and the row loop. validate.py models the same
its own way.

- A refusal is the exception `Refusal(variant)`: Rust's `?` on a validator's Err.
- `+ − × ÷` are Python's float operations: binary64, round to nearest even (port plan §3.1).
- `math::powi(x, n)` is the correctly rounded pow(x, n) (plan D5, ADR 0002 row 11)."""
import math

import mpfr_ref
from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, pow2
from .tsv import bits, err, f, from_bits, wire_list


class Refusal(Exception):
    def __init__(self, variant):
        super().__init__(variant)
        self.variant = variant


# ── 1.1.0's error.rs ──

def validate_finite(x):
    if not S.is_finite(x):
        raise Refusal("InvalidParameter")


def validate_positive(x):
    validate_finite(x)
    if not x > 0.0:
        raise Refusal("InvalidParameter")


def validate_non_negative(x):
    validate_finite(x)
    if not x >= 0.0:
        raise Refusal("InvalidParameter")


def validate_unit(x):
    validate_finite(x)
    if not 0.0 <= x <= 1.0:
        raise Refusal("InvalidParameter")


def finite_result(x):
    if not S.is_finite(x):
        raise Refusal("ComputationError")
    return x


# ── IEEE operations Python refuses ──

def div(a, b):
    """a / b in binary64 with IEEE's division by zero: ±∞ for a non-zero a (the sign the XOR of the operands'), NaN for
    0 / 0 or NaN. Python's `/` raises there."""
    try:
        return a / b
    except ZeroDivisionError:
        if a != a or a == 0.0:
            return NAN
        return math.copysign(INF, math.copysign(1.0, a) * math.copysign(1.0, b))


# ── 1.1.0's math.rs, correctly rounded ──

def exp(x):
    return mpfr_ref.cr("exp", x)


def one_minus_exp(x):
    """1 − e^x, one rounding: no math.rs primitive, but what 2.1 gives for 1.1.0's `1.0 - exp(x)` (ADR 0005). The
    subtraction from 0.0 is exact and gives +0.0 for either zero, as `1.0 - 1.0` does."""
    return 0.0 - mpfr_ref.cr("exp_m1", x)


def two_sum(a, b):
    """a + b = s + e exactly (Knuth), as src/mathx.cyr adds."""
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


def two_prod(a, b):
    """a · b = p + e exactly (Dekker, with Veltkamp's split)."""
    p = a * b
    ca, cb = 134217729.0 * a, 134217729.0 * b
    ah, bh = ca - (ca - a), cb - (cb - b)
    al, bl = a - ah, b - bh
    return p, (al * bl) - (((p - (ah * bh)) - (al * bh)) - (ah * bl))


TWO_OVER_LN2 = (float.fromhex("0x1.71547652b82fep+1"), float.fromhex("0x1.777d0ffda0d24p-55"))
LN2_PARTS = (float.fromhex("0x1.62e42fefa3800p-1"), float.fromhex("0x1.ef35793c76730p-45"))


def log2_quotient(n, m, twos):
    """log2(2^twos · n / m) as (hi, lo), for positive finite n and m: ADR 0005's order from 2.1.1. With x / y the
    quotient without its powers of 2, it is (2 / ln 2) · atanh((x − y) / (x + y))."""
    (x, a), (y, b) = math.frexp(n), math.frexp(m)
    x, y, k = 2.0 * x, 2.0 * y, a - b + twos
    if x > 1.4142135623730951 * y:
        y, k = 2.0 * y, k + 1
    elif y > 1.4142135623730951 * x:
        x, k = 2.0 * x, k - 1
    d = x - y
    h, tail = two_sum(x, y)
    s = d / h
    p, pe = two_prod(s, h)
    c = (((d - p) - pe) - s * tail) / h
    t = s * s
    u = 1.0 / 23.0
    for j in range(21, 1, -2):
        u = u * t + 1.0 / j
    u = u * t
    g, ge = two_prod(s, TWO_OVER_LN2[0])
    lo = ge + (s * TWO_OVER_LN2[1] + TWO_OVER_LN2[0] * (c + s * u))
    r, e = two_sum(float(k), g)
    return r, e + lo


def exp_neg_quotient(t, s):
    """e^(−t / s) for a finite t >= 0 and a positive finite s: ADR 0005's order from 2.1.1, the quotient with its
    remainder, and where there is one, k · ln 2 taken from it, 1 + expm1 of the rest, and 2^-k last."""
    q = t / s
    if q < pow2(-54):
        return 1.0
    if q > 746.0:
        return 0.0
    if s > pow2(400):
        t, s = t * pow2(-600), s * pow2(-600)
    if s < pow2(-400):
        t, s = t * pow2(600), s * pow2(600)
    p, pe = two_prod(q, s)
    r = ((t - p) - pe) / s
    if r == 0.0:
        return exp(-q)
    k = int(q * (TWO_OVER_LN2[0] / 2.0) + 0.5)
    a = q - float(k) * LN2_PARTS[0]
    yh, yl = two_sum(-a, float(k) * LN2_PARTS[1])
    yl = yl - r
    u, v = two_sum(1.0, mpfr_ref.cr("exp_m1", yh))
    e = u + (v + yl * u)
    return e * pow2(-(k // 2)) * pow2(-(k - k // 2))


def ln(x):
    return mpfr_ref.cr("ln", x)


def log2(x):
    return mpfr_ref.cr("log2", x)


def powf(x, y):
    return mpfr_ref.cr2("powf", x, y)


def powi(x, n):
    return mpfr_ref.cr2("powf", x, float(n))


# ── grids ──

SUB_MAX = from_bits(0x000FFFFFFFFFFFFF)
EDGES = [0.0, -0.0, TINY, -TINY, SUB_MAX, MIN_POSITIVE, 0.5, 1.0, 2.0, 10000000000.0, MAXF, -MAXF, INF, -INF, NAN,
         -1.0]


def nxt(x):
    return from_bits(bits(x) + 1) if x >= 0.0 else from_bits(bits(x) - 1)


def prv(x):
    return from_bits(bits(x) - 1) if x > 0.0 else from_bits(bits(x) + 1)


def around(x):
    """x and its two neighbours, those that are positive and finite."""
    return [y for y in (prv(x), x, nxt(x)) if 0.0 < y < INF]


# ── rows ──

def rows(m, fn, cls, fun, grid, tokens, note=None):
    """One row per distinct input list: fun's f64, or the variant it refuses with. `note(args)` may name an ADR."""
    seen = set()
    for args in grid:
        ins = tokens(args)
        key = wire_list(ins)            # by the wire text: Python's 0.0 == -0.0 would drop a zero's other sign
        if key in seen:
            continue
        seen.add(key)
        try:
            outs = [f(fun(*args))]
        except Refusal as r:
            outs = [err(r.variant)]
        m.row(fn, cls, ins, outs, note(args) if note else None)
