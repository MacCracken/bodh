"""gen.py's model of what every science module shares (M2 on): 1.1.0's error.rs validators in their check order, its
math.rs primitives correctly rounded by MPFR (ADR 0003), the edge grid, and the row loop. validate.py models the same
its own way.

- A refusal is the exception `Refusal(variant)`: Rust's `?` on a validator's Err.
- `+ − × ÷` are Python's float operations: binary64, round to nearest even (port plan §3.1).
- `math::powi(x, n)` is the correctly rounded pow(x, n) (plan D5, ADR 0002 row 11)."""
import math

import mpfr_ref
from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY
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
