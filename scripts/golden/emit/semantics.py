"""Rust's f64 and integer semantics that bodh 1.1.0 relies on (port plan §2 item 1, ADR 0003 item 3): gen.py's model.
validate.py models the same operations its own way.

- `max` / `min` are IEEE maxNum / minNum: a NaN operand yields the other. Rust leaves the sign of the result open when
  the two compare equal (±0 against ∓0); the siblings measured rustc's x86_64 code returning the second operand
  (pramana's `_pmn_max`), and that is the rule the port follows.
- `clamp(x, lo, hi)`: `if x < lo { lo } else if x > hi { hi } else { x }` in Rust's order, so NaN propagates.
- bodh's `math::clamp01(x)` is `x.max(0.0).min(1.0)`: NaN gives 0.
- `Iterator::sum` for f64 folds from −0.0 (checked on rustc 1.100.0), adding left to right.
- `usize as f64` rounds the unsigned value to nearest, ties to even (Python's int → float conversion does the same).
- `usize::saturating_add` saturates at 2^64 − 1.
- f32 `+` and `-` round the exact result to binary32; computing it in binary64 first and rounding once more is exact,
  because 53 ≥ 2·24 + 2 (port plan §3.1)."""
import math
import struct

U64 = (1 << 64) - 1


def is_nan(x):
    return x != x


def is_finite(x):
    return not (is_nan(x) or math.isinf(x))


def is_normal(x):
    """Rust's `is_normal`: neither zero, subnormal, infinite nor NaN."""
    return is_finite(x) and abs(x) >= 2.2250738585072014e-308


def rust_max(x, y):
    if is_nan(x):
        return y
    if is_nan(y):
        return x
    if x == y:
        return y
    return x if x > y else y


def rust_min(x, y):
    if is_nan(x):
        return y
    if is_nan(y):
        return x
    if x == y:
        return y
    return x if x < y else y


def rust_clamp(x, lo, hi):
    if not lo <= hi:
        raise ValueError("f64::clamp panics unless lo <= hi")
    if x < lo:
        x = lo
    if x > hi:
        x = hi
    return x


def clamp01(x):
    return rust_min(rust_max(x, 0.0), 1.0)


def rust_sum(xs):
    s = -0.0
    for x in xs:
        s = s + x
    return s


def usize_as_f64(n):
    return float(n & U64)


def saturating_add(a, b):
    return min((a & U64) + (b & U64), U64)


def to_f32(x):
    """x rounded to binary32, to nearest, ties to even; overflow gives ±∞ as the hardware conversion does."""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def f32_add(a, b):
    return to_f32(a + b)


def f32_sub(a, b):
    return to_f32(a - b)
