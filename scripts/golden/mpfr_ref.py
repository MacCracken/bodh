"""Correctly rounded binary64 results from the system MPFR library (ADR 0001, ADR 0003).

Each function returns the IEEE-754 binary64 round-to-nearest-even value of the exact mathematical result: MPFR at 53
bits of precision with binary64's exponent range (emin = -1073, emax = 1024) and `mpfr_subnormalize`, so subnormal
results, overflow to infinity and exact ties round exactly as IEEE round-to-nearest does. A decimal reference at fixed
precision can't do that: it misjudges exact ties.

The binding core is pramana's scripts/golden/mpfr_ref.py (kimiya's before it), cut to the functions bodh calls:
exp, exp_m1, ln, ln_1p, log2, powf, tanh, atan2 and sqrt (port plan §8.1; exp_m1 since 2.1).

No Python package is needed: MPFR (libmpfr.so.6, MPFR 4.x) is called through ctypes. Run
`python3 -I -B scripts/golden/mpfr_ref.py` for the self-checks.
"""

import ctypes
import ctypes.util
import math
import struct
import sys

_lib = ctypes.util.find_library("mpfr") or "libmpfr.so.6"
try:
    _m = ctypes.CDLL(_lib)
except OSError as exc:
    raise SystemExit(f"mpfr_ref: MPFR ({_lib}) is required: install libmpfr6 ({exc})")

# mpfr_t on LP64: _mpfr_prec (long), _mpfr_sign (int, padded), _mpfr_exp (long), _mpfr_d (limb *).
_MPFR_T = ctypes.c_byte * 32
_RNDN = 0
_P = ctypes.c_void_p

_m.mpfr_get_version.restype = ctypes.c_char_p
_m.mpfr_set_emin.argtypes = [ctypes.c_long]
_m.mpfr_set_emax.argtypes = [ctypes.c_long]
_m.mpfr_init2.argtypes = [_P, ctypes.c_long]
_m.mpfr_set_d.argtypes = [_P, ctypes.c_double, ctypes.c_int]
_m.mpfr_get_d.argtypes = [_P, ctypes.c_int]
_m.mpfr_get_d.restype = ctypes.c_double
_m.mpfr_subnormalize.argtypes = [_P, ctypes.c_int, ctypes.c_int]

# Rust name → MPFR function. The unary ones take x; the binary ones (x, y) in Rust's argument order, which for atan2
# is `y.atan2(x)` → mpfr_atan2(y, x).
UNARY = {"exp": "exp", "exp_m1": "expm1", "ln": "log", "ln_1p": "log1p", "log2": "log2", "tanh": "tanh",
         "sqrt": "sqrt"}
BINARY = {"powf": "pow", "atan2": "atan2"}
for _name in UNARY.values():
    getattr(_m, "mpfr_" + _name).argtypes = [_P, _P, ctypes.c_int]
for _name in BINARY.values():
    getattr(_m, "mpfr_" + _name).argtypes = [_P, _P, _P, ctypes.c_int]

_m.mpfr_set_emin(-1073)
_m.mpfr_set_emax(1024)
_a = _MPFR_T()
_b = _MPFR_T()
_r = _MPFR_T()
for _v in (_a, _b, _r):
    _m.mpfr_init2(ctypes.byref(_v), 53)

VERSION = _m.mpfr_get_version().decode()


def _finish(t):
    t = _m.mpfr_subnormalize(ctypes.byref(_r), t, _RNDN)
    return _m.mpfr_get_d(ctypes.byref(_r), _RNDN)


def cr(name, x):
    """The correctly rounded binary64 value of Rust's unary `x.<name>()` (exp, exp_m1, ln, ln_1p, log2, tanh,
    sqrt)."""
    _m.mpfr_set_d(ctypes.byref(_a), x, _RNDN)
    t = getattr(_m, "mpfr_" + UNARY[name])(ctypes.byref(_r), ctypes.byref(_a), _RNDN)
    return _finish(t)


def cr2(name, x, y):
    """The correctly rounded binary64 value of Rust's `x.<name>(y)` (powf: x^y; atan2: the angle of (y, x) is
    `y.atan2(x)`, so here x is the y-coordinate, as Rust's receiver)."""
    _m.mpfr_set_d(ctypes.byref(_a), x, _RNDN)
    _m.mpfr_set_d(ctypes.byref(_b), y, _RNDN)
    t = getattr(_m, "mpfr_" + BINARY[name])(ctypes.byref(_r), ctypes.byref(_a), ctypes.byref(_b), _RNDN)
    return _finish(t)


def _bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def _same(a, b):
    return (a != a and b != b) or _bits(a) == _bits(b)


def self_check():
    """Known values: exact results, IEEE special cases, subnormal and overflow rounding. Returns the failure count."""
    tiny = 5e-324
    cases = [
        ("exp", (0.0,), 1.0), ("exp", (-0.0,), 1.0), ("exp", (1.0,), math.e), ("exp", (-math.inf,), 0.0),
        ("exp", (math.inf,), math.inf), ("exp", (710.0,), math.inf), ("exp", (-745.0,), tiny),
        ("exp", (-746.0,), 0.0), ("exp", (math.nan,), math.nan),
        ("exp_m1", (0.0,), 0.0), ("exp_m1", (-0.0,), -0.0), ("exp_m1", (-1e-300,), -1e-300),
        ("exp_m1", (tiny,), tiny), ("exp_m1", (-40.0,), -1.0), ("exp_m1", (-math.inf,), -1.0),
        ("exp_m1", (math.inf,), math.inf), ("exp_m1", (0.6931471805599453,), 1.0), ("exp_m1", (math.nan,), math.nan),
        ("ln", (1.0,), 0.0), ("ln", (math.e,), 1.0), ("ln", (0.0,), -math.inf), ("ln", (-0.0,), -math.inf),
        ("ln", (-1.0,), math.nan), ("ln", (math.inf,), math.inf), ("ln", (2.0,), 0.6931471805599453),
        ("ln_1p", (0.0,), 0.0), ("ln_1p", (-0.0,), -0.0), ("ln_1p", (-1.0,), -math.inf), ("ln_1p", (1e-300,), 1e-300),
        ("log2", (1024.0,), 10.0), ("log2", (0.5,), -1.0), ("log2", (tiny,), -1074.0), ("log2", (3.0,), 1.584962500721156),
        ("tanh", (0.0,), 0.0), ("tanh", (-0.0,), -0.0), ("tanh", (40.0,), 1.0), ("tanh", (-math.inf,), -1.0),
        ("sqrt", (2.0,), math.sqrt(2.0)), ("sqrt", (-0.0,), -0.0), ("sqrt", (-1.0,), math.nan),
        ("powf", (2.0, 10.0), 1024.0), ("powf", (2.0, 0.5), math.sqrt(2.0)), ("powf", (-1.0, math.inf), 1.0),
        ("powf", (0.0, -1.0), math.inf), ("powf", (-0.0, -1.0), -math.inf), ("powf", (math.nan, 0.0), 1.0),
        ("powf", (1.0, math.nan), 1.0), ("powf", (-8.0, 1.0 / 3.0), math.nan), ("powf", (2.0, -1074.0), tiny),
        ("powf", (2.0, 1024.0), math.inf),
        ("atan2", (1.0, 1.0), math.pi / 4), ("atan2", (0.0, -1.0), math.pi), ("atan2", (-0.0, -1.0), -math.pi),
        ("atan2", (0.0, 0.0), 0.0), ("atan2", (-0.0, 0.0), -0.0), ("atan2", (1.0, 0.0), math.pi / 2),
    ]
    bad = 0
    for name, args, want in cases:
        got = cr(name, *args) if len(args) == 1 else cr2(name, *args)
        if not _same(got, want):
            bad += 1
            print(f"  FAIL {name}{args}: got {got!r}, want {want!r}")
    # A sample of exact ties of nothing: every finite sqrt result must equal Python's (IEEE correctly rounded).
    for k in range(-1074, 1024, 7):
        x = 2.0 ** k * 1.37 if k > -1000 else math.ldexp(1.0, k)
        if not _same(cr("sqrt", x), math.sqrt(x)):
            bad += 1
            print(f"  FAIL sqrt({x!r})")
    return bad


if __name__ == "__main__":
    n = self_check()
    print(f"MPFR {VERSION}: {'all self-checks pass' if n == 0 else f'{n} self-checks FAIL'}")
    sys.exit(1 if n else 0)
