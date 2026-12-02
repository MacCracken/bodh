"""Probe P7 (port plan §5 step 9, D4, ADR 0003 item 5): how accurate bodh's one special function is.

1.1.0's `perception::probit` is Wichura's AS241 (PPND16). Under ADR 0003 the port evaluates it in 1.1.0's operation
order (the Horner folds `acc * x + c`, two roundings each, no fused multiply-add; `sqrt(-ln(tail))`) with correctly
rounded `ln` and `sqrt`, and class C holds the port to that value at 0 ulp. This probe asks how far that value is from
the true inverse normal: for each p, the root of Φ(z) = p at 256 bits (Newton's method on MPFR's erfc, from the model's
value), and the model's error in ulps of the truth. Bounds are measured, not gated (D4): a function worse than a few
ulp is filed for 2.1.

    python3 -I -B scripts/probes/p7_probit.py
"""
import ctypes
import math
import random
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
GOLDEN = Path(__file__).resolve().parents[1] / "golden"
sys.path.insert(0, str(GOLDEN))
sys.path.insert(0, str(GOLDEN.parent.parent / "scripts" / "golden"))
import mpfr_ref  # noqa: E402
import rustsrc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

# ── the model: 1.1.0's probit, transcribed, on correctly rounded primitives ──

CONSTS = rustsrc.constants(ROOT)
COEF = {k: [CONSTS[f"perception::probit::{k}[{i}]"] for i in range(8)] for k in "ABCDEF"}


def horner(coeffs, x):
    acc = 0.0
    for c in coeffs:
        acc = acc * x + c
    return acc


def probit(p):
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return q * horner(COEF["A"], r) / horner(COEF["B"], r)
    tail = p if q < 0.0 else 1.0 - p
    r = math.sqrt(-mpfr_ref.cr("ln", tail))
    if r <= 5.0:
        r = r - 1.6
        x = horner(COEF["C"], r) / horner(COEF["D"], r)
    else:
        r = r - 5.0
        x = horner(COEF["E"], r) / horner(COEF["F"], r)
    return -x if q < 0.0 else x


# ── the truth: Φ(z) = p at 256 bits ──

_m = mpfr_ref._m
_T = ctypes.c_byte * 32
_P = ctypes.c_void_p
for name, args in (("erfc", [_P, _P, ctypes.c_int]), ("exp", [_P, _P, ctypes.c_int]),
                   ("mul", [_P, _P, _P, ctypes.c_int]), ("sub", [_P, _P, _P, ctypes.c_int]),
                   ("div", [_P, _P, _P, ctypes.c_int]), ("sqrt", [_P, _P, ctypes.c_int]),
                   ("const_pi", [_P, ctypes.c_int]), ("neg", [_P, _P, ctypes.c_int]),
                   ("div_2ui", [_P, _P, ctypes.c_ulong, ctypes.c_int]), ("set", [_P, _P, ctypes.c_int]),
                   ("set_ui", [_P, ctypes.c_ulong, ctypes.c_int]), ("mul_2si", [_P, _P, ctypes.c_long, ctypes.c_int])):
    getattr(_m, "mpfr_" + name).argtypes = args
_m.mpfr_get_emin_min.restype = ctypes.c_long
_m.mpfr_get_emax_max.restype = ctypes.c_long
PREC = 256
_z, _w, _t, _u, _s2, _s2pi = (_T() for _ in range(6))
for v in (_z, _w, _t, _u, _s2, _s2pi):
    _m.mpfr_init2(ctypes.byref(v), PREC)
R = 0
B = ctypes.byref


def _wide(fn):
    _m.mpfr_set_emin(_m.mpfr_get_emin_min())
    _m.mpfr_set_emax(_m.mpfr_get_emax_max())
    try:
        return fn()
    finally:
        _m.mpfr_set_emin(-1073)
        _m.mpfr_set_emax(1024)


def _init_consts():
    _m.mpfr_set_ui(B(_s2), 2, R)
    _m.mpfr_sqrt(B(_s2), B(_s2), R)                       # √2
    _m.mpfr_const_pi(B(_s2pi), R)
    _m.mpfr_mul_2si(B(_s2pi), B(_s2pi), 1, R)
    _m.mpfr_sqrt(B(_s2pi), B(_s2pi), R)                   # √(2π)


def error_ulps(p, z):
    """(model − Φ⁻¹(p)) in ulps of Φ⁻¹(p), the root found at 256 bits by Newton from z."""
    def body():
        _m.mpfr_set_d(B(_z), z, R)
        _m.mpfr_set_d(B(_u), p, R)                          # p, exact
        for _ in range(8):
            _m.mpfr_div(B(_w), B(_z), B(_s2), R)
            _m.mpfr_neg(B(_w), B(_w), R)
            _m.mpfr_erfc(B(_w), B(_w), R)
            _m.mpfr_div_2ui(B(_w), B(_w), 1, R)             # Φ(z) = erfc(−z/√2)/2
            _m.mpfr_sub(B(_w), B(_w), B(_u), R)             # Φ(z) − p
            _m.mpfr_mul(B(_t), B(_z), B(_z), R)
            _m.mpfr_div_2ui(B(_t), B(_t), 1, R)
            _m.mpfr_neg(B(_t), B(_t), R)
            _m.mpfr_exp(B(_t), B(_t), R)
            _m.mpfr_div(B(_t), B(_t), B(_s2pi), R)          # φ(z)
            _m.mpfr_div(B(_w), B(_w), B(_t), R)
            _m.mpfr_sub(B(_z), B(_z), B(_w), R)             # z − (Φ(z) − p)/φ(z)
        truth = _m.mpfr_get_d(B(_z), R)
        if truth == 0.0:
            return 0.0, truth
        e = math.frexp(abs(truth))[1] - 53                  # ulp(truth) = 2^e (normal results only here)
        _m.mpfr_set_d(B(_t), z, R)
        _m.mpfr_sub(B(_t), B(_t), B(_z), R)                 # model − truth, exact at 256 bits
        _m.mpfr_mul_2si(B(_t), B(_t), -e, R)
        return _m.mpfr_get_d(B(_t), R), truth
    return _wide(body)


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def fb(w):
    return struct.unpack("<d", struct.pack("<Q", w))[0]


def regions():
    rng = random.Random(0x9741)
    lo_split = 0.075                       # |p − 0.5| = 0.425
    r5 = math.exp(-25.0)                   # r = sqrt(−ln tail) = 5
    def near(x, k):
        b = bits(x)
        return [fb(b + d) for d in range(-k, k + 1) if 0 < fb(b + d) < 1]
    return [
        ("central |q| <= 0.425", [rng.uniform(0.075, 0.925) for _ in range(20_000)]),
        ("at the 0.425 split", near(lo_split, 200) + near(1.0 - lo_split, 200)),
        ("tail r <= 5, p < 0.5", [rng.uniform(r5, 0.075) for _ in range(10_000)]
         + [10.0 ** -rng.uniform(1.2, 10.8) for _ in range(10_000)]),
        ("at the r = 5 split", near(r5, 200)),
        ("far tail r > 5", [10.0 ** -rng.uniform(11.0, 307.0) for _ in range(20_000)]
         + [fb(rng.randrange(1, 1 << 52)) for _ in range(2_000)] + [5e-324, 2.2250738585072014e-308]),
        ("upper tail p > 0.925", [1.0 - 2.0 ** -rng.uniform(1.0, 53.0) for _ in range(20_000)]
         + [1.0 - 2.0 ** -k for k in range(4, 54)]),
        ("bodh's tests", [0.75, 0.25, 0.9, 0.1, 0.3, 0.05, 0.975, 0.5, 1e-300]),
    ]


def main():
    _init_consts()
    worst = (0.0, None)
    print(f"P7: 1.1.0's AS241 probit on correctly rounded ln/sqrt, against Φ⁻¹ at {PREC} bits (MPFR {mpfr_ref.VERSION})")
    total = 0
    for tag, ps in regions():
        errs = []
        for p in ps:
            z = probit(p)
            if not math.isfinite(z):
                continue
            err, truth = error_ulps(p, z)
            errs.append((abs(err), p, z, truth))
        total += len(errs)
        cr = sum(1 for e in errs if e[0] <= 0.5)
        le1 = sum(1 for e in errs if e[0] <= 1.0)
        le2 = sum(1 for e in errs if e[0] <= 2.0)
        mx = max(errs)
        print(f"  {tag:26} {len(errs):6} p: max {mx[0]:.3f} ulp at p={mx[1]!r}; correctly rounded {cr}, "
              f"<= 1 ulp {le1}, <= 2 ulp {le2}")
        if mx[0] > worst[0]:
            worst = (mx[0], mx)
    print(f"P7: {total} p values; the worst error {worst[0]:.3f} ulp (p = {worst[1][1]!r}, model {worst[1][2]!r}, "
          f"truth {worst[1][3]!r})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
