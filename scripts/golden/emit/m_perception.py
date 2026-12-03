"""`perception.tsv` (M4 part 2): Rust 1.1.0's src/perception.rs, transcribed statement for statement and evaluated in
binary64 (port plan §3.1) on emit/model.py's validators and correctly rounded primitives. validate.py re-derives every
row from its own reading of the source.

Rows, each fn with one class (port plan §6):
- `perception::SignalDetection::new` f:hit_rate f:false_alarm_rate → the two fields, or E: (A);
- `perception::d_prime` f:hit_rate f:false_alarm_rate (C: the AS241 probit on ln and sqrt);
- `perception::criterion_c` f:hit_rate f:false_alarm_rate (C);
- `perception::GestaltPrinciple::relative_strength` e: → f: (A), the enum's table;
- `perception::SignalDetection::to_json` / `::from_json` (A, emit/structrows.py) and
  `perception::GestaltPrinciple::to_json` / `::from_json` (A, emit/enumrows.py).
The probit is 1.1.0's private `probit`: Wichura's AS241 with the 48 coefficients rustsrc.py reads from the source (the
same values src/constants.cyr holds), each Horner step `acc * x + c` rounded twice (no fused multiply-add), and
`sqrt(-ln(tail))` on the correctly rounded ln and IEEE sqrt.
The grid: the rates over the edges of (0, 1) and the bad values, 1.1.0's own test cases (its 999-point symmetry sweep
among them), the probit's branch points (the central region's |p − ½| = 0.425 from both sides, a few ulps either way;
the tails' r = 5 split, 64 ulps of the tail either way below ½ and the spacing of 1 − p above), the far tails from
2⁻¹⁰⁷⁴ to 1 − 2⁻⁵³, symmetric pairs (p, 1 − p), and seeded calls. d_prime(p, ½) is the probit of p itself, bit for
bit, so each sweep pins the probit directly."""
import math
from pathlib import Path

import rustsrc
from . import datafile, enumrows, structrows
from .grids import INF, MIN_POSITIVE, NAN, TINY, Rng, pow2
from .model import Refusal, exp, ln, nxt, prv, validate_finite
from .tsv import Module, err, f, wire_list

MOD = "perception"
ENUMS = [("GestaltPrinciple", ["relative_strength"])]
ROOT = Path(__file__).resolve().parents[3]
_CONSTS = rustsrc.constants(ROOT)
COEF = {k: [_CONSTS[f"perception::probit::{k}[{i}]"] for i in range(8)] for k in "ABCDEF"}


# ── 1.1.0's perception.rs ──

def signal_detection_new(hit_rate, false_alarm_rate):
    validate_finite(hit_rate)
    validate_finite(false_alarm_rate)
    if hit_rate <= 0.0 or hit_rate >= 1.0:
        raise Refusal("InvalidParameter")
    if false_alarm_rate <= 0.0 or false_alarm_rate >= 1.0:
        raise Refusal("InvalidParameter")
    return hit_rate, false_alarm_rate


def d_prime(hit_rate, false_alarm_rate):
    h, fa = signal_detection_new(hit_rate, false_alarm_rate)
    return probit(h) - probit(fa)


def criterion_c(hit_rate, false_alarm_rate):
    h, fa = signal_detection_new(hit_rate, false_alarm_rate)
    return -0.5 * (probit(h) + probit(fa))


def horner(coeffs, x):
    acc = 0.0                                       # .fold(0.0, |acc, &c| acc * x + c)
    for c in coeffs:
        acc = acc * x + c
    return acc


def probit(p):
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return q * horner(COEF["A"], r) / horner(COEF["B"], r)
    tail = p if q < 0.0 else 1.0 - p
    r = math.sqrt(-ln(tail))
    if r <= 5.0:
        r = r - 1.6
        x = horner(COEF["C"], r) / horner(COEF["D"], r)
    else:
        r = r - 5.0
        x = horner(COEF["E"], r) / horner(COEF["F"], r)
    return -x if q < 0.0 else x


# ── grids ──

def steps(x, k):
    """x moved by −k … k ulps (positive results only)."""
    out = [x]
    lo = hi = x
    for _ in range(k):
        lo, hi = prv(lo), nxt(hi)
        out += [lo, hi]
    return [y for y in out if 0.0 < y < INF]


ONE_LO, ONE_HI = prv(1.0), nxt(1.0)
RATES = [0.0, -0.0, TINY, MIN_POSITIVE, 1e-300, 1e-12, 0.01, 0.05, 0.1, 0.2, 0.25, 0.3, 0.5, 0.75, 0.8, 0.9, 0.975,
         ONE_LO, 1.0, ONE_HI, NAN, INF, -INF, 2.0, -TINY]


def probit_sweep():
    """The probit's inputs worth pinning: its splits from both sides, the far tails, 1.1.0's 999 points."""
    ps = []
    ps += steps(0.5 + 0.425, 4) + steps(0.925, 4) + steps(0.5 - 0.425, 4) + steps(0.075, 4)   # |p − ½| = 0.425
    t25 = exp(-25.0)                                # r = √(−ln t) = 5 at t = e^−25
    ps += steps(t25, 64)
    k0 = round(t25 * 2.0 ** 53)                     # above ½, 1 − p moves in steps of 2^−53
    ps += [1.0 - k * pow2(-53) for k in range(k0 - 3, k0 + 4)]
    ps += [pow2(-k) for k in (2, 3, 4, 8, 16, 26, 36, 52, 53, 100, 300, 600, 1000, 1022, 1060, 1074)]
    ps += [1.0 - pow2(-k) for k in (2, 3, 4, 8, 16, 26, 36, 52, 53)]
    ps += [float("1e-%d" % k) for k in range(1, 324)]
    ps += [i / 1000.0 for i in range(1, 1000)]
    ps += [0.5, prv(0.5), nxt(0.5), MIN_POSITIVE, TINY, 2.0 * TINY, 0.975, 0.025]
    return sorted(set(p for p in ps if 0.0 < p < 1.0))


def rate_grid(r, sweep):
    g = [(a, b) for a in RATES for b in RATES]
    g += [(p, 0.5) for p in sweep] + [(0.5, p) for p in sweep]
    g += [(i / 1000.0, 1.0 - i / 1000.0) for i in range(1, 1000, 7)]
    g += [(0.5, 0.5), (0.9, 0.1), (0.75, 0.25), (0.8, 0.2), (0.3, 0.05), (0.975, 0.5), (0.5, 1e-300), (0.0, 0.5),
          (1.0, 0.5), (0.5, 0.0), (0.5, 1.0)]
    for _ in range(300):
        g.append((r.unit(), r.unit()))
    for _ in range(100):
        g.append((r.log_uniform(-324.0, 0.0), r.log_uniform(-324.0, 0.0)))
    return g


def new_grid(r):
    g = [(a, b) for a in RATES for b in RATES]
    g += [(0.8, 0.2), (0.0, 0.5), (1.0, 0.5), (0.5, 0.0), (0.5, 1.0)]
    for _ in range(100):
        g.append((r.unit(), r.unit()))
    return g


def json_grid(r):
    g = [(0.8, 0.2), (0.5, 0.5), (-0.0, 0.0), (NAN, INF), (-INF, 1.0), (TINY, MIN_POSITIVE), (1.0 - pow2(-53), 1e-300)]
    g += [(x, 0.2) for x in RATES] + [(0.8, x) for x in RATES]
    for _ in range(80):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0)))
    return g


# ── the module ──

def emit():
    m = Module(MOD)
    r = Rng(0x9E2C_0402)
    seen = set()
    for args in new_grid(r):
        ins = [f(x) for x in args]
        key = wire_list(ins)
        if key in seen:
            continue
        seen.add(key)
        try:
            outs = [f(x) for x in signal_detection_new(*args)]
        except Refusal as x:
            outs = [err(x.variant)]
        m.row("perception::SignalDetection::new", "A", ins, outs)
    sweep = probit_sweep()

    def rows(fn, fun, grid):
        seen = set()
        for args in grid:
            ins = [f(x) for x in args]
            key = wire_list(ins)
            if key in seen:
                continue
            seen.add(key)
            try:
                outs = [f(fun(*args))]
            except Refusal as x:
                outs = [err(x.variant)]
            m.row(fn, "C", ins, outs)

    rows("perception::d_prime", d_prime, rate_grid(r, sweep))
    rows("perception::criterion_c", criterion_c, rate_grid(r, sweep))
    enumrows.table_rows(m, MOD, "GestaltPrinciple", "relative_strength")
    structrows.to_json_rows(m, MOD, "SignalDetection", json_grid(r))
    structrows.from_json_rows(m, MOD, "SignalDetection", r)
    enumrows.json_rows(m, MOD, "GestaltPrinciple")
    return m


def sources():
    return [("src/perception_data.cyr", datafile.source(MOD, ENUMS))]
