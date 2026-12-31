"""`learning.tsv` (M2 part 2): Rust 1.1.0's src/learning.rs, transcribed statement for statement and evaluated in
binary64 (port plan §3.1) on emit/model.py's validators and correctly rounded primitives. validate.py re-derives every
row from its own reading of the source.

Rows, each fn with one class (port plan §6):
- `learning::ebbinghaus_forgetting` f:time f:stability, and `ebbinghaus_forgetting_full` f:strength f:time
  f:stability (C);
- `learning::spaced_repetition_interval` i:repetition f:ease (C). `repetition` is a u32, so every row's is in
  [0, 2³²). 1.1.0 saturates the exponent `repetition − 1` at i32::MAX, and its `powi` is the correctly rounded pow
  (plan D5, ADR 0002 row 11);
- `learning::power_law_of_practice` i:trial f:initial_time f:learning_rate (C), `trial` a u32;
- `learning::rescorla_wagner` f:alpha f:beta f:lambda f:total_v (B);
- `learning::ReinforcementSchedule::extinction_resistance` e: → f: (A), and the enum's `to_json` / `from_json` (A,
  emit/enumrows.py).
Each fn's grid: its arguments over the 16 edges (crossed in full up to three arguments; rescorla_wagner crosses each
pair with the other held), 1.1.0's own test cases (rescorla_wagner's closed-form and blocking runs step by step), the
branch points ±1 ulp (exp's underflow to the subnormals and to 0; the exponent's saturation at 2³¹; pow's overflow and
underflow thresholds), and 300 or more seeded calls."""
from . import datafile, enumrows, model
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng, pow2
from .model import (EDGES, around, exp_neg_quotient, finite_result, nxt, powf, powi, prv, validate_finite,
                    validate_non_negative, validate_positive, validate_unit, Refusal)
from .tsv import Module, f, i

MOD = "learning"
ENUMS = [("ReinforcementSchedule", ["extinction_resistance"])]
I32_MAX = (1 << 31) - 1


# ── 1.1.0's learning.rs ──

def ebbinghaus_forgetting(time, stability):
    validate_non_negative(time)
    validate_positive(stability)
    return exp_neg_quotient(time, stability)                # exp(-time / stability), ADR 0005


def ebbinghaus_forgetting_full(strength, time, stability):
    validate_finite(strength)
    retention = ebbinghaus_forgetting(time, stability)
    return strength * retention


def spaced_repetition_interval(repetition, ease):
    validate_positive(ease)
    if repetition == 0:
        raise Refusal("InvalidParameter")
    base = 1.0
    exponent = min(repetition - 1, I32_MAX)            # i32::try_from(repetition - 1).unwrap_or(i32::MAX)
    return finite_result(base * powi(ease, exponent))


def power_law_of_practice(trial, initial_time, learning_rate):
    if trial == 0:
        raise Refusal("InvalidParameter")
    validate_positive(initial_time)
    validate_positive(learning_rate)
    return initial_time * powf(float(trial), -learning_rate)


def rescorla_wagner(alpha, beta, lam, total_v):
    validate_unit(alpha)
    validate_unit(beta)
    validate_finite(lam)
    validate_finite(total_v)
    return finite_result(alpha * beta * (lam - total_v))


# ── grids ──

EXP_EDGES = [708.3964185322641, 745.1332191019411, 744.4400719213812, 709.782712893384, 1.0, 0.5, pow2(-53), pow2(-54),
             TINY, 1e-300]


def ebbinghaus_grid(r):
    g = [(x, y) for x in EDGES for y in EDGES]
    g += [(0.0, 1.0), (1.0, 1.0), (1.0, 2.0), (2.0, 2.0), (5.0, 2.0)]
    # −t / S where exp leaves the normals, reaches its last subnormal and rounds to 0; and near 0, where exp nears 1.
    for q in EXP_EDGES:
        for t in around(q):
            for s in (1.0, 2.0, 0.5):
                g.append((t * s, s))
    g += [(MAXF, TINY), (MAXF, MIN_POSITIVE), (TINY, MAXF), (MIN_POSITIVE, 3.0)]
    for _ in range(300):
        g.append((r.log_uniform(-3.0, 4.0), r.log_uniform(-2.0, 4.0)))
    for _ in range(300):
        g.append((r.log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0)))
    own = Rng(0x2110001)        # 2.1.1's rows, on a stream of their own so that the others stay: t / S from 0 to past
    for _ in range(300):        # exp's underflow, where its remainder counts most, at any S
        s = own.log_uniform(-320.0, 304.0)
        g.append((own.uniform(0.0, 760.0) * s, s))
    return g


def ebbinghaus_full_grid(r):
    g = [(x, y, z) for x in EDGES for y in EDGES for z in EDGES]
    g += [(0.8, 0.0, 1.0)]
    for st in (1.0, -0.0, 0.8, MAXF, -2.5):
        for q in EXP_EDGES:
            for t in around(q):
                g.append((st, t, 1.0))
    for _ in range(300):
        g.append((r.uniform(0.0, 1.5), r.log_uniform(-3.0, 4.0), r.log_uniform(-2.0, 4.0)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0)))
    return g


REPS = [0, 1, 2, 3, 10, 775, 776, 777, 1024, 1025, 1075, 1076, I32_MAX, 1 << 31, (1 << 31) + 1, (1 << 31) + 2,
        3000000000, (1 << 32) - 1]


def spaced_grid(r):
    g = [(n, x) for n in REPS for x in EDGES]
    # ease near 1, where the exponent's saturation at i32::MAX shows: (1 + 2^-52)^(2^31 − 1) and ^(2^31) differ.
    for x in around(1.0) + [nxt(nxt(1.0)), prv(prv(1.0)), 1.0 + pow2(-40), 1.0 - pow2(-40), 1.0 + pow2(-30)]:
        g += [(n, x) for n in REPS]
    # pow's overflow (2.5^774 is finite, 2.5^775 is not; 2^1023, 2^1024) and underflow (0.5^1074, and 0.5^1075 a tie
    # to 0).
    for n, x in [(775, 2.5), (776, 2.5), (777, 2.5), (1024, 2.0), (1025, 2.0), (1075, 0.5), (1076, 0.5),
                 (1074, 0.5), (1023, 2.0)]:
        g += [(n, y) for y in around(x)]
    g += [(1, 2.5), (2, 2.5), (3, 2.5), (1 << 31, 2.5), (3000000000, 2.5), ((1 << 32) - 1, 2.5), (776, 2.5),
          ((1 << 32) - 1, 1.0), ((1 << 32) - 1, 0.5)]
    for _ in range(300):
        g.append((r.int(1, 30), r.uniform(1.3, 3.0)))
    for _ in range(100):
        g.append((r.int(1, (1 << 32) - 1), r.log_uniform(-3.0, 3.0)))
    for _ in range(100):
        g.append((r.int(1, 2000), r.uniform(0.9, 1.1)))
    return g


TRIALS = [0, 1, 2, 3, 10, 25, 1000, 1 << 31, (1 << 32) - 1]


def power_law_grid(r):
    g = [(n, a, b) for n in TRIALS for a in EDGES for b in EDGES]
    g += [(1, 10.0, 0.3), (10, 10.0, 0.3), (25, 10.0, 0.4)]
    for _ in range(300):
        g.append((r.int(1, 1000), r.uniform(1.0, 60.0), r.uniform(0.1, 0.6)))
    for _ in range(100):
        g.append((r.int(1, (1 << 32) - 1), r.log_uniform(-300.0, 308.0), r.log_uniform(-300.0, 3.0)))
    return g


UNIT_EDGES = [0.0, -0.0, TINY, -TINY, MIN_POSITIVE, 0.5, prv(1.0), 1.0, nxt(1.0), 2.0, -1.0, NAN, INF, -INF]


def rescorla_grid(r):
    g = [(a, b, 1.0, 0.0) for a in UNIT_EDGES for b in UNIT_EDGES]
    for a, b in [(0.5, 0.5), (0.0, 1.0), (1.0, 1.0), (TINY, TINY), (1.0, -0.0)]:
        g += [(a, b, lam, v) for lam in EDGES for v in EDGES]
    g += [(0.5, 0.5, 1.0, 0.0), (0.5, 0.5, 1.0, 1.0), (0.3, 1.0, 0.0, 0.8), (1.5, 1.5, 1.0, 0.0),
          (-0.1, 0.5, 1.0, 0.0), (0.5, 0.5, 1.0, 0.3)]
    # 1.1.0's closed-form and blocking tests, trial by trial: v += Δv from 0, 60 reinforced trials.
    v = 0.0
    for _ in range(60):
        g.append((0.5, 0.5, 1.0, v))
        v += rescorla_wagner(0.5, 0.5, 1.0, v)
    g.append((0.5, 0.5, 1.0, v + 0.0))
    for _ in range(300):
        g.append((r.unit(), r.unit(), 1.0 if r.next_u64() & 1 else 0.0, r.uniform(-1.0, 2.0)))
    for _ in range(100):
        g.append((r.unit(), r.unit(), r.signed_log_uniform(-300.0, 308.0), r.signed_log_uniform(-300.0, 308.0)))
    return g


# ── the module ──

def emit():
    m = Module(MOD)

    def fl(args):
        return [f(x) for x in args]

    def ch(args):
        return [i(args[0])] + [f(x) for x in args[1:]]

    r = Rng(0x1EA2_0002)
    model.rows(m, "learning::ebbinghaus_forgetting", "C", ebbinghaus_forgetting, ebbinghaus_grid(r), fl)
    model.rows(m, "learning::ebbinghaus_forgetting_full", "C", ebbinghaus_forgetting_full, ebbinghaus_full_grid(r), fl)
    model.rows(m, "learning::spaced_repetition_interval", "C", spaced_repetition_interval, spaced_grid(r), ch)
    model.rows(m, "learning::power_law_of_practice", "C", power_law_of_practice, power_law_grid(r), ch)
    enumrows.table_rows(m, MOD, "ReinforcementSchedule", "extinction_resistance")
    model.rows(m, "learning::rescorla_wagner", "B", rescorla_wagner, rescorla_grid(r), fl)
    enumrows.json_rows(m, MOD, "ReinforcementSchedule")
    return m


def sources():
    return [("src/learning_data.cyr", datafile.source(MOD, ENUMS))]
