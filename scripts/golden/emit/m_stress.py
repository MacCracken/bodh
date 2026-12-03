"""`stress.tsv` (M5 part 2): Rust 1.1.0's src/stress.rs, transcribed statement for statement and evaluated in binary64
(port plan §3.1) on emit/model.py's validators and the correctly rounded exp. validate.py re-derives every row from its
own reading of the source.

Rows, each fn with one class (port plan §6):
- `stress::stress_intensity` e:PrimaryAppraisal, the three SecondaryAppraisal fields → f: or E: (B);
- `stress::CopingStrategy::average_effectiveness` e: → f: (A, the generated table);
- `stress::coping_effectiveness` e:CopingStrategy f:controllability → f: or E: (B);
- `stress::resource_depletion` f:initial f:stress f:duration f:rate → f: or E: (C: the correctly rounded exp);
- `stress::stress_performance` f:stress f:optimal f:spread f:peak → f: or E: (B: `powi(x, 2)` is x · x, plan D5);
- `stress::burnout_risk` f:intensity f:duration f:resilience → f: or E: (C);
- `stress::SecondaryAppraisal::to_json` / `::from_json` (A, emit/structrows.py), `stress::PrimaryAppraisal` and
  `stress::CopingStrategy` `to_json` / `from_json` (A, emit/enumrows.py).
The grid: 1.1.0's own test cases and bench inputs; the 16 edges at each argument with the others typical, and a cross
of the eight that matter; each clamp from both sides; the coping crossover at controllability 0.5 and the range's ends,
a few ulps either way; stress_performance at a zero performance (deviation = ±spread) and its NaN from 0 · ∞; the
exponents that underflow exp; and seeded calls over each function's study range."""
from pathlib import Path

import rustsrc
from . import datafile, enumrows, structrows
from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng
from .model import EDGES, Refusal, div, exp, finite_result, nxt, prv, validate_finite, validate_non_negative, \
    validate_positive
from .tsv import Module, e, err, f, wire_list

MOD = "stress"
ENUMS = [("PrimaryAppraisal", [], [], [("stress_intensity", "threat_level")]),
         ("CopingStrategy", ["average_effectiveness"])]
ROOT = Path(__file__).resolve().parents[3]
PRIMARY = rustsrc.enum_variants(ROOT, MOD, "PrimaryAppraisal")
THREAT = rustsrc.fn_match_table(ROOT, MOD, "stress_intensity", "threat_level", "PrimaryAppraisal")
STRATEGIES = rustsrc.enum_variants(ROOT, MOD, "CopingStrategy")
AVERAGE = rustsrc.method_table(ROOT, MOD, "CopingStrategy", "average_effectiveness")


# ── 1.1.0's stress.rs ──

def stress_intensity(primary, control, resources, efficacy):
    validate_finite(control)
    validate_finite(resources)
    validate_finite(efficacy)
    threat_level = THREAT[primary]
    coping = (S.rust_clamp(control, 0.0, 1.0) + S.rust_clamp(resources, 0.0, 1.0)
              + S.rust_clamp(efficacy, 0.0, 1.0)) / 3.0
    return threat_level * (1.0 - coping)


def coping_effectiveness(strategy, c):
    validate_finite(c)
    if not (0.0 <= c <= 1.0):
        raise Refusal("InvalidParameter")
    fit_peak = AVERAGE["ProblemFocused"]
    if strategy == "ProblemFocused":
        peak, fit = fit_peak, 0.5 + 0.5 * c
    elif strategy == "EmotionFocused":
        peak, fit = fit_peak, 0.5 + 0.5 * (1.0 - c)
    elif strategy == "SocialSupport":
        peak, fit = AVERAGE[strategy], 0.8
    else:
        peak, fit = AVERAGE[strategy], 0.3 + 0.4 * (1.0 - c)
    return S.rust_clamp(peak * fit, 0.0, 1.0)


def resource_depletion(initial, stress, duration, rate):
    validate_positive(initial)
    validate_finite(stress)
    validate_non_negative(duration)
    validate_positive(rate)
    effective_rate = rate * S.rust_clamp(stress, 0.0, 1.0)
    return finite_result(initial * exp(-effective_rate * duration))


def stress_performance(stress, optimal, spread, peak):
    validate_finite(stress)
    validate_finite(optimal)
    validate_positive(spread)
    validate_finite(peak)
    deviation = stress - optimal
    q = div(deviation, spread)
    perf = peak * (1.0 - q * q)                         # math::powi(q, 2) is q · q (plan D5)
    return S.rust_max(perf, 0.0)


def burnout_risk(intensity, duration, resilience):
    validate_finite(intensity)
    validate_non_negative(duration)
    validate_positive(resilience)
    exposure = div(S.rust_max(intensity, 0.0) * duration, resilience)
    return S.rust_clamp(1.0 - exp(-exposure), 0.0, 1.0)


# ── grids ──

def steps(x, k):
    """x moved by −k … k ulps."""
    out = [x]
    lo = hi = x
    for _ in range(k):
        lo, hi = prv(lo) if lo != 0.0 else -TINY, nxt(hi) if hi != 0.0 else TINY
        out += [lo, hi]
    return out


CLAMP01 = [-1.0, -TINY, -0.0, 0.0, TINY, 0.5, prv(1.0), 1.0, nxt(1.0), 3.0]


def full(r, lo, hi):
    """A seeded value in about [lo, hi] with a full 53-bit significand: Rng.uniform's carry at most 52, which keeps
    sums of three in [0, 1] and 1 − c exact, so a reordering of them never meets a rounding."""
    return r.uniform(lo, hi) * 0.7853981633974483 / 0.7853981633974484
EIGHT = [NAN, INF, -INF, -0.0, 0.0, TINY, 1.0, MAXF]


def per_position(base, values):
    """base with each position in turn set to each value."""
    out = []
    for pos in range(len(base)):
        for x in values:
            b = list(base)
            b[pos] = x
            out.append(tuple(b))
    return out


def intensity_grid(r):
    g = [("Irrelevant", 0.5, 0.5, 0.5), ("Threat", 0.1, 0.1, 0.1), ("Threat", 0.9, 0.9, 0.9),
         ("Challenge", 0.5, 0.5, 0.5), ("HarmLoss", 3.0, 0.0, 0.0), ("Threat", 0.3, 0.3, 0.3),
         ("Threat", 0.3, 0.4, 0.5),
         ("HarmLoss", 0.1, 0.2, 0.3), ("Threat", -0.0, -0.0, -0.0)]   # model 2's gaps: the sum's order, a −0.0 sum
    for p in PRIMARY:
        g += [(p,) + t for t in per_position((0.5, 0.25, 0.75), EDGES + CLAMP01)]
        g += [(p, a, b, c) for a in CLAMP01[:6] for b in (0.0, 1.0, 0.5) for c in (-0.0, 1.0)]
    for pos in range(3):                            # check order: a bad field and a later one
        d = [0.1, 0.2, 0.3]
        d[pos] = NAN
        for later in range(pos + 1, 3):
            d2 = list(d)
            d2[later] = INF
            g.append(("Threat",) + tuple(d2))
    for _ in range(400):
        g.append((PRIMARY[r.int(0, len(PRIMARY) - 1)], r.uniform(-0.5, 1.5), r.uniform(-0.5, 1.5),
                  r.uniform(-0.5, 1.5)))
    for _ in range(400):                            # full significands: the sum's rounding order shows
        g.append((PRIMARY[r.int(0, len(PRIMARY) - 1)], full(r, 0.0, 1.0), full(r, 0.0, 1.0), full(r, 0.0, 1.0)))
    return g


def coping_grid(r):
    cs = [NAN, INF, -INF, -1.0, -TINY, -0.0, 0.0, TINY, 0.1, 0.25, 0.3, 0.4, 0.6, 0.7, 0.75,
          0.9, prv(1.0), 1.0, nxt(1.0), 2.0, MAXF, -MAXF]
    cs += steps(0.5, 6)                             # the problem-/emotion-focused crossover
    cs += [5e-05]                                   # model 2's gap: EmotionFocused's 0.5 + 0.5(1 − c) is not 1 − 0.5c
    g = [(s, c) for s in STRATEGIES for c in cs]
    for _ in range(200):
        g.append((STRATEGIES[r.int(0, len(STRATEGIES) - 1)], r.unit()))
    for _ in range(300):                            # full significands: 1 − c rounds
        g.append((STRATEGIES[r.int(0, len(STRATEGIES) - 1)], full(r, 0.0, 1.0)))
    return g


def depletion_grid(r):
    g = [(1.0, 0.0, 10.0, 0.5), (1.0, 0.8, 1.0, 0.5), (1.0, 0.8, 5.0, 0.5), (1.0, 1.0, 1.0, 1.0), (1.0, 0.6, 4.0, 0.1)]
    g += per_position((1.0, 0.6, 4.0, 0.1), EDGES + CLAMP01)
    g += [(a, b, c, d) for a in EIGHT for b in EIGHT for c in EIGHT for d in EIGHT]
    for x in (700.0, 745.0, 746.0, 1e10, 1e300):     # the exponent past exp's underflow: 0
        g.append((1.0, 1.0, x, 1.0))
        g.append((MAXF, 1.0, x, 1.0))
    for _ in range(400):
        g.append((r.uniform(0.1, 10.0), r.uniform(-0.2, 1.2), r.uniform(0.0, 50.0), r.uniform(0.01, 2.0)))
    for _ in range(200):
        g.append((full(r, 0.1, 10.0), full(r, 0.0, 1.0), full(r, 0.0, 50.0), full(r, 0.01, 2.0)))
    for _ in range(100):
        g.append((r.log_uniform(-300.0, 300.0), r.signed_log_uniform(-5.0, 5.0), r.log_uniform(-300.0, 300.0),
                  r.log_uniform(-300.0, 300.0)))
    return g


def performance_grid(r):
    g = [(0.5, 0.5, 0.5, 1.0), (0.0, 0.5, 0.5, 1.0), (1.0, 0.5, 0.5, 1.0), (0.3, 0.5, 0.5, 1.0)]
    g += per_position((0.3, 0.5, 0.5, 1.0), EDGES)
    g += [(a, b, c, d) for a in EIGHT for b in EIGHT for c in EIGHT for d in EIGHT]
    for sp in (0.5, 0.3, 1.0, 0.25):               # deviation = ±spread: performance 0 exactly, an ulp either way
        for s in steps(0.5 + sp, 3) + steps(0.5 - sp, 3):
            g.append((s, 0.5, sp, 1.0))
    g += [(MAXF, -MAXF, 1.0, 0.0), (MAXF, -MAXF, 1.0, -1.0), (1.0, 0.0, TINY, 0.0), (1.0, 0.0, TINY, 2.0),
          (0.5, 0.5, 0.5, -1.0), (0.5, 0.5, 0.5, -0.0), (0.0, 0.5, 0.5, -0.0)]
    # model 2's gaps: a negative peak beyond the spread (Ok, positive); −0.0 performances floored to +0.0; a square
    # that underflows to a subnormal
    g += [(2.0, 0.5, 0.5, -1.0), (1.0, 0.5, 0.5, -1.0), (2.0, 0.5, 0.5, 0.0), (1e-160, 0.0, 1.0, 1.0)]
    for _ in range(400):
        g.append((r.unit(), r.unit(), r.uniform(0.05, 1.0), r.uniform(0.0, 2.0)))
    for _ in range(200):
        g.append((full(r, 0.0, 1.0), full(r, 0.0, 1.0), full(r, 0.05, 1.0), full(r, 0.0, 2.0)))
    return g


def burnout_grid(r):
    g = [(1.0, 1.0, 1.0), (0.0, 10.0, 1.0), (0.8, 1.0, 1.0), (0.8, 10.0, 1.0), (0.8, 5.0, 0.5), (0.8, 5.0, 5.0),
         (0.7, 5.0, 1.0)]
    g += [(a, b, c) for a in EDGES for b in EDGES for c in EDGES]
    g += [(-0.0, 1.0, 1.0), (-1.0, 5.0, 1.0), (1.0, 40.0, 1.0), (1.0, 1000.0, 1.0), (MAXF, MAXF, TINY),
          (TINY, TINY, MAXF), (1.0, 1.0, MAXF), (1.0, 720.0, 1.0)]   # model 2's gap: exp(−720) is subnormal
    for _ in range(400):
        g.append((r.uniform(-0.2, 1.2), r.uniform(0.0, 20.0), r.uniform(0.1, 5.0)))
    for _ in range(200):
        g.append((full(r, 0.0, 1.0), full(r, 0.0, 20.0), full(r, 0.1, 5.0)))
    return g


def json_secondary_grid(r):
    g = [(0.7, 0.5, 0.8), (0.0, -0.0, NAN), (INF, -INF, 1e-7), (TINY, MIN_POSITIVE, MAXF)]
    for _ in range(60):
        g.append(tuple(r.signed_log_uniform(-310.0, 308.0) for _ in range(3)))
    return g


# ── the module ──

def emit():
    m = Module(MOD)
    r = Rng(0x9E2C_0502)

    def rows(fn, cls, fun, grid, ins_of):
        seen = set()
        for args in grid:
            ins = ins_of(args)
            key = wire_list(ins)
            if key in seen:
                continue
            seen.add(key)
            try:
                outs = [f(fun(*args))]
            except Refusal as x:
                outs = [err(x.variant)]
            m.row(fn, cls, ins, outs)

    fl = lambda a: [f(x) for x in a]                                       # noqa: E731
    rows("stress::stress_intensity", "B", stress_intensity, intensity_grid(r),
         lambda a: [e("PrimaryAppraisal", a[0])] + [f(x) for x in a[1:]])
    enumrows.table_rows(m, MOD, "CopingStrategy", "average_effectiveness")
    rows("stress::coping_effectiveness", "B", coping_effectiveness, coping_grid(r),
         lambda a: [e("CopingStrategy", a[0]), f(a[1])])
    rows("stress::resource_depletion", "C", resource_depletion, depletion_grid(r), fl)
    rows("stress::stress_performance", "B", stress_performance, performance_grid(r), fl)
    rows("stress::burnout_risk", "C", burnout_risk, burnout_grid(r), fl)
    structrows.to_json_rows(m, MOD, "SecondaryAppraisal", json_secondary_grid(r))
    structrows.from_json_rows(m, MOD, "SecondaryAppraisal", r)
    enumrows.json_rows(m, MOD, "PrimaryAppraisal")
    enumrows.json_rows(m, MOD, "CopingStrategy")
    return m


def sources():
    return [("src/stress_data.cyr", datafile.source(MOD, ENUMS))]
