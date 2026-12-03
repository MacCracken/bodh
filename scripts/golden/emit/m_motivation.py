"""`motivation.tsv` (M5 part 3): Rust 1.1.0's src/motivation.rs, transcribed statement for statement and evaluated in
binary64 (port plan §3.1) on emit/model.py's validators. validate.py re-derives every row from its own reading of the
source.

Rows, each fn with one class (port plan §6); nothing here calls a transcendental:
- `motivation::BasicNeeds::satisfaction` the three needs → f: (B), `::most_deprived` → e:NeedType (A);
- `motivation::predict_motivation` the three needs → e:MotivationType (A);
- `motivation::relative_autonomy_index` four f: → f: or E: (B);
- `motivation::expectancy_value` f:expectancy f:value → f: or E: (B);
- `motivation::TaskValue::net_value` the four fields → f: (B);
- `motivation::flow_state` f:challenge f:skill → f: or E: (B), `::classify_flow_channel` → e:FlowChannel (A);
- `motivation::goal_gradient` f:progress f:base f:gradient → f: or E: (B);
- `motivation::BasicNeeds` and `::TaskValue` `to_json` / `from_json` (A, emit/structrows.py), and `NeedType`,
  `MotivationType` and `FlowChannel` `to_json` / `from_json` (A, emit/enumrows.py).
The grid: 1.1.0's own test cases and bench inputs; the 16 edges at each argument with the others typical; every tie
and NaN case of most_deprived; predict_motivation at each band's lower bound (0.15, 0.3, 0.45, 0.6, 0.8) from both
sides, the needs' mean found to land on the bound exactly, six ulps either way; classify_flow_channel at 0.5 from both
sides; the [0, 1] and [0, 1) ranges at their ends; and seeded calls, with full 53-bit significands alongside
`Rng.uniform`'s (which carry at most 52 below ½, so a sum of three of them never rounds)."""
from pathlib import Path

from . import datafile, enumrows, structrows
from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng
from .model import EDGES, Refusal, div, nxt, prv, validate_finite, validate_non_negative, validate_unit
from .tsv import Module, bits, e, err, f, from_bits, wire_list

MOD = "motivation"
ENUMS = [("NeedType", []), ("MotivationType", []), ("FlowChannel", [])]
ROOT = Path(__file__).resolve().parents[3]
THRESHOLDS = [0.15, 0.3, 0.45, 0.6, 0.8]


# ── 1.1.0's motivation.rs ──

def satisfaction(a, c, r):
    return (a + c + r) / 3.0


def most_deprived(a, c, r):
    if a <= c and a <= r:
        return "Autonomy"
    if c <= r:
        return "Competence"
    return "Relatedness"


def predict_motivation(a, c, r):
    sat = satisfaction(a, c, r)
    if sat < 0.15:
        return "Amotivation"
    if sat < 0.3:
        return "ExternalRegulation"
    if sat < 0.45:
        return "IntrojectedRegulation"
    if sat < 0.6:
        return "IdentifiedRegulation"
    if sat < 0.8:
        return "IntegratedRegulation"
    return "IntrinsicMotivation"


def relative_autonomy_index(intrinsic, identified, introjected, external):
    for x in (intrinsic, identified, introjected, external):
        validate_finite(x)
    return 2.0 * intrinsic + identified - introjected - 2.0 * external


def expectancy_value(expectancy, value):
    validate_unit(expectancy)
    validate_finite(value)
    return expectancy * value


def net_value(intrinsic, attainment, utility, cost):
    return (intrinsic + attainment + utility) / 3.0 - cost


def flow_state(challenge, skill):
    validate_finite(challenge)
    validate_finite(skill)
    if not (0.0 <= challenge <= 1.0):
        raise Refusal("InvalidParameter")
    if not (0.0 <= skill <= 1.0):
        raise Refusal("InvalidParameter")
    match_factor = 1.0 - abs(challenge - skill)
    intensity = (challenge + skill) / 2.0
    return match_factor * intensity


def classify_flow_channel(challenge, skill):
    high_challenge = challenge >= 0.5
    high_skill = skill >= 0.5
    if high_challenge and high_skill:
        return "Flow"
    if high_challenge:
        return "Anxiety"
    if high_skill:
        return "Boredom"
    return "Apathy"


def goal_gradient(progress, base, gradient):
    validate_finite(progress)
    validate_non_negative(base)
    validate_non_negative(gradient)
    if not (0.0 <= progress < 1.0):
        raise Refusal("InvalidParameter")
    boost = div(gradient * progress, 1.0 - progress + 1e-6)
    return base * (1.0 + boost)


# ── grids ──

def steps(x, k):
    """x moved by −k … k ulps."""
    out = [x]
    lo = hi = x
    for _ in range(k):
        lo, hi = prv(lo) if lo != 0.0 else -TINY, nxt(hi) if hi != 0.0 else TINY
        out += [lo, hi]
    return out


def full(r, lo, hi):
    """A seeded value in about [lo, hi] with a full 53-bit significand."""
    return r.uniform(lo, hi) * 0.7853981633974483 / 0.7853981633974484


def per_position(base, values):
    out = []
    for pos in range(len(base)):
        for x in values:
            b = list(base)
            b[pos] = x
            out.append(tuple(b))
    return out


UNIT = [-1.0, -TINY, -0.0, 0.0, TINY, 0.5, prv(0.5), nxt(0.5), prv(1.0), 1.0, nxt(1.0), 2.0]


def band_points():
    """Needs whose mean lands on each band's lower bound exactly, and on its neighbours: (t, t, x) with x stepped
    across the value that makes (t + t + x) / 3 = t, and (x, x, x) for x around t."""
    out = []
    for t in THRESHOLDS:
        for x in steps(t, 6):
            out.append((x, x, x))
            out.append((t, t, x))
            out.append((x, t, t))
        hit = [x for x in steps(t, 40) if satisfaction(t, t, x) == t]
        for x in hit[:3]:
            out += [(t, t, y) for y in steps(x, 3)]
        # (0, 0, s) sums to s exactly: the sums s whose third is t (0.8 has no (t, t, x) that lands on it), and beside
        sums = sorted(s for s in steps(3.0 * t, 80) if s / 3.0 == t)
        for s in sums[:1] + sums[-1:]:
            out += [(0.0, 0.0, y) for y in steps(s, 3)]
    return out


def needs_grid(r):
    g = [(0.8, 0.6, 0.7), (0.9, 0.2, 0.5), (0.9, 0.9, 0.9), (0.05, 0.05, 0.05)]
    g += [(x, x, x) for x in (0.14, 0.15, 0.30, 0.45, 0.60, 0.80)]
    g += per_position((0.5, 0.3, 0.7), EDGES + UNIT)
    vals = [NAN, -0.0, 0.0, 0.2, 0.5, 1.0]
    g += [(a, c, x) for a in vals for c in vals for x in vals]          # every tie and NaN order of most_deprived
    g += band_points()
    # model 2's gaps: ±∞ needs; finite sums that overflow (one only in this order); means that underflow ÷ 3; a
    # subnormal mean; an exact mean of 0.8's binary64 whose rounded mean falls below it
    b08 = bits(0.8)
    g += [(INF, -INF, 0.5), (MAXF, MAXF, 0.0), (-MAXF, -MAXF, 0.0), (MAXF, MAXF, -MAXF), (TINY, 0.0, 0.0),
          (-TINY, 0.0, 0.0), (MIN_POSITIVE, 0.0, 0.0), (from_bits(b08 - 3), from_bits(b08), from_bits(b08 + 3))]
    for _ in range(300):
        g.append((r.unit(), r.unit(), r.unit()))
    for _ in range(300):
        g.append((full(r, 0.0, 1.0), full(r, 0.0, 1.0), full(r, 0.0, 1.0)))
    for _ in range(80):
        g.append(tuple(r.signed_log_uniform(-300.0, 308.0) for _ in range(3)))
    return g


def rai_grid(r):
    g = [(5.0, 4.0, 2.0, 1.0), (1.0, 2.0, 4.0, 5.0), (3.0, 2.0, 1.0, 0.0)]
    g += per_position((3.0, 2.0, 1.0, 0.5), EDGES)
    for pos in range(4):                            # check order: a bad score and a later one
        d = [1.0, 2.0, 3.0, 4.0]
        d[pos] = NAN
        for later in range(pos + 1, 4):
            d2 = list(d)
            d2[later] = INF
            g.append(tuple(d2))
    g += [(MAXF, MAXF, 0.0, 0.0), (-MAXF, 0.0, 0.0, MAXF), (MAXF, 0.0, -MAXF, -MAXF), (1e308, 1e308, 0.0, 0.0)]
    # model 2's gaps: ±0 indices; +∞ − +∞ (Ok(NaN), no finite_result); finite terms whose sum overflows
    g += [(0.0, 0.0, 0.0, 0.0), (-0.0, -0.0, 0.0, 0.0), (MAXF, 0.0, 0.0, MAXF), (5e307, 1e308, 0.0, 0.0)]
    for _ in range(300):
        g.append(tuple(r.uniform(1.0, 7.0) for _ in range(4)))
    for _ in range(200):
        g.append(tuple(full(r, 1.0, 7.0) for _ in range(4)))
    return g


def ev_grid(r):
    g = [(0.8, 10.0), (0.0, 10.0), (0.7, 8.0), (-0.5, -2.0), (0.5, -2.0)]
    g += [(a, b) for a in EDGES + UNIT for b in EDGES]
    for _ in range(300):
        g.append((r.unit(), r.uniform(-10.0, 10.0)))
    for _ in range(200):
        g.append((full(r, 0.0, 1.0), full(r, -10.0, 10.0)))
    return g


def task_grid(r):
    g = [(0.8, 0.6, 0.4, 0.3), (0.3, 0.3, 0.3, 0.8), (0.8, 0.6, 0.4, 0.2)]
    g += per_position((0.8, 0.6, 0.4, 0.3), EDGES)
    g += [(MAXF, MAXF, MAXF, 0.0), (MAXF, MAXF, 0.0, -MAXF), (0.1, 0.1, 0.1, 0.1), (-0.0, -0.0, -0.0, 0.0)]
    # model 2's gaps: a mean equal to the cost (+0.0), ∞ − ∞ (NaN), a sum whose ÷ 3 underflows to −0.0
    g += [(0.5, 0.5, 0.5, 0.5), (INF, 0.0, 0.0, INF), (-TINY, 0.0, 0.0, 0.0)]
    for _ in range(300):
        g.append(tuple(r.unit() for _ in range(4)))
    for _ in range(300):
        g.append(tuple(full(r, 0.0, 1.0) for _ in range(4)))
    return g


def flow_grid(r):
    g = [(0.9, 0.9), (0.8, 0.8), (0.8, 0.2), (0.1, 0.1), (-0.1, 0.5), (0.5, 1.5), (0.8, 0.6), (0.7, 0.8),
         (0.2, 0.8), (0.2, 0.2), (0.5, 1.0)]
    vals = EDGES + UNIT + steps(0.5, 4)
    g += [(a, b) for a in vals for b in vals]
    for _ in range(300):
        g.append((r.unit(), r.unit()))
    for _ in range(300):
        g.append((full(r, 0.0, 1.0), full(r, 0.0, 1.0)))
    return g


def gradient_grid(r):
    g = [(0.2, 1.0, 1.0), (0.8, 1.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (-0.1, 1.0, 1.0), (0.9, 1.0, -1.0),
         (0.5, -1.0, 1.0), (0.5, 1.0, 1.0), (0.7, 1.0, 1.5)]
    g += per_position((0.5, 1.0, 1.5), EDGES + UNIT)
    for pos in range(3):                            # check order
        d = [0.5, 1.0, 1.5]
        d[pos] = NAN
        for later in range(pos + 1, 3):
            d2 = list(d)
            d2[later] = -1.0
            g.append(tuple(d2))
    g += [(p, 1.0, 1.0) for p in (1.0, prv(1.0), prv(prv(1.0)), 1.0 - 1e-6, 1.0 - 2e-6, 0.999)]
    g += [(prv(1.0), MAXF, MAXF), (0.5, MAXF, MAXF), (prv(1.0), 1.0, MAXF), (0.5, 0.0, MAXF), (0.5, MAXF, 0.0)]
    # model 2's gaps: a bad base or gradient with progress out of range too (check order), and a boost that overflows
    # against a ±0 base (0 × ∞ = NaN)
    g += [(2.0, NAN, 1.0), (0.5, -1.0, -1.0), (2.0, -1.0, 1.0), (2.0, 1.0, INF), (1.0, 1.0, -1.0),
          (prv(1.0), 0.0, 1e303), (prv(1.0), -0.0, 1e303)]
    for _ in range(300):
        g.append((r.unit(), r.uniform(0.0, 5.0), r.uniform(0.0, 3.0)))
    for _ in range(200):
        g.append((full(r, 0.0, 1.0), full(r, 0.0, 5.0), full(r, 0.0, 3.0)))
    return g


def json_needs_grid(r):
    g = [(0.7, 0.5, 0.8), (0.0, -0.0, NAN), (INF, -INF, 1e-7), (TINY, MIN_POSITIVE, MAXF)]
    for _ in range(60):
        g.append(tuple(r.signed_log_uniform(-310.0, 308.0) for _ in range(3)))
    return g


def json_task_grid(r):
    g = [(0.8, 0.6, 0.4, 0.2), (0.0, -0.0, NAN, INF), (-INF, 1e-7, TINY, MAXF)]
    for _ in range(60):
        g.append(tuple(r.signed_log_uniform(-310.0, 308.0) for _ in range(4)))
    return g


# ── the module ──

def emit():
    m = Module(MOD)
    r = Rng(0x9E2C_0503)

    def rows(fn, cls, fun, grid, outs_of):
        seen = set()
        for args in grid:
            ins = [f(x) for x in args]
            key = wire_list(ins)
            if key in seen:
                continue
            seen.add(key)
            try:
                outs = outs_of(fun(*args))
            except Refusal as x:
                outs = [err(x.variant)]
            m.row(fn, cls, ins, outs)

    one = lambda y: [f(y)]                                                 # noqa: E731
    ng = needs_grid(r)
    rows("motivation::BasicNeeds::satisfaction", "B", satisfaction, ng, one)
    rows("motivation::BasicNeeds::most_deprived", "A", most_deprived, ng, lambda y: [e("NeedType", y)])
    rows("motivation::predict_motivation", "A", predict_motivation, ng, lambda y: [e("MotivationType", y)])
    rows("motivation::relative_autonomy_index", "B", relative_autonomy_index, rai_grid(r), one)
    rows("motivation::expectancy_value", "B", expectancy_value, ev_grid(r), one)
    rows("motivation::TaskValue::net_value", "B", net_value, task_grid(r), one)
    fg = flow_grid(r)
    rows("motivation::flow_state", "B", flow_state, fg, one)
    rows("motivation::classify_flow_channel", "A", classify_flow_channel, fg, lambda y: [e("FlowChannel", y)])
    rows("motivation::goal_gradient", "B", goal_gradient, gradient_grid(r), one)
    structrows.to_json_rows(m, MOD, "BasicNeeds", json_needs_grid(r))
    structrows.from_json_rows(m, MOD, "BasicNeeds", r)
    structrows.to_json_rows(m, MOD, "TaskValue", json_task_grid(r))
    structrows.from_json_rows(m, MOD, "TaskValue", r)
    enumrows.json_rows(m, MOD, "NeedType")
    enumrows.json_rows(m, MOD, "MotivationType")
    enumrows.json_rows(m, MOD, "FlowChannel")
    return m


def sources():
    return [("src/motivation_data.cyr", datafile.source(MOD, ENUMS))]
