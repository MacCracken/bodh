"""`irt.tsv` (M2 part 4): Rust 1.1.0's src/irt.rs, transcribed statement for statement and evaluated in binary64 (port
plan §3.1) on emit/model.py's validators and correctly rounded primitives. validate.py re-derives every row from its own
reading of the source.

Rows, each fn with one class (port plan §6):
- `irt::rasch_probability` f:ability f:difficulty (C);
- `irt::two_pl_probability` f:ability f:difficulty f:discrimination (C);
- `irt::three_pl_probability` f:ability f:difficulty f:discrimination f:guessing (C);
- `irt::item_information_2pl` f:ability f:difficulty f:discrimination (C);
- `irt::item_information_3pl` f:ability f:difficulty f:discrimination f:guessing (C);
- `irt::test_information_2pl` f:ability v:n, then n pairs as 2n tokens `f:difficulty f:discrimination` (C);
- `irt::ability_standard_error` f:test_info (B: 1 / √x, √ correctly rounded);
- `irt::ItemParameters::probability` and `::information` f:difficulty f:discrimination f:guessing (the struct's fields
  in order) f:ability (C);
- `irt::ItemParameters::to_json` and `::from_json` (A, emit/structrows.py).
The grid: every argument over the 16 edges (crossed in full up to three arguments; a four-argument fn crosses three and
holds the fourth), 1.1.0's own test cases (Baker's 2001 3PL table, Lord's maximum), the branch points ±1 ulp (the
logistic's exp overflow and its 1 + e^−x = 1 saturation, a² overflow, guessing's half-open [0, 1), the 3PL
information's p < 1e-15 shortcut found by bisection), and seeded calls; item lists run from empty to 64 items."""
import math

from . import model, structrows
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng
from .model import (EDGES, Refusal, around, div, exp, finite_result, nxt, prv, validate_finite, validate_positive)
from .tsv import Module, f, v

MOD = "irt"


# ── 1.1.0's irt.rs ──

def logistic(x):
    return 1.0 / (1.0 + exp(-x))


def rasch_probability(ability, difficulty):
    validate_finite(ability)
    validate_finite(difficulty)
    return logistic(ability - difficulty)


def two_pl_probability(ability, difficulty, discrimination):
    validate_finite(ability)
    validate_finite(difficulty)
    validate_positive(discrimination)
    return logistic(discrimination * (ability - difficulty))


def three_pl_probability(ability, difficulty, discrimination, guessing):
    validate_finite(ability)
    validate_finite(difficulty)
    validate_positive(discrimination)
    validate_finite(guessing)
    if not 0.0 <= guessing < 1.0:
        raise Refusal("InvalidParameter")
    p_star = logistic(discrimination * (ability - difficulty))
    return guessing + (1.0 - guessing) * p_star


def item_information_2pl(ability, difficulty, discrimination):
    p = two_pl_probability(ability, difficulty, discrimination)
    return finite_result(discrimination * discrimination * p * (1.0 - p))


def item_information_3pl(ability, difficulty, discrimination, guessing):
    p = three_pl_probability(ability, difficulty, discrimination, guessing)
    if p < 1e-15:
        return 0.0
    ratio = div(p - guessing, (1.0 - guessing) * p)
    return finite_result(discrimination * discrimination * ratio * ratio * p * (1.0 - p))


def test_information_2pl(ability, items):
    validate_finite(ability)
    total = 0.0
    for difficulty, discrimination in items:
        total += item_information_2pl(ability, difficulty, discrimination)
    return total


def ability_standard_error(test_info):
    validate_finite(test_info)
    if test_info <= 0.0:
        raise Refusal("ComputationError")
    return 1.0 / math.sqrt(test_info)


def item_probability(difficulty, discrimination, guessing, ability):          # ItemParameters::probability
    return three_pl_probability(ability, difficulty, discrimination, guessing)


def item_information(difficulty, discrimination, guessing, ability):          # ItemParameters::information
    return item_information_3pl(ability, difficulty, discrimination, guessing)


# ── grids ──

# The logistic's edges in x = a·(θ − b): e^−x overflows below −709.78…; e^−x underflows to 0 above 745.13…; 1 + e^−x
# rounds to 1 from x ≈ 36.7 (e^−x < 2^−53).
LOGISTIC_EDGES = [-709.782712893384, -709.7827128933841, 709.782712893384, 745.1332191019411, -745.1332191019411,
                  36.7368005696771, 37.42994775023705, 0.0, -0.0, 1.0, -1.0, 34.538776394910684, -34.538776394910684]
BAKER = (1.0, 1.5, 0.2)                                 # b, a, c (Baker 2001, ch. 6)
THETA_MAX = 1.1780945939828085                          # Lord's maximum for BAKER


def logistic_points():
    out = []
    for x in LOGISTIC_EDGES:
        out += around(abs(x)) if x != 0.0 else [x]
        out += [-y for y in around(abs(x))] if x != 0.0 else []
    return out


def rasch_grid(r):
    g = [(x, y) for x in EDGES for y in EDGES]
    g += [(x, 0.0) for x in logistic_points()] + [(0.0, x) for x in logistic_points()]
    g += [(1.0, 1.0), (3.0, 0.0), (-3.0, 0.0), (0.0, 1.0), (2.0, 1.0), (1.5, 0.5), (MAXF, -MAXF), (-MAXF, MAXF)]
    for _ in range(300):
        g.append((r.uniform(-4.0, 4.0), r.uniform(-3.0, 3.0)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0)))
    return g


def two_pl_grid(r):
    g = [(x, y, z) for x in EDGES for y in EDGES for z in EDGES]
    for x in logistic_points():
        g += [(x, 0.0, 1.0), (x / 2.0, 0.0, 2.0), (1.0, 1.0 - x, 1.0)]
    g += [(1.0, 1.0, 1.5), (1.5, 1.0, 0.5), (1.5, 1.0, 2.0), (1.5, 0.5, 1.0), (1.0, 0.5, 1.5), (MAXF, -MAXF, MAXF)]
    for _ in range(300):
        g.append((r.uniform(-4.0, 4.0), r.uniform(-3.0, 3.0), r.uniform(0.2, 2.5)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0)))
    return g


GUESS = [0.0, -0.0, TINY, 0.2, 0.25, 0.5, prv(1.0), 1.0, nxt(1.0), -TINY, -1.0, 2.0, NAN, INF, -INF, MIN_POSITIVE]


def three_pl_grid(r):
    g = [(x, y, z, 0.25) for x in EDGES for y in EDGES for z in EDGES]
    for c in GUESS:
        g += [(t, b, a, c) for t, b, a in [(1.0, 0.0, 1.0), (0.0, 0.0, 1.5), (-10.0, 0.0, 1.0), (10.0, 0.0, 1.0),
                                          (-800.0, 0.0, 1.0), (800.0, 0.0, 1.0), (NAN, 0.0, 1.0), (0.0, 0.0, 0.0)]]
    for x in logistic_points():
        g += [(x, 0.0, 1.0, 0.2), (x, 0.0, 1.0, 0.0)]
    g += [(-10.0, 0.0, 1.0, 0.25), (10.0, 0.0, 1.0, 0.25), (1.0, 0.5, 1.5, 0.0), (1.0, 0.0, 1.0, -0.1),
          (1.0, 0.0, 1.0, 1.0), (1.0, 0.5, 1.5, 0.25)]
    b, a, c = BAKER
    for t in (-1.0, 0.0, 2.0, 3.0, b, THETA_MAX, THETA_MAX - 0.01, THETA_MAX + 0.01):
        g.append((t, b, a, c))
    for _ in range(300):
        g.append((r.uniform(-4.0, 4.0), r.uniform(-3.0, 3.0), r.uniform(0.2, 2.5), r.uniform(0.0, 0.35)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0),
                  r.log_uniform(-310.0, 308.0), r.unit()))
    return g


SQRT_MAX = math.sqrt(MAXF)


def info_2pl_grid(r):
    g = [(x, y, z) for x in EDGES for y in EDGES for z in EDGES]
    for a in around(SQRT_MAX) + around(2.0 * SQRT_MAX) + [1e200, 1e154, 1e155]:  # a² near and past overflow
        g += [(0.0, 0.0, a), (0.5, 0.0, a), (1e-150, 0.0, a), (1e-300, 0.0, a)]
    g += [(1.0, 1.0, 1.5), (3.0, 1.0, 1.5), (0.0, 0.0, 2.0), (0.0, 0.0, 0.5), (0.0, 0.0, 1.5), (0.5, 0.0, 1e200)]
    for x in logistic_points():
        g.append((x, 0.0, 1.0))
    for _ in range(300):
        g.append((r.uniform(-4.0, 4.0), r.uniform(-3.0, 3.0), r.uniform(0.2, 2.5)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0)))
    return g


def p_floor_thetas():
    """Abilities where the 3PL probability (b = 0, a = 1, c = 0, and c = 5e-16) crosses 1.1.0's 1e-15 shortcut: found by
    bisection on θ, then θ's neighbours, so p lands on both sides."""
    out = []
    for c in (0.0, 5e-16):
        lo, hi = -40.0, -30.0
        for _ in range(200):
            mid = (lo + hi) / 2.0
            if three_pl_probability(mid, 0.0, 1.0, c) < 1e-15:
                lo = mid
            else:
                hi = mid
        t = hi
        for _ in range(6):
            t = math.nextafter(t, -INF)
        for _ in range(13):
            out.append((t, c))
            t = math.nextafter(t, INF)
    return out


def info_3pl_grid(r):
    g = [(x, y, z, 0.2) for x in EDGES for y in EDGES for z in EDGES]
    for c in GUESS:
        g += [(t, b, a, c) for t, b, a in [(1.0, 0.0, 1.0), (0.0, 0.0, 1.5), (-10.0, 0.0, 1.0), (10.0, 0.0, 1.0),
                                          (-40.0, 0.0, 1.0), (0.0, 0.0, 1e200)]]
    for t, c in p_floor_thetas():
        g.append((t, 0.0, 1.0, c))
    # With the logistic saturated to 0 (θ − b = −800), P is exactly c: the shortcut's edge to the ulp.
    for c in (prv(prv(1e-15)), prv(1e-15), 1e-15, nxt(1e-15)):
        g += [(-800.0, 0.0, 1.0, c), (-800.0, 0.0, 2.0, c)]
    b, a, c = BAKER
    for t in (-1.0, 0.0, 2.0, 3.0, b, THETA_MAX, THETA_MAX - 0.01, THETA_MAX + 0.01):
        g.append((t, b, a, c))
    g += [(0.0, 0.0, 1.5, 0.25), (0.0, 0.0, 1.5, 0.0), (0.5, 0.0, 1.2, 0.2)]
    for x in logistic_points():
        g.append((x, 0.0, 1.0, 0.2))
    for _ in range(300):
        g.append((r.uniform(-4.0, 4.0), r.uniform(-3.0, 3.0), r.uniform(0.2, 2.5), r.uniform(0.0, 0.35)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0),
                  r.log_uniform(-310.0, 308.0), r.unit()))
    return g


def test_info_grid(r):
    g = [(t, ()) for t in EDGES]
    g += [(0.0, ((b, a),)) for b in EDGES for a in EDGES]
    for t in EDGES:
        g.append((t, ((0.0, 1.0), (1.0, 1.0), (-1.0, 1.0))))
    # Check order across items: an invalid difficulty, discrimination or a² overflow at the first, second or last item.
    for badb, bada in [(NAN, 1.0), (0.0, 0.0), (0.0, -1.0), (INF, 1.0), (0.0, 1e200)]:
        g.append((0.0, ((badb, bada), (0.0, NAN))))
        g.append((0.0, ((0.0, 1.0), (badb, bada), (0.0, 1.0))))
        g.append((0.0, ((0.0, 1.0), (0.5, 1.5), (badb, bada))))
    big = math.sqrt(MAXF) * 0.9                                     # each term ≈ 0.2 · MAX: the sum overflows to +∞
    g += [(0.0, ((0.0, big),) * k) for k in (1, 4, 5, 8)]
    g += [(0.0, ((-1.0, 1.0), (0.0, 1.5), (1.0, 1.0), (0.5, 2.0), (-0.5, 1.2)))]
    for _ in range(300):
        k = r.int(1, 20)
        g.append((r.uniform(-4.0, 4.0), tuple((r.uniform(-3.0, 3.0), r.uniform(0.3, 2.5)) for _ in range(k))))
    for _ in range(50):
        k = r.int(1, 64)
        g.append((r.uniform(-4.0, 4.0), tuple((r.signed_log_uniform(-10.0, 10.0), r.log_uniform(-3.0, 3.0))
                                              for _ in range(k))))
    return g


def se_grid(r):
    g = [(x,) for x in EDGES]
    g += [(4.0,), (1e-300,), (0.25,), (prv(MIN_POSITIVE),)] + [(x,) for x in around(1.0)]
    for _ in range(300):
        g.append((r.log_uniform(-310.0, 308.0),))
    for _ in range(100):
        g.append((r.uniform(0.0, 30.0),))
    return g


def item_grid(r):
    g = []
    for d in (0.0, 1.0, -1.0):
        for a in (1.0, 1.5, NAN, 0.0):
            for c in (0.0, 0.25, 1.0, -0.1):
                g += [(d, a, c, t) for t in EDGES]
    g += [(0.0, 1.0, 0.25, -10.0), (0.0, 1.5, 0.0, 0.0), (1.2, 0.8, 0.2, 0.0), BAKER + (THETA_MAX,)]
    g += [(0.0, a, c, t) for a in (1e200, 2.0 * SQRT_MAX) for c in (0.0, 0.25) for t in (0.0, 0.5)]   # a² overflows
    for _ in range(100):
        g.append((r.uniform(-3.0, 3.0), r.uniform(0.2, 2.5), r.uniform(0.0, 0.35), r.uniform(-4.0, 4.0)))
    return g


def json_grid(r):
    base = (1.2, 0.8, 0.2)
    g = [base]
    for k in range(3):
        for x in EDGES:
            vals = list(base)
            vals[k] = x
            g.append(tuple(vals))
    for _ in range(100):
        g.append(tuple(r.signed_log_uniform(-310.0, 308.0) for _ in range(3)))
    for _ in range(50):
        g.append((r.uniform(-3.0, 3.0), r.uniform(0.2, 2.5), r.uniform(0.0, 0.35)))
    return g


# ── the module ──

def emit():
    m = Module(MOD)

    def fl(args):
        return [f(x) for x in args]

    def items(args):
        t, its = args
        return [f(t), v(len(its))] + [f(x) for it in its for x in it]

    r = Rng(0x1A70_0004)
    model.rows(m, "irt::rasch_probability", "C", rasch_probability, rasch_grid(r), fl)
    model.rows(m, "irt::two_pl_probability", "C", two_pl_probability, two_pl_grid(r), fl)
    model.rows(m, "irt::three_pl_probability", "C", three_pl_probability, three_pl_grid(r), fl)
    model.rows(m, "irt::item_information_2pl", "C", item_information_2pl, info_2pl_grid(r), fl)
    model.rows(m, "irt::item_information_3pl", "C", item_information_3pl, info_3pl_grid(r), fl)
    model.rows(m, "irt::test_information_2pl", "C", test_information_2pl, test_info_grid(r), items)
    model.rows(m, "irt::ability_standard_error", "B", ability_standard_error, se_grid(r), fl)
    model.rows(m, "irt::ItemParameters::probability", "C", item_probability, item_grid(r), fl)
    model.rows(m, "irt::ItemParameters::information", "C", item_information, item_grid(r), fl)
    structrows.to_json_rows(m, MOD, "ItemParameters", json_grid(r))
    structrows.from_json_rows(m, MOD, "ItemParameters", r)
    return m
