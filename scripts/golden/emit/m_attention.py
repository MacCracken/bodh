"""`attention.tsv` (M3 part 3): Rust 1.1.0's src/attention.rs, transcribed statement for statement and evaluated in
binary64 (port plan §3.1) on emit/model.py's validators and correctly rounded primitives. validate.py re-derives every
row from its own reading of the source.

Rows, each fn with one class (port plan §6):
- `attention::posner_cueing_rt` f:base_rt e:CueValidity.<V> f:benefit f:cost (B);
- `attention::orienting_effect` f:benefit f:cost (B, infallible);
- `attention::inhibition_of_return` f:soa_ms f:benefit f:crossover_ms f:scale (C);
- `attention::visual_search_rt` e:SearchType.<V> i:set_size f:base_rt f:per_item_ms i:target_present (0 or 1) (B);
- `attention::search_slope` f:rt1 i:set_size1 f:rt2 i:set_size2 (B);
- `attention::attentional_blink` i:lag f:baseline_accuracy f:depth f:blink_center f:spread (C);
- `attention::capacity_throughput` f:demand f:capacity (B);
- `attention::CueValidity::to_json` / `::from_json` and `attention::SearchType::to_json` / `::from_json` (A,
  emit/enumrows.py).
A usize is any u64. In the three fns that take one (visual_search_rt's set_size, search_slope's two sizes,
attentional_blink's lag) a word at or past 2⁶³ keeps 1.1.0's result and its note names ADR 0002 row 8, under which the
port refuses it.
The grid: the 16 edges per argument, the counts' edges (0, 1, 2⁵³ and the next count, which converts to the same f64,
2⁶³, 2⁶⁴ − 1), 1.1.0's own test cases, the branch points ±1 ulp (Posner's RT at 0 and at overflow; the search time's
overflow; the slope's zero denominator; exp's overflow, underflow and saturation of 1 + e^x in IOR and in the blink's
Gaussian; the blink's floor at 0 with both zeros; the throughput's min at 1), and seeded calls."""
import math

from . import enumrows, datafile, model
from . import semantics as S
from .grids import INF, MAXF, NAN, TINY, Rng, pow2
from .model import (EDGES, Refusal, around, div, exp, finite_result, nxt, powi, prv, validate_finite,
                    validate_non_negative, validate_positive, validate_unit)
from .tsv import Module, e, f, i

MOD = "attention"
ENUMS = [("CueValidity", []), ("SearchType", [])]
VALIDITIES = ["Valid", "Neutral", "Invalid"]
SEARCHES = ["Feature", "Conjunction"]
ROW8 = "ADR 0002 row 8: a usize at or past 2^63 is refused"
U64 = (1 << 64) - 1
COUNTS = [0, 1, 2, 3, 4, 5, 7, 16, (1 << 53), (1 << 53) + 1, (1 << 63) - 1, 1 << 63, (1 << 63) + 1, U64]


# ── 1.1.0's attention.rs ──

def posner_cueing_rt(base_rt, validity, benefit, cost):
    validate_positive(base_rt)
    validate_non_negative(benefit)
    validate_non_negative(cost)
    if validity == "Valid":
        effect = -benefit
    elif validity == "Neutral":
        effect = 0.0
    else:
        effect = cost
    rt = base_rt + effect
    if rt <= 0.0:
        raise Refusal("InvalidParameter")
    return finite_result(rt)


def orienting_effect(benefit, cost):
    return cost + benefit


def inhibition_of_return(soa_ms, benefit, crossover_ms, scale):
    validate_finite(soa_ms)
    validate_finite(benefit)
    validate_finite(crossover_ms)
    validate_positive(scale)
    sigmoid = 1.0 / (1.0 + exp(-((soa_ms - crossover_ms) / scale)))
    return benefit * (1.0 - 2.0 * sigmoid)


def visual_search_rt(search_type, set_size, base_rt, per_item_ms, target_present):
    validate_non_negative(base_rt)
    validate_non_negative(per_item_ms)
    if set_size == 0:
        raise Refusal("InvalidParameter")
    if search_type == "Feature":
        return base_rt
    slope = per_item_ms if target_present else per_item_ms * 2.0
    return finite_result(base_rt + slope * S.usize_as_f64(set_size))


def search_slope(rt1, set_size1, rt2, set_size2):
    validate_finite(rt1)
    validate_finite(rt2)
    if set_size1 == set_size2:
        raise Refusal("InvalidParameter")
    return finite_result(div(rt2 - rt1, S.usize_as_f64(set_size2) - S.usize_as_f64(set_size1)))


def attentional_blink(lag, baseline_accuracy, depth, blink_center, spread):
    validate_unit(baseline_accuracy)
    validate_non_negative(depth)
    validate_finite(blink_center)
    validate_positive(spread)
    if lag == 0:
        raise Refusal("InvalidParameter")
    if lag == 1:
        return baseline_accuracy
    deviation = S.usize_as_f64(lag) - blink_center
    blink_curve = exp(-0.5 * powi(deviation / spread, 2))
    accuracy = baseline_accuracy - depth * blink_curve
    return S.rust_max(accuracy, 0.0)


def capacity_throughput(demand, capacity):
    validate_positive(demand)
    validate_positive(capacity)
    return S.rust_min(capacity / demand, 1.0)


# ── grids ──

# exp's branch points: its overflow, the last subnormal and the underflow to 0, and where 1 + e^x rounds to e^x (x past
# 37.43) or to 1 (x below −36.74).
EXP_EDGES = [709.782712893384, 708.3964185322641, 745.1332191019411, 36.7368005696771, 37.42994775023705]


def posner_grid(r):
    g = [(b, val, x, y) for val in VALIDITIES for b in EDGES for x in EDGES for y in EDGES]
    g += [(300.0, val, 30.0, 50.0) for val in VALIDITIES]
    g += [(10.0, "Valid", 50.0, 0.0), (300.0, "Invalid", 30.0, -100.0), (300.0, "Valid", -30.0, 50.0)]
    for b in (300.0, TINY, 1.0, MAXF, pow2(-1022)):         # the valid RT at 0 and a ulp either side
        for x in around(b):
            g += [(b, "Valid", x, 0.0), (b, "Neutral", x, 0.0), (b, "Invalid", x, x)]
    for c in around(pow2(970)) + [pow2(971), MAXF]:         # MAXF + cost at overflow (half an ulp of MAXF ties up)
        g += [(MAXF, "Invalid", 0.0, c), (MAXF, "Valid", c, c), (prv(MAXF), "Invalid", 0.0, c)]
    for _ in range(300):
        g.append((r.uniform(200.0, 600.0), VALIDITIES[r.int(0, 2)], r.uniform(0.0, 60.0), r.uniform(0.0, 100.0)))
    for _ in range(100):
        g.append((r.log_uniform(-310.0, 308.0), VALIDITIES[r.int(0, 2)], r.log_uniform(-310.0, 308.0),
                  r.log_uniform(-310.0, 308.0)))
    return g


def orienting_grid(r):
    g = [(x, y) for x in EDGES for y in EDGES]
    g += [(30.0, 50.0), (0.0, 0.0), (-0.0, -0.0), (MAXF, MAXF), (pow2(970), MAXF)]
    for _ in range(200):
        g.append((r.uniform(0.0, 60.0), r.uniform(0.0, 100.0)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0)))
    return g


def ior_grid(r):
    g = [(s, 30.0, c, k) for s in EDGES for c in EDGES for k in EDGES]
    g += [(100.0, b, 300.0, k) for b in EDGES for k in EDGES]
    g += [(s, b, 300.0, 50.0) for s in EDGES for b in EDGES]
    g += [(100.0, 30.0, 300.0, 50.0), (500.0, 30.0, 300.0, 50.0), (300.0, 30.0, 300.0, 50.0),
          (300.0, -30.0, 300.0, 50.0), (300.0, 0.0, 300.0, 50.0), (-0.0, 1.0, 0.0, 1.0)]
    for x in EXP_EDGES:
        for a in around(x):                                 # −((soa − 0) / 1) = ∓a
            g += [(-a, 30.0, 0.0, 1.0), (a, 30.0, 0.0, 1.0), (300.0 - a * 50.0, 30.0, 300.0, 50.0)]
    for _ in range(300):
        g.append((r.uniform(0.0, 1000.0), r.uniform(10.0, 50.0), r.uniform(200.0, 400.0), r.uniform(20.0, 100.0)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0),
                  r.signed_log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0)))
    return g


def search_grid(r):
    g = [(t, n, b, p, pr) for t in SEARCHES for pr in (1, 0) for n in (0, 1, 5) for b in EDGES for p in EDGES]
    for n in COUNTS:
        for t in SEARCHES:
            for pr in (1, 0):
                g += [(t, n, 400.0, 25.0, pr), (t, n, 0.0, 0.0, pr), (t, n, MAXF, 0.0, pr), (t, n, NAN, 25.0, pr),
                      (t, n, 0.0, pow2(-1000), pr)]
    g += [("Feature", 5, 400.0, 25.0, 1), ("Feature", 20, 400.0, 25.0, 1), ("Conjunction", 5, 400.0, 25.0, 1),
          ("Conjunction", 20, 400.0, 25.0, 1), ("Conjunction", 10, 400.0, 25.0, 1), ("Conjunction", 10, 400.0, 25.0, 0),
          ("Conjunction", 5, 400.0, 25.0, 0), ("Conjunction", 4, 500.0, 29.0, 1), ("Conjunction", 16, 500.0, 29.0, 1),
          ("Conjunction", 4, 500.0, 29.0, 0), ("Conjunction", 16, 500.0, 29.0, 0), ("Conjunction", 4, -500.0, -10.0, 1)]
    g += [("Conjunction", 1 << 63, 0.0, 1e300, 1), ("Conjunction", U64, MAXF, 1.0, 0)]   # row 8 where 1.1.0 overflows
    # base + slope · n at overflow, and the slope's doubling
    for c in around(pow2(970)) + around(pow2(1022)) + [pow2(969)]:
        g += [("Conjunction", 1, MAXF, c, 1), ("Conjunction", 1, MAXF, c, 0), ("Conjunction", 1, 0.0, c, 0),
              ("Conjunction", 2, 0.0, c, 1)]
    for _ in range(300):
        g.append((SEARCHES[r.int(0, 1)], r.int(1, 32), r.uniform(300.0, 700.0), r.uniform(5.0, 60.0), r.int(0, 1)))
    for _ in range(100):
        g.append((SEARCHES[r.int(0, 1)], r.word() >> r.int(0, 63), r.log_uniform(-310.0, 308.0),
                  r.log_uniform(-310.0, 308.0), r.int(0, 1)))
    return g


def slope_grid(r):
    g = [(x, 5, y, 15) for x in EDGES for y in EDGES]
    g += [(400.0, a, 650.0, b) for a in COUNTS for b in COUNTS]
    g += [(400.0, a, 400.0, b) for a in (0, 1 << 53) for b in (1, (1 << 53) + 1)]
    g += [(400.0, 5, 650.0, 15), (400.0, 5, 500.0, 5), (-1e308, 1, 1e308, 2), (-MAXF, 1, MAXF, 2),
          (616.0, 4, 964.0, 16), (732.0, 4, 1428.0, 16), (TINY, 0, -TINY, 1 << 53), (0.0, 1, -0.0, 2), (-0.0, 2, 0.0, 1), (5.0, 3, 5.0, 4),
          (NAN, 5, 1.0, 5), (INF, 5, 650.0, 5)]           # a bad rt with equal sizes: the rt check first
    for x in around(MAXF / 2.0):                    # rt2 − rt1 at overflow
        g += [(-x, 0, x, 1), (-x, 0, x, 2)]
    for _ in range(300):
        g.append((r.uniform(300.0, 900.0), r.int(1, 32), r.uniform(300.0, 900.0), r.int(1, 32)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.word() >> r.int(0, 63), r.signed_log_uniform(-310.0, 308.0),
                  r.word() >> r.int(0, 63)))
    return g


UNIT_EDGES = [0.0, -0.0, TINY, 0.5, 0.95, prv(1.0), 1.0, nxt(1.0), -TINY, NAN, INF, 2.0]


def blink_grid(r):
    g = [(lag, b, d, 3.0, 1.5) for lag in (0, 1, 2, 3, 8) for b in EDGES + UNIT_EDGES for d in EDGES]
    g += [(3, 0.95, 0.4, c, s) for c in EDGES for s in EDGES]
    g += [(2, 0.95, 0.4, c, s) for c in (2.0, -MAXF, MAXF, 1e300) for s in (1.5, TINY, MAXF, 1e-300)]
    for n in COUNTS:
        g += [(n, 0.95, 0.4, 3.0, 1.5), (n, 0.95, 0.4, 0.0, 1e300), (n, 0.0, 0.0, MAXF, 1.0), (n, 1.5, 0.4, 3.0, 1.5)]
    g += [(1, 0.95, 0.4, 3.0, 1.5), (3, 0.95, 0.4, 3.0, 1.5), (8, 0.95, 0.4, 3.0, 1.5), (0, 0.95, 0.4, 3.0, 1.5),
          (3, 0.9, 0.0, 3.0, 1.5), (3, 1.5, 0.4, 3.0, 1.5), (3, 0.9, -0.1, 3.0, 1.5)]
    for d in around(0.4) + [0.4]:                   # the floor at 0: baseline − depth · 1 at 0 and a ulp either side
        g += [(3, 0.4, d, 3.0, 1.5), (2, 0.4, d, 2.0, 1.5)]
    g += [(2, -0.0, 0.0, 3.0, 1.5), (2, 0.0, 0.0, 3.0, 1.5), (1, -0.0, 0.4, 3.0, 1.5), (2, -0.0, 0.4, 2.0, 1.5),
          (2, 1.0, MAXF, 2.0, 1.5), (2, 0.0, MAXF, 2.0, 1.0)]
    for x in EXP_EDGES:                             # −½ (dev / 1)² at exp's branch points: dev = √(2x)
        dev = math.sqrt(2.0 * x)
        for a in around(dev):
            g += [(2, 0.95, 0.4, 2.0 - a, 1.0), (2, 0.95, 0.4, 2.0 + a, 1.0)]
    for a in around(pow2(511)):                     # the square at overflow
        g += [(2, 0.95, 0.4, 2.0 - a, 1.0), (2, 0.95, 0.4, 0.0, 1.0 / a)]
    for _ in range(300):
        g.append((r.int(1, 10), r.uniform(0.8, 1.0), r.uniform(0.2, 0.6), r.uniform(2.0, 4.0), r.uniform(1.0, 2.0)))
    for _ in range(100):
        g.append((r.word() >> r.int(0, 63), r.unit(), r.log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0),
                  r.log_uniform(-310.0, 308.0)))
    return g


def throughput_grid(r):
    g = [(x, y) for x in EDGES for y in EDGES]
    for d in around(7.0):                           # capacity / demand at 1 and a ulp either side
        g.append((d, 7.0))
    g += [(3.0, 7.0), (10.0, 7.0), (7.0, 7.0), (MAXF, TINY), (TINY, MAXF), (TINY, TINY), (MAXF, MAXF)]
    for _ in range(300):
        g.append((r.uniform(1.0, 12.0), r.uniform(4.0, 9.0)))
    for _ in range(100):
        g.append((r.log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0)))
    return g


# ── the module ──

def emit():
    m = Module(MOD)

    def fl(args):
        return [f(x) for x in args]

    def row8(*ks):
        return lambda args: ROW8 if any(args[k] >= 1 << 63 for k in ks) else None

    r = Rng(0xA77E_0003)
    model.rows(m, "attention::posner_cueing_rt", "B", posner_cueing_rt, posner_grid(r),
               lambda a: [f(a[0]), e("CueValidity", a[1]), f(a[2]), f(a[3])])
    model.rows(m, "attention::orienting_effect", "B", orienting_effect, orienting_grid(r), fl)
    model.rows(m, "attention::inhibition_of_return", "C", inhibition_of_return, ior_grid(r), fl)
    model.rows(m, "attention::visual_search_rt", "B", visual_search_rt, search_grid(r),
               lambda a: [e("SearchType", a[0]), i(a[1]), f(a[2]), f(a[3]), i(a[4])], row8(1))
    model.rows(m, "attention::search_slope", "B", search_slope, slope_grid(r),
               lambda a: [f(a[0]), i(a[1]), f(a[2]), i(a[3])], row8(1, 3))
    model.rows(m, "attention::attentional_blink", "C", attentional_blink, blink_grid(r),
               lambda a: [i(a[0]), f(a[1]), f(a[2]), f(a[3]), f(a[4])], row8(0))
    model.rows(m, "attention::capacity_throughput", "B", capacity_throughput, throughput_grid(r), fl)
    enumrows.json_rows(m, MOD, "CueValidity")
    enumrows.json_rows(m, MOD, "SearchType")
    return m


def sources():
    return [("src/attention_data.cyr", datafile.source(MOD, ENUMS))]
