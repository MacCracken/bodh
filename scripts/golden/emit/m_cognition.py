"""`cognition.tsv` (M3 part 1): Rust 1.1.0's src/cognition.rs, transcribed statement for statement and evaluated in
binary64 (port plan §3.1) on emit/model.py's validators and correctly rounded primitives. validate.py re-derives every
row from its own reading of the source.

Rows, each fn with one class (port plan §6):
- `cognition::WorkingMemory::total_capacity` i:phonological_loop_capacity i:visuospatial_capacity f:central_executive_load
  (the f32's exact widening) → i:total (A: usize::saturating_add);
- `cognition::WorkingMemory::available_capacity` the same fields → f: (B);
- `cognition::WorkingMemory::default` and `cognition::DualProcess::default` no inputs → the fields (A);
- `cognition::DualProcess::speed_ratio` f:system1_speed_ms f:system2_speed_ms → f: (B);
- `cognition::cognitive_load` v:n, then n pairs as 2n tokens `f:intrinsic f:extraneous`, then f:working_memory_capacity
  (B);
- `cognition::attention_bottleneck` v:n, then n tokens `f:salience`, then i:capacity → v:k and k `i:` indices, or E: (A);
- `cognition::nback_accuracy` i:n f:capacity f:decay (C);
- `cognition::complex_span_capacity` f:storage_capacity f:processing_demand f:efficiency (B);
- `cognition::updating_cost` f:base_rt f:switch_cost i:n_updates f:interference f:similarity (B);
- each struct's `::to_json` / `::from_json` (A, emit/structrows.py).
A usize is any u64. In the three fallible fns that take one (attention_bottleneck's capacity, nback_accuracy's n,
updating_cost's n_updates) a word at or past 2⁶³ keeps 1.1.0's result and its note names ADR 0002 row 8, under which the
port refuses it; the structs' usize fields, read by infallible methods, are Rust's u64 (ADR 0002 row 19).
The grid: the 16 edges per argument, the counts' edges (0, 1, 2⁵³, 2⁶³, 2⁶⁴ − 1), f32 edges for the executive load,
1.1.0's own test cases, branch points (the saturating add, capacity / n = 1, the clamps' ends, exp's underflow), ties
and both zeros in the saliences, and seeded calls; lists run from empty to 64 items (saliences to 200). And bhava
2.1.0's cognitive_load call (port plan §2 item 8), noted `bhava: cognitive_load`: its task loads and capacity passed
through untouched (its doc example and test, then seeded task lists), first and from their own seed."""
import math
from pathlib import Path

import rustsrc
from . import datafile, model, structrows
from . import semantics as S
from .grids import INF, MAXF, NAN, TINY, Rng
from .model import (EDGES, Refusal, around, div, exp, finite_result, nxt, prv, validate_finite,
                    validate_non_negative, validate_positive)
from .tsv import Module, err, f, i, v, wire_list

MOD = "cognition"
ROW8 = "ADR 0002 row 8: a usize at or past 2^63 is refused"
U64 = (1 << 64) - 1
F32_TINY = 1.401298464324817e-45
F32_MAX = 3.4028234663852886e38
DEFAULTS = rustsrc.default_values(Path(__file__).resolve().parents[3], MOD, "WorkingMemory")
DP_DEFAULTS = rustsrc.default_values(Path(__file__).resolve().parents[3], MOD, "DualProcess")


# ── 1.1.0's cognition.rs ──

def total_capacity(p, vs):
    return S.saturating_add(p, vs)


def available_capacity(p, vs, load):
    total = S.usize_as_f64(total_capacity(p, vs))
    lo = S.clamp01(load)                         # f64::from(f32): exact
    return total * (1.0 - lo)


def speed_ratio(s1, s2):
    if s1 == 0.0:
        return INF
    return div(s2, s1)


def cognitive_load(pairs, capacity):
    validate_positive(capacity)
    total = 0.0
    for intrinsic, extraneous in pairs:
        validate_non_negative(intrinsic)
        validate_non_negative(extraneous)
        total += intrinsic + extraneous
    return finite_result(total / capacity)


def attention_bottleneck(saliences, capacity):
    for s in saliences:
        if not S.is_finite(s):
            raise Refusal("InvalidParameter")
    order = sorted(range(len(saliences)), key=lambda k: saliences[k], reverse=True)   # stable, as Rust's sort_by
    return order[:capacity]


def nback_accuracy(n, capacity, decay):
    if n == 0:
        raise Refusal("InvalidParameter")
    validate_positive(capacity)
    validate_non_negative(decay)
    nf = S.usize_as_f64(n)
    capacity_factor = S.rust_min(capacity / nf, 1.0)
    n_penalty = exp(-decay * (nf - 1.0))
    return S.rust_clamp(capacity_factor * n_penalty, 0.0, 1.0)


def complex_span_capacity(storage, demand, efficiency):
    validate_positive(storage)
    validate_finite(demand)
    validate_finite(efficiency)
    d = S.rust_clamp(demand, 0.0, 1.0)
    e = S.rust_clamp(efficiency, 0.0, 1.0)
    return storage * (1.0 - d) * e


def updating_cost(base_rt, switch_cost, n_updates, interference, similarity):
    validate_positive(base_rt)
    validate_non_negative(switch_cost)
    validate_non_negative(interference)
    validate_finite(similarity)
    sim = S.rust_clamp(similarity, 0.0, 1.0)
    return finite_result(base_rt + switch_cost * S.usize_as_f64(n_updates) + interference * sim)


# ── grids ──

COUNTS = [0, 1, 2, 3, 4, 7, (1 << 53), (1 << 53) + 1, (1 << 63) - 1, 1 << 63, U64]
F32_EDGES = [0.0, -0.0, 0.5, 1.0, 1.5, -0.5, NAN, INF, -INF, F32_TINY, F32_MAX, 0.25, 0.10000000149011612,
             0.9999999403953552, 1.0000001192092896]


def wm_grid(r):
    g = [(p, q, x) for p in COUNTS for q in COUNTS for x in F32_EDGES]
    g += [(7, 4, 0.0), (7, 4, 0.5), (U64, U64, 0.0), (U64, 1, 0.0)]
    for _ in range(200):
        g.append((r.int(0, 9), r.int(0, 6), S.to_f32(r.unit())))
    return g


def dp_grid(r):
    g = [(x, y) for x in EDGES for y in EDGES]
    g += [(200.0, 2000.0), (0.0, 2000.0), (-0.0, 1.0)]
    for _ in range(300):
        g.append((r.uniform(50.0, 500.0), r.uniform(500.0, 5000.0)))
    return g


# ── bhava 2.1.0's call (port plan §2 item 8) ──

BHAVA_LOAD = "bhava: cognitive_load"


def bhava_loads():
    """cognitive_load's arguments as bhava 2.1.0 passes them, untouched: its psychology.rs doc example and test
    (`[(0.3, 0.1), (0.2, 0.1)]` at capacity 7), then seeded task lists (load pairs in [0, 1), capacity 5 to 9). Their
    own seed, so the grid's seeded rows are unchanged."""
    r = Rng(0xB4A7_C210)
    g = [(((0.3, 0.1), (0.2, 0.1)), 7.0)]
    for _ in range(40):
        g.append((tuple((r.unit(), r.unit()) for _ in range(r.int(1, 8))), float(r.int(5, 9))))
    return g


def load_grid(r):
    g = [((), c) for c in EDGES]
    g += [(((a, b),), 1.0) for a in EDGES for b in EDGES]
    for c in EDGES:
        g.append((((0.3, 0.1), (0.2, 0.05)), c))
    for bad in (NAN, -1.0, INF, -TINY):                # check order: capacity first, then pair by pair
        g += [(((bad, 0.1), (0.2, NAN)), 1.0), (((0.2, 0.1), (0.3, bad)), 1.0), (((0.2, bad),), 0.0)]
    g += [(((MAXF, MAXF),), 1.0), (((MAXF, 0.0), (MAXF, 0.0)), 1.0), (((1.0, 1.0),), TINY), (((1e300, 0.0),), 1e-300)]
    # The total overflows to +∞ before a later pair is refused: 1.1.0 checks finiteness only at the end, so the
    # refusal (InvalidParameter) wins over the overflow (ComputationError).
    g += [(((MAXF, MAXF), (NAN, 0.0)), 1.0), (((MAXF, MAXF), (0.1, -1.0)), 1.0), (((MAXF, MAXF), (MAXF, 0.0), (INF, 0.0)),
                                                                                1.0)]
    g += [(((0.3, 0.1), (0.2, 0.05), (0.4, 0.2), (0.1, 0.05)), 1.0), (((0.5, 0.2),), 1.0), (((0.5, 0.2), (0.4, 0.1)),
                                                                                           1.0)]
    for _ in range(300):
        k = r.int(1, 8)
        g.append((tuple((r.uniform(0.0, 0.5), r.uniform(0.0, 0.3)) for _ in range(k)), r.uniform(0.5, 4.0)))
    for _ in range(50):
        k = r.int(1, 64)
        g.append((tuple((r.log_uniform(-300.0, 300.0), r.log_uniform(-300.0, 300.0)) for _ in range(k)),
                  r.log_uniform(-300.0, 300.0)))
    return g


TIE_KEYS = [0.0, -0.0, 0.5, 0.5, 1.0, -1.0, 0.25, MAXF, -MAXF, TINY, -TINY]


def bottleneck_grid(r):
    g = [((), c) for c in COUNTS]
    g += [((0.2, 0.9, 0.5, 0.1, 0.7, 0.3, 0.8, 0.6), 3), ((0.5, 0.5, 0.5), 2), ((1.0, 2.0, 3.0), 10),
          ((0.0, -0.0, 0.0, -0.0), 3), ((-0.0, 0.0), 1), ((1.0, 1.0, 1.0, 1.0), 0)]
    for bad in (NAN, INF, -INF):
        g += [((bad,), 1), ((0.5, bad), 1), ((0.5, 0.2, bad), 0), ((bad, 0.1), U64)]
    base = (0.3, 0.9, 0.1, 0.9, 0.5)
    for c in COUNTS:
        g.append((base, c))
    for x in EDGES:
        if x == x and not math.isinf(x):
            g.append(((0.5, x, -0.5), 2))
    for _ in range(300):
        n = r.int(0, 30)
        keys = tuple(TIE_KEYS[r.int(0, len(TIE_KEYS) - 1)] if r.next_u64() & 1 else r.uniform(-1.0, 1.0)
                     for _ in range(n))
        g.append((keys, r.int(0, n + 2)))
    for _ in range(20):
        n = r.int(100, 200)
        keys = tuple(float(r.int(0, 20)) / 4.0 for _ in range(n))
        g.append((keys, r.int(0, n)))
    return g


def nback_grid(r):
    ns = [0, 1, 2, 3, 4, 5, 10, (1 << 53), 1 << 63, U64]
    g = [(n, c, d) for n in ns for c in EDGES for d in EDGES]
    for n in (1, 2, 3, 4, 7):                            # capacity / n at 1 and a ulp either side
        for c in around(float(n)):
            g += [(n, c, 0.4), (n, c, 0.0)]
    for d in (1000.0, 745.0 / 2.0, 709.0, 1e300):        # exp's underflow
        g += [(3, 4.0, d), (2, 4.0, d)]
    g += [(3, 4.0, 0.4), (1, 4.0, 0.4), (2, 4.0, 0.4), (5, 4.0, 0.4), (0, 4.0, 0.4), (3, 0.0, 0.4), (3, 4.0, -0.1)]
    for _ in range(300):
        g.append((r.int(1, 6), r.uniform(2.0, 7.0), r.uniform(0.2, 0.6)))
    for _ in range(100):
        g.append((r.word(), r.log_uniform(-300.0, 300.0), r.log_uniform(-300.0, 3.0)))
    return g


def span_grid(r):
    g = [(x, y, z) for x in EDGES for y in EDGES for z in EDGES]
    for d in around(1.0) + [prv(0.0), nxt(0.0), 0.0, -0.0]:
        g += [(4.0, d, 0.7), (4.0, 0.3, d)]
    g += [(4.0, 0.3, 0.7), (4.0, 0.0, 1.0), (4.0, 1.0, 0.7), (5.0, 1.5, -0.5)]
    for _ in range(300):
        g.append((r.uniform(3.0, 5.0), r.unit(), r.uniform(0.5, 0.9)))
    return g


def updating_grid(r):
    g = [(b, s, 3, 0.5, 0.5) for b in EDGES for s in EDGES]
    g += [(500.0, 50.0, 3, x, y) for x in EDGES for y in EDGES]
    for n in COUNTS:
        g += [(500.0, 50.0, n, 30.0, 0.5), (500.0, 0.0, n, 0.0, 0.0), (500.0, MAXF, n, 0.0, 0.0)]
    g += [(500.0, 50.0, 0, 30.0, 0.5), (500.0, 50.0, 1, 30.0, 0.8), (MAXF, MAXF, 2, 0.0, 0.0),
          (MAXF, 0.0, 0, MAXF, 1.0)]
    for _ in range(300):
        g.append((r.uniform(300.0, 700.0), r.uniform(10.0, 100.0), r.int(0, 20), r.uniform(0.0, 80.0), r.unit()))
    return g


def json_wm_grid(r):
    base = (7, 4, 0.0)
    g = [base]
    for c in COUNTS:
        g += [(c, 4, 0.0), (7, c, 0.0)]
    for x in F32_EDGES:
        g.append((7, 4, x))
    for _ in range(100):
        g.append((r.word() >> r.int(0, 63), r.int(0, 20), S.to_f32(r.signed_log_uniform(-45.0, 38.0))))
    return g


def json_dp_grid(r):
    g = [(200.0, 2000.0)]
    for x in EDGES:
        g += [(x, 2000.0), (200.0, x)]
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0)))
    return g


# ── the module ──

def emit():
    m = Module(MOD)

    def fl(args):
        return [f(x) for x in args]

    def wm(args):
        return [i(args[0]), i(args[1]), f(args[2])]

    def row8(k):
        return lambda args: ROW8 if args[k] >= 1 << 63 else None

    r = Rng(0xC061_0001)
    seen = set()
    for args in wm_grid(r):
        key = wire_list(wm(args))
        if key in seen:
            continue
        seen.add(key)
        m.row("cognition::WorkingMemory::total_capacity", "A", wm(args), [i(total_capacity(args[0], args[1]))])
    model.rows(m, "cognition::WorkingMemory::available_capacity", "B", available_capacity, wm_grid(r), wm)
    d = DEFAULTS
    m.row("cognition::WorkingMemory::default", "A", [],
          [i(d["phonological_loop_capacity"]), i(d["visuospatial_capacity"]), f(d["central_executive_load"])])
    model.rows(m, "cognition::DualProcess::speed_ratio", "B", speed_ratio, dp_grid(r), fl)
    m.row("cognition::DualProcess::default", "A", [], [f(DP_DEFAULTS["system1_speed_ms"]),
                                                       f(DP_DEFAULTS["system2_speed_ms"])])

    def loads(args):
        pairs, c = args
        return [v(len(pairs))] + [f(x) for pr in pairs for x in pr] + [f(c)]

    bh_load = bhava_loads()
    model.rows(m, "cognition::cognitive_load", "B", cognitive_load, bh_load + load_grid(r), loads,
               lambda a: BHAVA_LOAD if a in bh_load else None)
    seen = set()
    for keys, cap in bottleneck_grid(r):
        ins = [v(len(keys))] + [f(x) for x in keys] + [i(cap)]
        key = wire_list(ins)
        if key in seen:
            continue
        seen.add(key)
        try:
            idx = attention_bottleneck(keys, cap)
            outs = [v(len(idx))] + [i(k) for k in idx]
        except Refusal as x:
            outs = [err(x.variant)]
        m.row("cognition::attention_bottleneck", "A", ins, outs, ROW8 if cap >= 1 << 63 else None)
    model.rows(m, "cognition::nback_accuracy", "C", nback_accuracy, nback_grid(r),
               lambda a: [i(a[0]), f(a[1]), f(a[2])], row8(0))
    model.rows(m, "cognition::complex_span_capacity", "B", complex_span_capacity, span_grid(r), fl)
    model.rows(m, "cognition::updating_cost", "B", updating_cost, updating_grid(r),
               lambda a: [f(a[0]), f(a[1]), i(a[2]), f(a[3]), f(a[4])], row8(2))
    structrows.to_json_rows(m, MOD, "WorkingMemory", json_wm_grid(r))
    structrows.from_json_rows(m, MOD, "WorkingMemory", r)
    structrows.to_json_rows(m, MOD, "DualProcess", json_dp_grid(r))
    structrows.from_json_rows(m, MOD, "DualProcess", r)
    return m


def sources():
    return [("src/cognition_data.cyr", datafile.source(MOD, [], ["WorkingMemory", "DualProcess"]))]
