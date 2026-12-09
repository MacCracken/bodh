"""`memory.tsv` (M3 part 2): Rust 1.1.0's src/memory.rs, transcribed statement for statement and evaluated in binary64
(port plan §3.1) on emit/model.py's validators and correctly rounded primitives. validate.py re-derives every row from
its own reading of the source.

Rows, each fn with one class (port plan §6):
- `memory::base_level_activation` v:n, then n tokens `f:age` (ChunkHistory's presentation_ages), then f:decay (C);
- `memory::spreading_activation` f:base_level, then v:n and n pairs as 2n tokens `f:weight f:strength` (B);
- `memory::retrieval_probability` f:activation f:threshold f:noise (C);
- `memory::retrieval_latency` f:activation f:latency_factor f:latency_exponent (C);
- `memory::partial_matching` v:n and n pairs `f:penalty f:similarity` (B);
- `memory::ProcessingLevel::encoding_strength` e: → f: (A), the enum's table;
- `memory::encoding_strength` e:ProcessingLevel.<V> f:elaboration f:distinctiveness (B);
- `memory::generation_effect` f:base_retention i:generated (0 or 1) f:generation_weight (B);
- `memory::testing_effect` f:old_strength f:retrieval_bonus i:success (0 or 1) f:difficulty (B);
- `memory::encoding_specificity` f:base_probability f:context_match f:specificity (C);
- `memory::ChunkHistory::to_json` / `::from_json` (A, emit/structrows.py: a Vec<f64> field) and
  `memory::ProcessingLevel::to_json` / `::from_json` (A, emit/enumrows.py).
The grid: every argument over the 16 edges, 1.1.0's own test cases, the branch points ±1 ulp (base_level_activation's
direct sum at MIN_POSITIVE and at overflow, where it falls back to log-sum-exp; exp's saturation in the retrieval
functions; the clamps' and the similarity range's ends), and seeded calls; lists run from empty to 64 items. And bhava
2.1.0's calls (port plan §2 item 8), each row noted `bhava: <its fn>`: base_level_activation as bhava calls it, ages in
seconds and decay 0.5 passed through untouched (its doc example, tests and bench, then seeded histories), and
retrieval_probability with noise 0.4 and finite inputs (bhava answers a non-finite one itself). They come first, from
their own seed, so the grid's seeded rows are unchanged."""
import math

import mpfr_ref
from . import datafile, enumrows, model, structrows
from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng, pow2
from .model import (EDGES, Refusal, around, div, exp, finite_result, ln, nxt, powf, prv, validate_finite,
                    validate_positive)
from .tsv import Module, e, f, i, v, wire_list

MOD = "memory"
ENUMS = [("ProcessingLevel", ["encoding_strength"])]
LEVELS = ["Structural", "Phonological", "Semantic"]


def level_strength(level):
    import rustsrc
    from pathlib import Path
    return rustsrc.method_table(Path(__file__).resolve().parents[3], MOD, "ProcessingLevel",
                                "encoding_strength")[level]


# ── 1.1.0's memory.rs ──

def base_level_activation(ages, decay):
    if not ages:
        raise Refusal("InvalidParameter")
    validate_positive(decay)
    total = 0.0
    for t in ages:
        if not S.is_finite(t) or t <= 0.0:
            raise Refusal("InvalidParameter")
        total += powf(t, -decay)
    if S.is_finite(total) and total >= MIN_POSITIVE:
        return ln(total)
    return base_level_log_space(ages, decay)


def base_level_log_space(ages, decay):
    m = -INF
    for t in ages:                                  # .fold(f64::NEG_INFINITY, f64::max)
        m = S.rust_max(m, -decay * ln(t))
    scaled = S.rust_sum([exp(-decay * ln(t) - m) for t in ages])
    return finite_result(m + ln(scaled))


def spreading_activation(base_level, associations):
    validate_finite(base_level)
    spread = 0.0
    for weight, strength in associations:
        if not S.is_finite(weight):
            raise Refusal("InvalidParameter")
        if not S.is_finite(strength):
            raise Refusal("InvalidParameter")
        spread += weight * strength
    return finite_result(base_level + spread)


def retrieval_probability(activation, threshold, noise):
    validate_finite(activation)
    validate_finite(threshold)
    validate_positive(noise)
    exponent = (threshold - activation) / noise
    return 1.0 / (1.0 + exp(exponent))


def retrieval_latency(activation, latency_factor, latency_exponent):
    validate_finite(activation)
    validate_positive(latency_factor)
    validate_positive(latency_exponent)
    return finite_result(latency_factor * exp(-latency_exponent * activation))


def partial_matching(slot_penalties):
    total = 0.0
    for penalty, similarity in slot_penalties:
        if not S.is_finite(penalty) or penalty < 0.0:
            raise Refusal("InvalidParameter")
        if not S.is_finite(similarity) or not -1.0 <= similarity <= 0.0:
            raise Refusal("InvalidParameter")
        total += penalty * similarity
    return total


def encoding_strength(level, elaboration, distinctiveness):
    validate_finite(elaboration)
    validate_finite(distinctiveness)
    elab = S.rust_max(elaboration, 0.0)
    dist = S.rust_clamp(distinctiveness, 0.0, 1.0)
    return level_strength(level) * (1.0 + elab) * dist


def generation_effect(base_retention, generated, generation_weight):
    validate_finite(base_retention)
    validate_finite(generation_weight)
    boost = generation_weight if generated else 0.0
    return S.rust_clamp(base_retention * (1.0 + boost), 0.0, 1.0)


def testing_effect(old_strength, retrieval_bonus, success, difficulty):
    validate_finite(old_strength)
    validate_finite(retrieval_bonus)
    validate_finite(difficulty)
    diff = S.rust_clamp(difficulty, 0.0, 1.0)
    bonus = retrieval_bonus * diff if success else 0.0
    return old_strength + bonus


def encoding_specificity(base_probability, context_match, specificity):
    validate_finite(base_probability)
    validate_finite(context_match)
    validate_positive(specificity)
    cm = S.rust_clamp(context_match, 0.0, 1.0)
    return S.rust_clamp(base_probability * powf(cm, specificity), 0.0, 1.0)


# ── grids ──

def base_level_grid(r):
    g = [((), 0.5), ((), NAN)]
    g += [((t,), d) for t in EDGES for d in EDGES]
    g += [((1.0, 5.0, 20.0, 60.0, 300.0), 0.5), ((1.0,), 0.5), ((10.0,), 0.5), ((1.0, 10.0), 0.5), ((5.0,), 0.5),
          ((1.0, 2.0), 0.0), ((1.0, -2.0), 0.5), ((1.0, 0.0), 0.5), ((NAN, 1.0), 0.5), ((1.0, INF), 0.5)]
    # The direct sum at MIN_POSITIVE (t^-1 for t = 2^1022 is exactly it; one ulp past t, a subnormal) and at overflow
    # (two terms of 2^1023, or one of 2^1074 from a subnormal age), where 1.1.0 falls back to log-sum-exp.
    for t in around(pow2(1022)) + [pow2(1023), MAXF, 1e300]:
        g += [((t,), 1.0), ((t, t), 1.0), ((t,), 2.0)]
    for t in [pow2(-1023), pow2(-1022), TINY, pow2(-1074) * 3.0, MIN_POSITIVE]:
        g += [((t,), 1.0), ((t, t), 1.0), ((t, 1.0), 1.0), ((t, 1e300), 0.5)]
    g += [((1e-300,) * 3, 1.2), ((1e300, 1e-300), 2.0), ((1e-150, 1e150), 3.0), ((2.0,) * 64, 1030.0)]
    for _ in range(300):
        k = r.int(1, 12)
        g.append((tuple(r.log_uniform(-1.0, 4.0) for _ in range(k)), r.uniform(0.2, 0.8)))
    for _ in range(100):
        k = r.int(1, 8)
        g.append((tuple(r.log_uniform(-310.0, 308.0) for _ in range(k)), r.log_uniform(-3.0, 3.0)))
    return g


def spreading_grid(r):
    g = [(b, ()) for b in EDGES]
    g += [(0.4, ((w, s),)) for w in EDGES for s in EDGES]
    for bad in (NAN, INF, -INF):
        g += [(0.4, ((bad, 1.0), (0.5, NAN))), (0.4, ((0.5, bad),)), (0.4, ((0.5, 1.0), (bad, 1.0))), (bad, ((NAN, 1.0),))]
    g += [(0.4, ((0.5, 1.2), (0.3, 0.8), (0.2, 1.5))), (1.0, ((1.0, 2.0),)), (MAXF, ((1.0, MAXF),)),
          (-MAXF, ((1.0, -MAXF),)), (0.0, ((MAXF, 2.0), (-MAXF, 2.0))), (-0.0, ((-0.0, 1.0),))]
    for _ in range(300):
        k = r.int(0, 8)
        g.append((r.uniform(-1.0, 2.0), tuple((r.unit(), r.uniform(0.0, 2.0)) for _ in range(k))))
    for _ in range(50):
        k = r.int(1, 64)
        g.append((r.signed_log_uniform(-300.0, 300.0), tuple((r.signed_log_uniform(-300.0, 300.0),
                                                               r.signed_log_uniform(-300.0, 300.0)) for _ in range(k))))
    return g


def retrieval_grid(r, latency):
    g = [(x, y, z) for x in EDGES for y in EDGES for z in EDGES]
    for x in (709.782712893384, 745.1332191019411, 36.7368005696771):
        for a in around(x):
            g += [(0.0, a, 1.0), (a, 0.0, 1.0), (-a, 0.0, 1.0)] if not latency else [(-a, 1.0, 1.0), (a, 1.0, 1.0)]
    g += [(1.5, 0.0, 0.4), (0.0, 0.0, 0.4), (-1.0, 0.0, 0.4), (0.5, 1.0, 1.0), (2.0, 1.0, 1.0), (-1000.0, 1.0, 1.0)]
    for _ in range(300):
        g.append((r.uniform(-3.0, 3.0), r.uniform(-1.0, 1.0) if not latency else r.uniform(0.2, 2.0), r.uniform(0.2, 1.0)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0)))
    return g


# ── bhava 2.1.0's calls (port plan §2 item 8) ──

BHAVA_BASE = "bhava: base_level_activation"
BHAVA_RETRIEVAL = "bhava: retrieval_probability"


def bhava_rows():
    """(base_level_activation's, retrieval_probability's) argument tuples as bhava 2.1.0 makes them: its
    psychology.rs doc examples, tests and bench (`[1, 5, 20, 100, 500]` at 0.5), then seeded calls of the same shape."""
    r = Rng(0xB4A7_A210)
    base = [((1.0, 5.0, 20.0, 100.0, 500.0), 0.5), ((10.0, 100.0, 1000.0), 0.5), ((1.0, 10.0), 0.5),
            ((100.0, 1000.0), 0.5), ((), 0.5)]
    for _ in range(60):
        base.append((tuple(r.log_uniform(0.0, 5.0) for _ in range(r.int(1, 12))), 0.5))
    retrieval = [(1.0, 0.5, 0.4), (2.0, 0.5, 0.4), (-2.0, 0.5, 0.4)]
    for _ in range(60):
        retrieval.append((r.uniform(-3.0, 3.0), r.uniform(-1.0, 1.0), 0.4))
    return base, retrieval


SIMS = [0.0, -0.0, -1.0, prv(-1.0), nxt(-1.0), -0.5, TINY, -TINY, 0.5, NAN, INF, -INF, MIN_POSITIVE, -MIN_POSITIVE]


def partial_grid(r):
    g = [()]
    g += [((p, s),) for p in EDGES for s in SIMS]
    g += [((1.0, -0.5), (bad, -0.5)) for bad in (NAN, -1.0, INF, -TINY)] + [((1.0, -0.5), (1.0, bad)) for bad in
                                                                          (NAN, 0.5, prv(-1.0), TINY)]
    g += [((1.0, -0.5), (2.0, -1.0)), ((MAXF, -1.0), (MAXF, -1.0)), ((0.0, -0.0),), ((1.0, -0.0), (1.0, -0.0))]
    for _ in range(300):
        k = r.int(1, 8)
        g.append(tuple((r.uniform(0.0, 2.0), -r.unit()) for _ in range(k)))
    return g


def encoding_grid(r):
    g = []
    for lv in LEVELS:
        g += [(lv, x, y) for x in EDGES for y in EDGES]
        g += [(lv, 1.5, 0.8), (lv, 0.0, 1.0), (lv, -1.0, 0.5), (lv, 2.0, 1.5)]
    for _ in range(300):
        g.append((LEVELS[r.int(0, 2)], r.uniform(0.0, 3.0), r.unit()))
    return g


def generation_grid(r):
    g = [(x, b, y) for x in EDGES for b in (0, 1) for y in EDGES]
    g += [(0.6, 1, 0.2), (0.6, 0, 0.2), (0.9, 1, 0.5), (0.5, 1, -0.5)]
    for _ in range(300):
        g.append((r.unit(), r.int(0, 1), r.uniform(0.0, 0.4)))
    return g


def testing_grid(r):
    g = [(x, y, b, z) for x in EDGES for y in EDGES for b in (0, 1) for z in (0.5, 0.0, 1.0, NAN, 2.0, -1.0)]
    g += [(0.5, 0.3, 1, z) for z in EDGES]
    g += [(0.5, 0.3, 1, 0.8), (0.5, 0.3, 0, 0.8), (MAXF, MAXF, 1, 1.0)]
    for _ in range(300):
        g.append((r.unit(), r.uniform(0.0, 0.5), r.int(0, 1), r.unit()))
    return g


def specificity_grid(r):
    g = [(x, y, z) for x in EDGES for y in EDGES for z in EDGES]
    g += [(0.8, 1.0, 2.0), (0.8, 0.5, 2.0), (0.8, 0.0, 2.0), (0.8, 0.5, 1.0), (1.5, 1.0, 1.0)]
    for _ in range(300):
        g.append((r.unit(), r.unit(), r.uniform(1.0, 3.0)))
    return g


def json_grid(r):
    g = [(), (1.0, 5.0, 20.0, 60.0, 300.0), (-0.0,), (NAN, INF, -INF), (TINY, MAXF)]
    g += [(x,) for x in EDGES]
    for _ in range(80):
        g.append(tuple(r.signed_log_uniform(-310.0, 308.0) for _ in range(r.int(0, 8))))
    return [(xs,) for xs in g]


# ── the module ──

def emit():
    m = Module(MOD)

    def fl(args):
        return [f(x) for x in args]

    r = Rng(0x3E30_0002)
    bh_base, bh_retrieval = bhava_rows()
    model.rows(m, "memory::base_level_activation", "C", base_level_activation, bh_base + base_level_grid(r),
               lambda a: [v(len(a[0]))] + [f(x) for x in a[0]] + [f(a[1])],
               lambda a: BHAVA_BASE if a in bh_base else None)
    model.rows(m, "memory::spreading_activation", "B", spreading_activation, spreading_grid(r),
               lambda a: [f(a[0]), v(len(a[1]))] + [f(x) for pr in a[1] for x in pr])
    model.rows(m, "memory::retrieval_probability", "C", retrieval_probability, bh_retrieval + retrieval_grid(r, False),
               fl, lambda a: BHAVA_RETRIEVAL if a in bh_retrieval else None)
    model.rows(m, "memory::retrieval_latency", "C", retrieval_latency, retrieval_grid(r, True), fl)
    model.rows(m, "memory::partial_matching", "B", lambda *prs: partial_matching(prs), partial_grid(r),
               lambda a: [v(len(a))] + [f(x) for pr in a for x in pr])
    enumrows.table_rows(m, MOD, "ProcessingLevel", "encoding_strength")
    model.rows(m, "memory::encoding_strength", "B", encoding_strength, encoding_grid(r),
               lambda a: [e("ProcessingLevel", a[0]), f(a[1]), f(a[2])])
    model.rows(m, "memory::generation_effect", "B", generation_effect, generation_grid(r),
               lambda a: [f(a[0]), i(a[1]), f(a[2])])
    model.rows(m, "memory::testing_effect", "B", testing_effect, testing_grid(r),
               lambda a: [f(a[0]), f(a[1]), i(a[2]), f(a[3])])
    model.rows(m, "memory::encoding_specificity", "C", encoding_specificity, specificity_grid(r), fl)
    structrows.to_json_rows(m, MOD, "ChunkHistory", json_grid(r))
    structrows.from_json_rows(m, MOD, "ChunkHistory", r)
    enumrows.json_rows(m, MOD, "ProcessingLevel")
    return m


def sources():
    return [("src/memory_data.cyr", datafile.source(MOD, ENUMS))]
