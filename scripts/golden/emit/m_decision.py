"""`decision.tsv` (M2 part 3): Rust 1.1.0's src/decision.rs, transcribed statement for statement and evaluated in
binary64 (port plan §3.1) on emit/model.py's validators and correctly rounded primitives. validate.py re-derives every
row from its own reading of the source.

Rows, each fn with one class (port plan §6):
- `decision::prospect_theory_value` f:outcome f:reference f:alpha f:beta f:lambda (C);
- `decision::expected_utility` v:n, then n pairs as 2n tokens `f:prob f:utility` (B);
- `decision::anchoring_bias` f:anchor f:true_value f:adjustment_factor (B);
- `decision::satisfice` v:n, then n tokens `f:utility`, then f:aspiration_level → i:index, or n: for None (A);
- `decision::regret` f:chosen_outcome f:best_outcome (B);
- `decision::probability_weighting` f:p f:gamma (C).
The grid: every argument over the 16 edges (crossed in full up to three arguments; prospect_theory_value's outcome and
reference crossed, each parameter swept with the others held), 1.1.0's own test cases, the branch points ±1 ulp
(prospect theory's gain/loss split at x = ±0, the probability sum at 1 + 1e-9, the weighting function's γ floor at 0.28
and its p = 1 test at f64::EPSILON), and seeded calls; the lists run from empty to 64 pairs."""
from pathlib import Path

import rustsrc
from . import model
from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng, pow2
from .model import (EDGES, Refusal, around, div, finite_result, nxt, powf, prv, validate_finite, validate_positive,
                    validate_unit)
from .tsv import Module, f, i, none, v, wire_list

MOD = "decision"
_C = rustsrc.constants(Path(__file__).resolve().parents[3])   # 1.1.0's consts and the std ones it names
EPSILON = _C["f64::EPSILON"]
TK92_ALPHA = _C["decision::TK92_ALPHA"]
TK92_LAMBDA = _C["decision::TK92_LAMBDA"]
TK92_GAMMA_GAINS = _C["decision::TK92_GAMMA_GAINS"]
TK92_GAMMA_LOSSES = _C["decision::TK92_GAMMA_LOSSES"]
MIN_GAMMA = _C["decision::PROBABILITY_WEIGHTING_MIN_GAMMA"]


# ── 1.1.0's decision.rs ──

def prospect_theory_value(outcome, reference, alpha, beta, lam):
    validate_finite(outcome)
    validate_finite(reference)
    validate_positive(alpha)
    validate_positive(beta)
    validate_positive(lam)
    x = outcome - reference
    if x >= 0.0:
        val = powf(x, alpha)
    else:
        val = -lam * powf(-x, beta)
    return finite_result(val)


def expected_utility(pairs):
    eu = 0.0
    total_p = 0.0
    for prob, utility in pairs:
        validate_unit(prob)
        validate_finite(utility)
        total_p += prob
        eu += prob * utility
    if total_p > 1.0 + 1e-9:
        raise Refusal("InvalidParameter")
    return finite_result(eu)


def anchoring_bias(anchor, true_value, adjustment_factor):
    validate_finite(anchor)
    validate_finite(true_value)
    validate_finite(adjustment_factor)
    if not 0.0 <= adjustment_factor <= 1.0:
        raise Refusal("InvalidParameter")
    return anchor + adjustment_factor * (true_value - anchor)


def satisfice(options, aspiration_level):
    for k, utility in enumerate(options):
        if utility >= aspiration_level:
            return k
    return None


def regret(chosen_outcome, best_outcome):
    validate_finite(chosen_outcome)
    validate_finite(best_outcome)
    return S.rust_max(best_outcome - chosen_outcome, 0.0)


def probability_weighting(p, gamma):
    validate_unit(p)
    validate_positive(gamma)
    if gamma < MIN_GAMMA:
        raise Refusal("InvalidParameter")
    if p == 0.0:
        return 0.0
    if abs(p - 1.0) < EPSILON:
        return 1.0
    pg = powf(p, gamma)
    qg = powf(1.0 - p, gamma)
    return div(pg, powf(pg + qg, 1.0 / gamma))


# ── grids ──

UNIT_EDGES = [0.0, -0.0, TINY, -TINY, MIN_POSITIVE, 0.5, prv(1.0), 1.0, nxt(1.0), 2.0, -1.0, NAN, INF, -INF]
TK = (TK92_ALPHA, TK92_ALPHA, TK92_LAMBDA)


def prospect_grid(r):
    g = [(o, ref) + TK for o in EDGES for ref in EDGES]
    held = [(200.0, 100.0), (0.0, 100.0), (100.0, 100.0), (-0.0, 0.0), (0.0, -0.0)]
    for o, ref in held:
        for k in range(3):
            for x in EDGES:
                params = list(TK)
                params[k] = x
                g.append((o, ref) + tuple(params))
    # The gain/loss split at x = outcome − reference: ±0 (−0 only from −0 − +0), ±the smallest subnormal, ±1, with
    # exponents that are odd integers (pow(−0, 1) is −0), even and fractional.
    for o, ref in [(-0.0, 0.0), (0.0, 0.0), (TINY, 0.0), (0.0, TINY), (-TINY, 0.0), (1.0, 0.0), (0.0, 1.0),
                   (nxt(1.0), 1.0), (1.0, nxt(1.0)), (MIN_POSITIVE, 0.0), (0.0, MIN_POSITIVE)]:
        for a in (1.0, 2.0, 3.0, 0.5, TK92_ALPHA):
            g += [(o, ref, a, a, TK92_LAMBDA), (o, ref, a, a, 1.0)]
    # Overflow: the difference itself (1e308 − (−1e308)), the power, and λ times the power.
    g += [(1e308, -1e308, 0.88, 0.88, 2.25), (MAXF, -MAXF) + TK, (-MAXF, MAXF) + TK, (1e300, 0.0, 2.0, 2.0, 2.25),
          (0.0, 1e300, 2.0, 2.0, 2.25), (0.0, 1.0, 0.88, 0.88, MAXF), (0.0, 2.0, 0.88, 0.88, MAXF),
          (MAXF, 0.0, 1.0, 1.0, 1.0), (0.0, MAXF, 1.0, 1.0, nxt(1.0)), (0.0, MAXF, 1.0, 1.0, 1.0)]
    g += [(200.0, 100.0, 0.88, 0.88, 2.25), (0.0, 100.0, 0.88, 0.88, 2.25), (100.0, 100.0, 0.88, 0.88, 2.25),
          (150.0, 100.0, 0.88, 0.88, 2.25), (100.0, 0.0) + TK, (-100.0, 0.0) + TK]
    for _ in range(300):
        g.append((r.uniform(-1000.0, 1000.0), r.uniform(-1000.0, 1000.0), r.uniform(0.5, 1.0), r.uniform(0.5, 1.0),
                  r.uniform(1.0, 3.0)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0), r.log_uniform(-3.0, 3.0),
                  r.log_uniform(-3.0, 3.0), r.log_uniform(-3.0, 300.0)))
    return g


LIM = 1.0 + 1e-9


def expected_utility_grid(r):
    g = [()]
    g += [((p, u),) for p in UNIT_EDGES for u in EDGES]
    # Check order across pairs: an invalid probability or utility in the first or the second pair.
    for p in (NAN, -1.0, 2.0):
        g += [((p, 1.0), (0.5, NAN)), ((0.5, NAN), (p, 1.0)), ((0.5, 1.0), (p, 1.0))]
    g += [((0.5, 1.0), (0.5, INF)), ((0.5, -INF), (0.6, 1.0)), ((0.7, 1.0), (0.7, NAN))]
    # The sum at 1 + 1e-9: exactly at the limit, and a ulp either side, after one, two and three additions.
    for total in (prv(LIM), LIM, nxt(LIM), nxt(nxt(LIM)), 1.0, prv(1.0), nxt(1.0)):
        g.append(((1.0, 2.0), (total - 1.0, 3.0)))
        g.append(((0.5, 2.0), (0.5, -1.0), (total - 1.0, 3.0)))
        g.append(((total - 1.0, 3.0), (1.0, 2.0)))
        g.append(((0.25, 1.0), (0.25, 1.0), (0.5, 1.0), (total - 1.0, 7.0)))
    # Overflow of the sum (ComputationError) and the bounded extremes 1.1.0's test keeps finite.
    g += [((0.5, 1e308), (0.5, MAXF)), ((1.0, MAXF), (0.0, 1.0)), ((0.5, -MAXF), (0.5, -MAXF), (0.0, -MAXF)),
          ((1.0, MAXF), (5e-10, MAXF)), ((1.0, -MAXF), (5e-10, -MAXF)), ((1.0, MAXF), (1e-10, MAXF)),
          ((0.5, MAXF), (0.5, -MAXF)), ((1.0, -0.0),), ((0.5, -0.0), (0.5, -0.0)), ((0.5, 100.0), (0.5, 0.0)),
          ((1.0, 42.0),), ((-1.0, 100.0), (3.0, 10.0)), ((0.7, 1.0), (0.7, 1.0)), ((0.25, 8.0),),
          ((0.2, 100.0), (0.5, 20.0), (0.3, -40.0))]
    for _ in range(300):                 # a partition of [0, 1] by sorted cuts, utilities in a study's range
        k = r.int(1, 8)
        cuts = sorted(r.unit() for _ in range(k - 1))
        bounds = [0.0] + cuts + [1.0]
        g.append(tuple((bounds[j + 1] - bounds[j], r.uniform(-100.0, 100.0)) for j in range(k)))
    for _ in range(100):                 # long lists, probabilities free (often summing past 1)
        k = r.int(1, 64)
        g.append(tuple((r.unit() / k * 1.2, r.signed_log_uniform(-300.0, 300.0)) for _ in range(k)))
    return g


def anchoring_grid(r):
    g = [(a, t, k) for a in EDGES for t in EDGES for k in EDGES]
    for k in UNIT_EDGES:
        g += [(50.0, 100.0, k), (MAXF, -MAXF, k), (-0.0, 0.0, k)]
    g += [(50.0, 100.0, 0.0), (50.0, 100.0, 1.0), (50.0, 100.0, 0.5)]
    for _ in range(300):
        g.append((r.uniform(0.0, 1000.0), r.uniform(0.0, 1000.0), r.unit()))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0), r.unit()))
    return g


def satisfice_grid(r):
    g = [((), 0.0), ((), NAN), ((3.0, 5.0, 8.0, 2.0), 5.0), ((1.0, 2.0, 3.0), 10.0)]
    for a in EDGES:
        g += [((x,), a) for x in EDGES]
    g += [((NAN, 1.0, NAN), 0.5), ((NAN, NAN), NAN), ((-0.0,), 0.0), ((0.0,), -0.0), ((-INF, INF), MAXF),
          ((1.0, 2.0, 2.0, 3.0), 2.0), ((prv(2.0), 2.0), 2.0), ((nxt(2.0), 2.0), 2.0)]
    for _ in range(300):
        k = r.int(0, 20)
        opts = tuple(r.uniform(0.0, 10.0) for _ in range(k))
        g.append((opts, r.uniform(0.0, 12.0)))
    return g


def regret_grid(r):
    g = [(c, b) for c in EDGES for b in EDGES]
    g += [(70.0, 100.0), (100.0, 80.0), (0.0, -0.0), (-0.0, 0.0), (5.0, 5.0), (-MAXF, MAXF), (MAXF, -MAXF)]
    for _ in range(300):
        g.append((r.uniform(-100.0, 100.0), r.uniform(-100.0, 100.0)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0)))
    return g


def weighting_grid(r):
    ps = UNIT_EDGES + [prv(prv(1.0)), 1.0 - pow2(-51), 0.5, 0.01, 0.05, 0.1, 0.9, 0.99, 0.3, 1e-300, 1e-20]
    gammas = EDGES + [MIN_GAMMA, prv(MIN_GAMMA), nxt(MIN_GAMMA), 0.25, TK92_GAMMA_GAINS, TK92_GAMMA_LOSSES, 3.0, 100.0]
    g = [(p, gm) for p in ps for gm in gammas]
    for p, gm in [(0.01, 0.61), (0.05, 0.61), (0.1, 0.61), (0.5, 0.61), (0.9, 0.61), (0.99, 0.61), (0.01, 0.69),
                  (0.1, 0.69), (0.5, 0.69), (0.9, 0.69), (0.5, 0.25), (-0.1, 0.61), (1.1, 0.61), (0.5, 0.0),
                  (0.3, 0.61)]:
        g.append((p, gm))
    for j in range(1, 10001, 97):         # 1.1.0's monotonicity sweep at the floor, sampled
        g.append((j / 10000.0, MIN_GAMMA))
    for _ in range(300):
        g.append((r.unit(), r.uniform(MIN_GAMMA, 1.5)))
    for _ in range(100):
        g.append((r.log_uniform(-300.0, 0.0), r.uniform(MIN_GAMMA, 5.0)))
    return g


# ── the module ──

def emit():
    m = Module(MOD)

    def fl(args):
        return [f(x) for x in args]

    def pairs(args):
        return [v(len(args))] + [f(x) for pr in args for x in pr]

    r = Rng(0xDEC1_0003)
    model.rows(m, "decision::prospect_theory_value", "C", prospect_theory_value, prospect_grid(r), fl)
    model.rows(m, "decision::expected_utility", "B", lambda *prs: expected_utility(prs),
               expected_utility_grid(r), pairs)
    model.rows(m, "decision::anchoring_bias", "B", anchoring_bias, anchoring_grid(r), fl)
    seen = set()
    for opts, a in satisfice_grid(r):
        ins = [v(len(opts))] + [f(x) for x in opts] + [f(a)]
        if wire_list(ins) in seen:
            continue
        seen.add(wire_list(ins))
        k = satisfice(opts, a)
        m.row("decision::satisfice", "A", ins, [none() if k is None else i(k)])
    model.rows(m, "decision::regret", "B", regret, regret_grid(r), fl)
    model.rows(m, "decision::probability_weighting", "C", probability_weighting, weighting_grid(r), fl)
    return m
