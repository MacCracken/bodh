"""`bayesian.tsv` (M4 part 1): Rust 1.1.0's src/bayesian.rs, transcribed statement for statement and evaluated in
binary64 (port plan §3.1) on emit/model.py's validators and correctly rounded primitives. validate.py re-derives every
row from its own reading of the source.

Rows, each fn with one class (port plan §6):
- `bayesian::bayes_posterior` f:prior f:likelihood f:likelihood_complement (B);
- `bayesian::likelihood_ratio` f:likelihood f:likelihood_complement (B);
- `bayesian::posterior_odds` f:prior_odds f:lr (B);
- `bayesian::odds_to_probability` f:odds (B, infallible: a bare f64, NaN for negative or NaN odds);
- `bayesian::probability_to_odds` f:p (B);
- `bayesian::base_rate_neglect` f:prior f:likelihood f:likelihood_complement f:base_rate_weight (B);
- `bayesian::conservative_updating` f:prior f:likelihood f:likelihood_complement f:conservatism (C: ln, exp);
- `bayesian::sequential_update` f:prior, then v:n and n pairs as 2n tokens `f:likelihood f:likelihood_complement`
  (C: the odds loop, and its log-odds fallback on ln and exp).
The grid: every argument over the 16 edges and the probabilities' own (±0, 2⁻¹⁰⁷⁴, MIN_POSITIVE, 1 and the ulps either
side of it), 1.1.0's own test cases (its evidence chains of up to 800 pairs among them), the branch points ±1 ulp
(P(E) at 0, by zeros and by underflow; the likelihood ratio's normal range, where log_likelihood_ratio switches to a
difference of logs; the odds loop's switch to log-odds when a ratio or the running odds leaves the normal range, from
below and from above; the conservatism's 0 shortcut; logit's ±∞ meeting an infinite update; exp's saturation in the
logistic; posterior odds at overflow; odds_to_probability's 1 + odds rounding), chains that cross the normal range and
come back, and seeded calls."""
from . import model
from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng, pow2
from .model import (EDGES, Refusal, around, div, exp, finite_result, ln, nxt, prv, validate_finite)
from .tsv import Module, f, v

MOD = "bayesian"


# ── 1.1.0's bayesian.rs ──

def validate_probability(p):
    validate_finite(p)
    if not 0.0 <= p <= 1.0:
        raise Refusal("InvalidParameter")


def bayes_posterior(prior, likelihood, likelihood_complement):
    validate_probability(prior)
    validate_probability(likelihood)
    validate_probability(likelihood_complement)
    p_evidence = likelihood * prior + likelihood_complement * (1.0 - prior)
    if p_evidence <= 0.0:
        raise Refusal("ComputationError")
    return (likelihood * prior) / p_evidence


def likelihood_ratio(likelihood, likelihood_complement):
    validate_probability(likelihood)
    if likelihood_complement <= 0.0 or likelihood_complement > 1.0 or not S.is_finite(likelihood_complement):
        raise Refusal("InvalidParameter")
    return likelihood / likelihood_complement


def posterior_odds(prior_odds, lr):
    validate_finite(prior_odds)
    validate_finite(lr)
    if prior_odds < 0.0:
        raise Refusal("InvalidParameter")
    if lr < 0.0:
        raise Refusal("InvalidParameter")
    return finite_result(prior_odds * lr)


def odds_to_probability(odds):
    if S.is_nan(odds) or odds < 0.0:
        return NAN
    if odds == INF:
        return 1.0
    return odds / (1.0 + odds)


def probability_to_odds(p):
    validate_finite(p)
    if not 0.0 <= p < 1.0:
        raise Refusal("InvalidParameter")
    return p / (1.0 - p)


def base_rate_neglect(prior, likelihood, likelihood_complement, base_rate_weight):
    validate_probability(prior)
    validate_probability(likelihood)
    validate_probability(likelihood_complement)
    validate_finite(base_rate_weight)
    if not 0.0 <= base_rate_weight <= 1.0:
        raise Refusal("InvalidParameter")
    effective_prior = base_rate_weight * prior + (1.0 - base_rate_weight) * 0.5
    return bayes_posterior(effective_prior, likelihood, likelihood_complement)


def conservative_updating(prior, likelihood, likelihood_complement, conservatism):
    validate_probability(prior)
    validate_probability(likelihood)
    validate_probability(likelihood_complement)
    validate_finite(conservatism)
    if not 0.0 <= conservatism <= 1.0:
        raise Refusal("InvalidParameter")
    llr = log_likelihood_ratio(likelihood, likelihood_complement)
    if conservatism == 0.0:
        return prior
    log_odds = logit(prior) + conservatism * llr
    if S.is_nan(log_odds):
        raise Refusal("ComputationError")
    return logistic(log_odds)


def sequential_update(prior, evidence):
    validate_probability(prior)
    if not evidence:
        return prior
    odds = div(prior, 1.0 - prior)
    if S.is_normal(odds):
        in_range = True
        for lh, lh_comp in evidence:
            validate_evidence(lh, lh_comp)
            ratio = div(lh, lh_comp)
            odds *= ratio
            if not (S.is_normal(ratio) and S.is_normal(odds)):
                in_range = False
                break
        if in_range:
            return odds / (1.0 + odds)
    return sequential_update_log_odds(prior, evidence)


def sequential_update_log_odds(prior, evidence):
    log_odds = logit(prior)
    for lh, lh_comp in evidence:
        validate_evidence(lh, lh_comp)
        log_odds += log_likelihood_ratio(lh, lh_comp)          # map_err: its ComputationError stays one
        if S.is_nan(log_odds):
            raise Refusal("ComputationError")
    return logistic(log_odds)


def validate_evidence(lh, lh_comp):
    validate_probability(lh)                                    # map_err: InvalidParameter either way
    validate_probability(lh_comp)


def logit(p):
    return ln(div(p, 1.0 - p))


def logistic(x):
    return div(1.0, 1.0 + exp(-x))


def log_likelihood_ratio(likelihood, likelihood_complement):
    if likelihood == 0.0 and likelihood_complement == 0.0:
        raise Refusal("ComputationError")
    ratio = div(likelihood, likelihood_complement)
    if S.is_normal(ratio):
        return ln(ratio)
    return ln(likelihood) - ln(likelihood_complement)


# ── grids ──

ONE_LO, ONE_HI = prv(1.0), nxt(1.0)
# The probabilities' edges: the unit interval's ends and the ulps past them, the tiniest values, and the bad ones.
PROBS = [0.0, -0.0, TINY, MIN_POSITIVE, 1e-18, 0.01, 0.05, 0.3, 0.5, 0.99, ONE_LO, 1.0, ONE_HI, -TINY, 2.0, NAN, INF,
         -INF]
P10 = [0.0, -0.0, TINY, 0.01, 0.5, ONE_LO, 1.0, ONE_HI, NAN, -TINY]
WEIGHTS = [0.0, -0.0, TINY, 0.5, ONE_LO, 1.0, ONE_HI, -TINY, NAN, INF]
RATIO_EDGES = []
for _lhc in (1.0, 0.75, 0.3):                    # lh / lhc at MIN_POSITIVE and at MAX, a ulp either side
    RATIO_EDGES += [(x, _lhc) for x in around(MIN_POSITIVE * _lhc) + around(pow2(-1022) * _lhc * 0.5)]
    RATIO_EDGES += [(_lhc, x) for x in around(_lhc / MAXF) + around(pow2(-1023) * _lhc)]
RATIO_EDGES += [(1.0, 1e-310), (1e-310, 1.0), (TINY, 1.0), (1.0, TINY), (TINY, TINY), (0.0, 0.5), (0.5, 0.0),
                (-0.0, 0.5), (0.5, -0.0), (0.0, 0.0), (-0.0, 0.0)]


def bayes_grid(r):
    g = [(p, a, b) for p in PROBS for a in PROBS for b in PROBS]
    g += [(0.01, 0.99, 0.05), (0.5, 1.0, 0.0), (0.3, 0.5, 0.5), (0.0, 0.99, 0.05), (-0.1, 0.5, 0.5), (0.5, 1.5, 0.5),
          (0.3, 1e-18, 3e-18), (0.5, 2e-16, 1e-16), (0.3, 0.9, 0.1), (0.3, 0.8, 0.2), (0.5, 0.9, 0.1)]
    # P(E) at 0 by underflow: lh · prior and lhc · (1 − prior) each round to 0, or one stays a subnormal.
    g += [(0.5, TINY, TINY), (0.5, 2.0 * TINY, 0.0), (0.5, 3.0 * TINY, TINY), (0.25, 2.0 * TINY, 2.0 * TINY),
          (ONE_LO, TINY, 1.0), (TINY, 1.0, 0.0), (TINY, 0.5, 0.0), (1.0, 0.0, 0.5), (0.0, 0.5, 0.0), (1.0, -0.0, 0.0),
          (MIN_POSITIVE, MIN_POSITIVE, MIN_POSITIVE)]
    for _ in range(300):
        g.append((r.unit(), r.unit(), r.unit()))
    for _ in range(100):
        g.append((r.log_uniform(-324.0, 0.0), r.log_uniform(-324.0, 0.0), r.log_uniform(-324.0, 0.0)))
    return g


def lr_grid(r):
    g = [(a, b) for a in PROBS + EDGES for b in PROBS + EDGES]
    g += [(0.9, 0.1), (0.5, 0.5)] + RATIO_EDGES
    for _ in range(300):
        g.append((r.unit(), r.unit()))
    for _ in range(100):
        g.append((r.log_uniform(-324.0, 0.0), r.log_uniform(-324.0, 0.0)))
    return g


def podds_grid(r):
    g = [(x, y) for x in EDGES for y in EDGES]
    g += [(1.0, 9.0), (1e300, 1e10), (3.0 / 7.0, 9.0), (-0.0, 5.0), (5.0, -0.0)]
    for y in around(1.0):                           # the product at MAX: MAX · (1 ± ulp)
        g += [(MAXF, y), (y, MAXF)]
    for x in around(pow2(512)):
        g += [(x, pow2(512)), (x, prv(pow2(512)))]
    for _ in range(300):
        g.append((r.log_uniform(-3.0, 3.0), r.log_uniform(-3.0, 3.0)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0)))
    return g


def o2p_grid(r):
    g = [(x,) for x in EDGES + PROBS]
    g += [(x,) for x in around(pow2(53)) + around(pow2(52)) + around(pow2(-53)) + around(MAXF) + [3.0, 9.0]]
    for _ in range(300):
        g.append((r.log_uniform(-20.0, 20.0),))
    for _ in range(100):
        g.append((r.signed_log_uniform(-324.0, 308.0),))
    return g


def p2o_grid(r):
    g = [(x,) for x in EDGES + PROBS]
    g += [(x,) for x in around(0.5) + around(1.0 - pow2(-26)) + [0.75, 1.0 - pow2(-53), 1.0 - pow2(-52)]]
    for _ in range(300):
        g.append((r.unit(),))
    for _ in range(100):
        g.append((r.log_uniform(-324.0, 0.0),))
    return g


def neglect_grid(r):
    g = [(p, a, b, w) for p in P10 for a in P10 for b in P10 for w in WEIGHTS]
    g += [(0.01, 0.99, 0.05, 0.0), (0.01, 0.99, 0.05, 1.0), (0.3, 0.8, 0.2, 1.0), (0.3, 0.8, 0.2, 0.5),
          (0.01, 0.99, 0.05, 0.3)]
    for _ in range(300):
        g.append((r.unit(), r.unit(), r.unit(), r.unit()))
    for _ in range(100):
        g.append((r.log_uniform(-324.0, 0.0), r.log_uniform(-324.0, 0.0), r.log_uniform(-324.0, 0.0), r.unit()))
    return g


CONS = [0.0, -0.0, TINY, 0.2, 0.5, ONE_LO, 1.0, ONE_HI, -TINY, NAN]
# Priors whose logit lands near exp's branch points in the logistic (overflow, the last subnormal, underflow, and where
# 1 + eˣ rounds to 1 or to eˣ), and toward 0 and 1.
PRIOR_SWEEP = ([pow2(-k) for k in (1, 2, 10, 30, 53, 54, 60, 100, 500, 1000, 1021, 1022, 1023, 1060, 1074)]
               + [1.0 - pow2(-k) for k in (2, 10, 30, 52, 53)] + [1e-300, 1e-320, 1e-16])


def conservative_grid(r):
    g = [(p, a, b, c) for p in P10 for a in P10 for b in P10 for c in CONS]
    g += [(0.3, 0.9, 0.1, 1.0), (0.3, 0.9, 0.1, 0.0), (0.3, 0.9, 0.1, 0.5), (0.5, 0.9, 0.1, 0.5), (1.0, 0.2, 0.8, 0.5),
          (1.0, 0.0, 0.5, 0.5), (0.3, 1.0, 0.0, 0.0), (0.3, 0.0, 0.0, 0.5), (0.3, 0.8, 0.2, 0.5), (0.0, 0.5, 0.0, 0.5),
          (0.0, 0.5, 0.0, 1.0), (1.0, 0.5, 0.0, 0.5), (0.0, 0.0, 0.5, 0.5), (-0.0, 0.5, 0.0, 0.5), (0.3, 0.0, 0.0, 0.0)]
    for lh, lhc in RATIO_EDGES:
        g += [(0.5, lh, lhc, 1.0), (0.3, lh, lhc, 0.5)]
    for p in PRIOR_SWEEP:
        g += [(p, 0.5, 0.5, 1.0), (p, 0.9, 0.1, 0.5), (p, 0.1, 0.9, 1.0), (p, 1.0, 1e-310, 1.0), (p, 1e-310, 1.0, 1.0)]
    for _ in range(300):
        g.append((r.unit(), r.unit(), r.unit(), r.uniform(0.2, 0.5)))
    for _ in range(100):
        g.append((r.log_uniform(-324.0, 0.0), r.log_uniform(-324.0, 0.0), r.log_uniform(-324.0, 0.0), r.unit()))
    return g


def chain(lh, n):
    """1.1.0's no-saturation chain: n confirming pairs (lh, 1 − lh), then n disconfirming (1 − lh, lh)."""
    return ((lh, 1.0 - lh),) * n + ((1.0 - lh, lh),) * n


def sequential_grid(r):
    g = [(p, ()) for p in PROBS]
    g += [(p, ((a, b),)) for p in P10 for a in P10 for b in P10]
    g += [(p, ((0.9, 0.1), (a, b))) for p in (0.5, 0.0, 1.0) for a in P10 for b in P10]
    # 1.1.0's tests.
    for lh, n in ((0.6, 91), (0.8, 27), (0.9, 17), (0.99, 9), (0.9, 400)):
        g.append((0.5, chain(lh, n)))
    four = ((0.9, 0.1), (0.3, 0.6), (0.75, 0.2), (0.05, 0.5))
    g += [(p, four) for p in (1e-12, 0.01, 0.3, 0.5, 0.97)]
    g += [(0.01, ((0.99, 0.05),)), (1.5, ()), (NAN, ()), (0.5, ((1.2, 0.3),)), (0.5, ((0.0, 0.5), (0.5, 0.0))),
          (0.5, ((0.0, 0.0),)), (0.5, ((0.0, 0.5),)), (0.5, ((0.5, 0.0),)), (0.5, ((0.9, 0.1),)),
          (0.5, ((0.8, 0.2), (0.8, 0.2))), (0.5, ((0.8, 0.2),)), (0.7, ()), (0.5, ((0.9, 0.1), (0.8, 0.2), (0.7, 0.3)))]
    # The switch to log-odds: the running odds at MIN_POSITIVE (two ratios of 2^-511, or a ulp below) and at MAX (two of
    # 2^512, or a ulp below), a ratio leaving the normal range, then evidence back.
    for x in around(pow2(-511)):
        g += [(0.5, ((x, 1.0), (pow2(-511), 1.0))), (0.5, ((x, 1.0), (pow2(-511), 1.0), (1.0, pow2(-511))))]
    for x in around(pow2(-512)):
        g += [(0.5, ((1.0, x), (1.0, pow2(-512)))), (0.5, ((1.0, x), (1.0, pow2(-512)), (pow2(-512), 1.0)))]
    for lh, lhc in RATIO_EDGES:
        g += [(0.5, ((lh, lhc),)), (0.3, ((0.9, 0.1), (lh, lhc), (0.1, 0.9)))]
    for p in PRIOR_SWEEP:                           # odds = p / (1 − p) at the normal range's ends
        g += [(p, ((0.9, 0.1),)), (p, ((0.5, 0.5),)), (p, ((0.1, 0.9), (0.9, 0.1)))]
    # An impossible item ends the fast path before an invalid one: the log path refuses it as ComputationError.
    g += [(0.5, ((0.0, 0.0), (1.5, 0.3))), (0.5, ((0.5, 0.0), (1.5, 0.3))), (0.5, ((0.9, 0.1), (NAN, 0.3))),
          (0.0, ((1.5, 0.3),)), (0.0, ((0.5, 0.0),)), (1.0, ((0.0, 0.5),)), (1.0, ((0.5, 0.5), (0.0, 0.3))),
          (0.5, ((0.5, 0.0), (0.0, 0.5))), (0.5, ((0.5, 0.0), (0.5, 0.5))), (-0.0, ((0.5, 0.5),))]
    # Model 2's three: the running odds the largest subnormal from two normal ratios (the log path), exactly MAX (the
    # fast path completes), and an invalid pair before an impossible one (InvalidParameter on either path).
    g += [(0.5, ((float.fromhex("0x1.ffffffffffffep-512"), 1.0), (pow2(-511), 1.0))),
          (0.5, ((1.0, pow2(-512)), (prv(1.0), pow2(-512)))),
          (0.5, ((1.5, 0.5), (0.0, 0.0))), (0.5, ((0.0, 0.5), (1.5, 0.5), (0.5, 0.0)))]
    # Chains that leave the normal range and come back (ln 9 ≈ 2.2 nats an item; past 709 nats the odds overflow).
    for lh, n in ((0.9, 330), (0.9, 500), (0.99, 160), (0.999999, 60), (0.7, 900)):
        g.append((0.5, chain(lh, n)))
        g.append((0.3, ((lh, 1.0 - lh),) * n + ((0.5, 0.5),)))
    for _ in range(300):
        k = r.int(1, 8)
        g.append((r.unit(), tuple((r.unit(), r.unit()) for _ in range(k))))
    for _ in range(100):
        k = r.int(1, 16)
        g.append((r.log_uniform(-324.0, 0.0), tuple((r.log_uniform(-324.0, 0.0), r.log_uniform(-324.0, 0.0))
                                                    for _ in range(k))))
    return g


# ── the module ──

def emit():
    m = Module(MOD)

    def fl(args):
        return [f(x) for x in args]

    r = Rng(0xBA7E_0401)
    model.rows(m, "bayesian::bayes_posterior", "B", bayes_posterior, bayes_grid(r), fl)
    model.rows(m, "bayesian::likelihood_ratio", "B", likelihood_ratio, lr_grid(r), fl)
    model.rows(m, "bayesian::posterior_odds", "B", posterior_odds, podds_grid(r), fl)
    model.rows(m, "bayesian::odds_to_probability", "B", odds_to_probability, o2p_grid(r), fl)
    model.rows(m, "bayesian::probability_to_odds", "B", probability_to_odds, p2o_grid(r), fl)
    model.rows(m, "bayesian::base_rate_neglect", "B", base_rate_neglect, neglect_grid(r), fl)
    model.rows(m, "bayesian::conservative_updating", "C", conservative_updating, conservative_grid(r), fl)
    model.rows(m, "bayesian::sequential_update", "C", sequential_update, sequential_grid(r),
               lambda a: [f(a[0]), v(len(a[1]))] + [f(x) for pr in a[1] for x in pr])
    return m
