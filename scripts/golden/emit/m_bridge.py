"""`bridge.tsv` (M2 part 5): Rust 1.1.0's src/bridge.rs, transcribed statement for statement and evaluated in binary64
(port plan §3.1) on emit/model.py's correctly rounded primitives. validate.py re-derives every row from its own reading of
the source. `correlation_to_determination`, deprecated in 1.1.0, is not carried (plan D3, ADR 0002 row 12).

Rows, each fn with one class (port plan §6):
- `bridge::t_statistic_to_d_prime` f:t i:n (B: t / √n);
- `bridge::t_statistic_to_cohens_d` f:t i:n1 i:n2 (B);
- `bridge::variance_explained_to_reliability` f:proportion (A: a clamp);
- `bridge::correlation_effect_size` f:r → f:r² e:EffectSize.<Variant>, or E: (B);
- `bridge::loglog_regression_to_learning_rate` f:intercept f:slope → f:a f:b (C);
- `bridge::smoothing_alpha_to_stability` f:alpha (C: ln_1p);
- `bridge::posterior_to_odds` f:posterior (B);
- `bridge::logistic_coeff_to_odds_ratio` f:beta (C: exp);
- `bridge::variance_to_arousal` f:variance f:reference_variance (B);
- `bridge::z_score_to_valence` f:z (C: tanh);
- `bridge::f_statistic_to_eta_squared` f:f i:df_between i:df_within (B);
- `bridge::EffectSize::to_json` / `::from_json` (A, emit/enumrows.py).
A usize is any u64 (`i:` negative at or past 2⁶³): the three infallible bridges read it as Rust does (ADR 0002 row 19).
The grid: the 16 edges per argument (crossed in full), counts at 0, 1, 2, 3, the 2⁵³ edge, 2⁶³ and 2⁶⁴ − 1, 1.1.0's own
test cases, the branch points ±1 ulp (EffectSize's 0.1 / 0.3 / 0.5 and |r| = 1, the smoothing and odds cut-offs at 0 and
1, exp's and tanh's saturation), and seeded calls."""
import math

from . import datafile, enumrows, model
from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng, pow2
from .model import EDGES, Refusal, around, div, exp, nxt, prv, validate_finite
from .tsv import Module, e, f, i, err

import mpfr_ref

MOD = "bridge"
ENUMS = [("EffectSize", [])]


def ln_1p(x):
    return mpfr_ref.cr("ln_1p", x)


def tanh(x):
    return mpfr_ref.cr("tanh", x)


# ── 1.1.0's bridge.rs ──

def t_statistic_to_d_prime(t, n):
    if n == 0:
        return 0.0
    return div(t, math.sqrt(S.usize_as_f64(n)))


def t_statistic_to_cohens_d(t, n1, n2):
    if n1 == 0 or n2 == 0 or S.saturating_add(n1, n2) < 3:
        return 0.0
    return t * math.sqrt(1.0 / S.usize_as_f64(n1) + 1.0 / S.usize_as_f64(n2))


def variance_explained_to_reliability(p):
    return S.rust_clamp(p, 0.0, 1.0)


def correlation_effect_size(r):
    validate_finite(r)
    if abs(r) > 1.0:
        raise Refusal("InvalidParameter")
    abs_r = abs(r)
    if abs_r < 0.1:
        cat = "Negligible"
    elif abs_r < 0.3:
        cat = "Small"
    elif abs_r < 0.5:
        cat = "Medium"
    else:
        cat = "Large"
    return r * r, cat


def loglog_regression_to_learning_rate(intercept, slope):
    return exp(intercept), -slope


def smoothing_alpha_to_stability(alpha):
    if alpha != alpha:
        return NAN
    if alpha <= 0.0:
        return MAXF
    if alpha >= 1.0:
        return 0.0
    return div(-1.0, ln_1p(-alpha))


def posterior_to_odds(p):
    if p >= 1.0:
        return MAXF
    if p <= 0.0:
        return 0.0
    return div(p, 1.0 - p)


def logistic_coeff_to_odds_ratio(beta):
    return exp(beta)


def variance_to_arousal(variance, reference_variance):
    if reference_variance <= 0.0 or not S.is_finite(reference_variance):
        return 0.0
    return S.clamp01(div(variance, reference_variance))


def z_score_to_valence(z):
    return tanh(z)


def f_statistic_to_eta_squared(fv, df_between, df_within):
    if df_within == 0 or df_between == 0 or fv != fv or fv <= 0.0:
        return 0.0
    if math.isinf(fv):
        return 1.0
    num = fv * S.usize_as_f64(df_between)
    denom = num + S.usize_as_f64(df_within)
    if denom < 1e-15:
        return 0.0
    return S.rust_clamp(div(num, denom), 0.0, 1.0)


# ── grids ──

COUNTS = [0, 1, 2, 3, 4, 27, 30, 40, 100, (1 << 53) - 1, 1 << 53, (1 << 53) + 1, (1 << 63) - 1, 1 << 63,
          (1 << 64) - 1]


def d_prime_grid(r):
    g = [(t, n) for t in EDGES for n in COUNTS]
    g += [(2.0, 100), (2.0, 0), (3.2, 40)]
    for _ in range(300):
        g.append((r.uniform(-10.0, 10.0), r.int(1, 10000)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.word()))
    return g


def cohens_d_grid(r):
    ns = [0, 1, 2, 3, 10, 30, 90, (1 << 53) + 1, 1 << 63, (1 << 64) - 1]
    g = [(t, a, b) for t in (3.0, 1.0, -2.5, 0.0, -0.0, NAN, INF, MAXF, TINY) for a in ns for b in ns]
    g += [(t, 30, 30) for t in EDGES] + [(t, 1, 2) for t in EDGES]
    g += [(3.0, 30, 30), (3.0, 10, 90), (3.0, 0, 50), (3.0, 1, 1), (1.0, (1 << 64) - 1, 1)]
    for _ in range(300):
        g.append((r.uniform(-6.0, 6.0), r.int(1, 500), r.int(1, 500)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.word(), r.word()))
    return g


def clamp_grid(r):
    g = [(x,) for x in EDGES + [0.85, 1.5, -0.1, prv(1.0), nxt(1.0), 0.5]]
    for _ in range(300):
        g.append((r.uniform(-0.5, 1.5),))
    return g


def effect_grid(r):
    g = [(x,) for x in EDGES]
    for edge in (0.1, 0.3, 0.5, 1.0):
        for x in around(edge):
            g += [(x,), (-x,)]
    g += [(x,) for x in (0.05, 0.1, -0.29, 0.3, 0.5, -1.0, 1.5, 0.7, 0.0, -0.0)]
    for _ in range(300):
        g.append((r.uniform(-1.0, 1.0),))
    for _ in range(50):
        g.append((r.uniform(-1.5, 1.5),))
    return g


EXP_EDGES = [709.782712893384, 709.7827128933841, -745.1332191019411, -745.1332191019412, -708.3964185322641]


def loglog_grid(r):
    g = [(x, y) for x in EDGES for y in EDGES]
    for x in EXP_EDGES:
        g += [(y, -0.3) for y in (prv(x) if x > 0 else nxt(x), x, nxt(x) if x > 0 else prv(x))]
    g += [(math.log(10.0), -0.3)]
    for _ in range(300):
        g.append((r.uniform(0.0, 5.0), r.uniform(-0.8, 0.0)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 3.0), r.signed_log_uniform(-310.0, 308.0)))
    return g


def smoothing_grid(r):
    g = [(x,) for x in EDGES + [prv(1.0), nxt(1.0), 0.1, 0.5, 0.9, 1e-6, 1e-300, pow2(-53), pow2(-54), prv(MIN_POSITIVE),
                                2.0]]
    for _ in range(300):
        g.append((r.unit(),))
    for _ in range(100):
        g.append((r.log_uniform(-310.0, 0.0),))
    return g


def odds_grid(r):
    g = [(x,) for x in EDGES + [0.75, 0.5, prv(1.0), prv(prv(1.0)), nxt(1.0), pow2(-53), pow2(-1074)]]
    for _ in range(300):
        g.append((r.unit(),))
    for _ in range(100):
        g.append((1.0 - r.log_uniform(-16.0, 0.0),))
    return g


def coeff_grid(r):
    g = [(x,) for x in EDGES + [math.log(2.0)]]
    for x in EXP_EDGES:
        g += [(y,) for y in around(abs(x))] + [(-y,) for y in around(abs(x))]
    for _ in range(300):
        g.append((r.uniform(-5.0, 5.0),))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 3.0),))
    return g


def arousal_grid(r):
    g = [(x, y) for x in EDGES for y in EDGES]
    g += [(5.0, 10.0), (20.0, 10.0), (NAN, 1.0), (10.0, 10.0), (prv(10.0), 10.0), (nxt(10.0), 10.0)]
    for _ in range(300):
        g.append((r.uniform(0.0, 20.0), r.uniform(0.1, 15.0)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.signed_log_uniform(-310.0, 308.0)))
    return g


def valence_grid(r):
    g = [(x,) for x in EDGES + [3.0, -3.0, 19.06154746539849, 22.0, pow2(-27), pow2(-28), 1e-300]]
    for _ in range(300):
        g.append((r.uniform(-4.0, 4.0),))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 3.0),))
    return g


def eta_grid(r):
    dfs = [0, 1, 2, 27, 30, (1 << 53) + 1, 1 << 63, (1 << 64) - 1]
    g = [(x, a, b) for x in EDGES for a in dfs for b in dfs]
    g += [(5.0, 2, 27), (INF, 2, 30), (NAN, 2, 30), (0.0, 2, 27), (MAXF, 10, 1), (MAXF, 1, 1), (TINY, 1, 1)]
    for _ in range(300):
        g.append((r.uniform(0.0, 20.0), r.int(1, 10), r.int(1, 200)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-310.0, 308.0), r.word(), r.word()))
    return g


# ── the module ──

def emit():
    m = Module(MOD)

    def fl(args):
        return [f(x) for x in args]

    def tn(args):
        return [f(args[0])] + [i(n) for n in args[1:]]

    r = Rng(0xB21D_0005)
    model.rows(m, "bridge::t_statistic_to_d_prime", "B", t_statistic_to_d_prime, d_prime_grid(r), tn)
    model.rows(m, "bridge::t_statistic_to_cohens_d", "B", t_statistic_to_cohens_d, cohens_d_grid(r), tn)
    model.rows(m, "bridge::variance_explained_to_reliability", "A", variance_explained_to_reliability, clamp_grid(r),
               fl)
    seen = set()
    for args in effect_grid(r):
        ins = fl(args)
        key = " ".join("%016x" % model.bits(x) for x in args)
        if key in seen:
            continue
        seen.add(key)
        try:
            sq, cat = correlation_effect_size(*args)
            outs = [f(sq), e("EffectSize", cat)]
        except Refusal as x:
            outs = [err(x.variant)]
        m.row("bridge::correlation_effect_size", "B", ins, outs)
    seen = set()
    for args in loglog_grid(r):
        key = " ".join("%016x" % model.bits(x) for x in args)
        if key in seen:
            continue
        seen.add(key)
        a, b = loglog_regression_to_learning_rate(*args)
        m.row("bridge::loglog_regression_to_learning_rate", "C", fl(args), [f(a), f(b)])
    model.rows(m, "bridge::smoothing_alpha_to_stability", "C", smoothing_alpha_to_stability, smoothing_grid(r), fl)
    model.rows(m, "bridge::posterior_to_odds", "B", posterior_to_odds, odds_grid(r), fl)
    model.rows(m, "bridge::logistic_coeff_to_odds_ratio", "C", logistic_coeff_to_odds_ratio, coeff_grid(r), fl)
    model.rows(m, "bridge::variance_to_arousal", "B", variance_to_arousal, arousal_grid(r), fl)
    model.rows(m, "bridge::z_score_to_valence", "C", z_score_to_valence, valence_grid(r), fl)
    model.rows(m, "bridge::f_statistic_to_eta_squared", "B", f_statistic_to_eta_squared, eta_grid(r), tn)
    enumrows.json_rows(m, MOD, "EffectSize")
    return m


def sources():
    return [("src/bridge_data.cyr", datafile.source(MOD, ENUMS))]
