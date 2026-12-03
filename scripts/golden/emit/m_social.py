"""`social.tsv` (M5 part 4): Rust 1.1.0's src/social.rs, transcribed statement for statement and evaluated in binary64
(port plan §3.1) on emit/model.py's validators and the correctly rounded exp and pow. validate.py re-derives every row
from its own reading of the source.

Rows, each fn with one class (port plan §6):
- `social::asch_conformity` i:group_size f:unanimity f:max_conformity f:k → f: or E: (C: exp);
- `social::social_impact` f:strength i:num_sources f:exponent, and `::social_impact_diffusion` f:total i:num_targets
  f:exponent → f: or E: (C: pow);
- `social::kelley_attribution` CovariationInfo's three fields → e:AttributionType (A);
- `social::fundamental_attribution_error` the three fields, f:bias → the three fields, or E: (B);
- `social::social_comparison_shift` f:self f:other e:ComparisonDirection → f: or E: (B);
- `social::CovariationInfo::to_json` / `::from_json` (A, emit/structrows.py), `social::AttributionType` and
  `social::ComparisonDirection` `to_json` / `from_json` (A, emit/enumrows.py).
A usize at or past 2⁶³ keeps 1.1.0's value, noted ADR 0002 row 8 (the port refuses it before any work). bhava 2.0.0's
`attribution_type` call (port plan §2 item 8) is noted `bhava: attribution_type`: its three scores clamped to [0, 1]
into kelley_attribution.
The grid: 1.1.0's own test cases and bench inputs; each argument's edges with the others typical, and crosses of the
counts with k or the exponent (exp and pow at their underflow and at n = 0, 1, 2⁵³, 2⁶³ − 1); the [0, 1] and (0, 1]
ranges at their ends; kelley_attribution and the comparison's direction checks at 0.5 and at equal abilities from both
sides; the finite_result refusals on overflow; and seeded calls with full 53-bit significands alongside
`Rng.uniform`'s."""
from pathlib import Path

import rustsrc
from . import datafile, enumrows, structrows
from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng
from .model import EDGES, Refusal, div, exp, finite_result, nxt, powf, prv, validate_finite, validate_non_negative, \
    validate_positive
from .tsv import Module, e, err, f, i, wire_list

MOD = "social"
ENUMS = [("AttributionType", []), ("ComparisonDirection", [], [], [("social_comparison_shift", "weight")])]
ROOT = Path(__file__).resolve().parents[3]
DIRECTIONS = rustsrc.enum_variants(ROOT, MOD, "ComparisonDirection")
WEIGHT = rustsrc.fn_match_table(ROOT, MOD, "social_comparison_shift", "weight", "ComparisonDirection")
ROW8 = "ADR 0002 row 8: a usize at or past 2^63 is refused"
U64 = (1 << 64) - 1


# ── 1.1.0's social.rs ──

def asch_conformity(group_size, unanimity, max_conformity, k):
    validate_finite(unanimity)
    validate_finite(max_conformity)
    validate_positive(k)
    if not (0.0 <= unanimity <= 1.0):
        raise Refusal("InvalidParameter")
    if not (0.0 <= max_conformity <= 1.0):
        raise Refusal("InvalidParameter")
    size_effect = 1.0 - exp(-k * S.usize_as_f64(group_size))
    return max_conformity * size_effect * unanimity


def validate_impact_exponent(exponent):
    validate_positive(exponent)
    if exponent > 1.0:
        raise Refusal("InvalidParameter")


def social_impact(strength, num_sources, exponent):
    validate_non_negative(strength)
    validate_impact_exponent(exponent)
    if num_sources & U64 == 0:
        return 0.0
    return finite_result(strength * powf(S.usize_as_f64(num_sources), exponent))


def social_impact_diffusion(total, num_targets, exponent):
    validate_non_negative(total)
    validate_impact_exponent(exponent)
    if num_targets & U64 == 0:
        raise Refusal("InvalidParameter")
    return div(total, powf(S.usize_as_f64(num_targets), exponent))


def kelley_attribution(consensus, distinctiveness, consistency):
    if consistency < 0.5:
        return "Circumstantial"
    if consensus >= 0.5 and distinctiveness >= 0.5:
        return "External"
    return "Internal"


def fundamental_attribution_error(consensus, distinctiveness, consistency, bias):
    validate_finite(bias)
    if not (0.0 <= bias <= 1.0):
        raise Refusal("InvalidParameter")
    return consensus * (1.0 - bias), distinctiveness * (1.0 - bias), consistency


def social_comparison_shift(self_ability, other_ability, direction):
    validate_finite(self_ability)
    validate_finite(other_ability)
    raw_diff = other_ability - self_ability
    if direction == "Upward":
        consistent = raw_diff >= 0.0
    elif direction == "Downward":
        consistent = raw_diff <= 0.0
    else:
        consistent = True
    if not consistent:
        raise Refusal("InvalidParameter")
    return finite_result(WEIGHT[direction] * raw_diff)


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


def per_position(base, values, skip=()):
    out = []
    for pos in range(len(base)):
        if pos in skip:
            continue
        for x in values:
            b = list(base)
            b[pos] = x
            out.append(tuple(b))
    return out


COUNTS = [0, 1, 2, 3, 4, 5, 8, 10, 20, 100, 1000, 1 << 53, (1 << 53) + 1, (1 << 63) - 1, 1 << 63, U64]
UNIT = [NAN, INF, -INF, -1.0, -TINY, -0.0, 0.0, TINY, 0.37, 0.5, prv(1.0), 1.0, nxt(1.0), 2.0]
EXPONENTS = [NAN, INF, -INF, -1.0, -0.0, 0.0, TINY, MIN_POSITIVE, 1e-300, 0.1, 0.5, 0.999, prv(1.0), 1.0, nxt(1.0),
             1.5, 2.0, -2.0]


def asch_grid(r):
    g = [(3, 1.0, 0.37, 0.3), (1, 1.0, 0.37, 0.3), (5, 1.0, 0.37, 0.3), (20, 1.0, 0.37, 0.3), (5, 0.5, 0.37, 0.3),
         (0, 1.0, 0.37, 0.3), (4, 1.0, 0.37, 0.3)]
    g += [(n, 1.0, 0.37, 0.3) for n in COUNTS]
    g += [(5,) + t for t in per_position((1.0, 0.37, 0.3), UNIT + EDGES)]
    g += [(n, 1.0, 0.37, k) for n in COUNTS for k in (TINY, 1e-300, 0.3, 1.0, 750.0, MAXF, -1.0, NAN)]
    for pos in range(3):                            # check order: a bad value and a later one
        d = [0.5, 0.37, 0.3]
        d[pos] = NAN
        for later in range(pos + 1, 3):
            d2 = list(d)
            d2[later] = -1.0
            g.append((5,) + tuple(d2))
    g += [(5, 2.0, NAN, 0.3), (5, 2.0, 0.37, -1.0), (5, 0.5, 2.0, 0.3), (5, 2.0, 2.0, 0.3)]
    # model 2's gaps: 2^53 + 3 converts to 2^53 + 4 (ties to even), the one count a truncating conversion would show;
    # k checked before the range tests; a subnormal exp
    g += [((1 << 53) + 3, 1.0, 1.0, 2.0 ** -53), (3, 2.0, 0.37, NAN), (3, 1.0, 2.0, INF), (3, 1.0, 2.0, 0.0),
          (1, 1.0, 1.0, 720.0)]
    for _ in range(200):
        g.append((r.int(0, 30), r.unit(), r.unit() * 0.5, r.uniform(0.05, 2.0)))
    for _ in range(200):
        g.append((r.int(0, 30), full(r, 0.0, 1.0), full(r, 0.0, 0.5), full(r, 0.05, 2.0)))
    return g


def impact_grid(r):
    g = [(10.0, 4, 0.5), (10.0, 0, 0.5), (1.0, 1, 0.5), (1.0, 3, 0.5), (1.0, 8, 0.5), (1.0, 10, 0.5), (10.0, 5, 0.5),
         (1.0, 4, -2.0), (1.0, 4, 1.5), (-1.0, 4, 0.5), (20.0, 4, 0.5), (20.0, 4, 0.0), (10.0, 8, 0.5)]
    g += [(10.0, n, t) for n in COUNTS for t in EXPONENTS]
    g += [(s, 4, 0.5) for s in EDGES + [-TINY, -0.0]]
    g += [(MAXF, 2, 1.0), (MAXF, 1, 1.0), (1e308, 3, 0.5), (MAXF, U64 >> 1, 1.0), (-0.0, 0, 0.5), (NAN, 0, 0.5),
          (1.0, 0, NAN), (1.0, 0, 2.0)]
    # model 2's gaps: 1.1.0's own diffusion call (total = social_impact(10, 4, 0.5) = 20, one target); the strength or
    # total checked before the exponent and the zero count
    g += [(20.0, 1, 0.5), (NAN, 4, 2.0), (-1.0, 4, 2.0), (-1.0, 0, 0.5)]
    for _ in range(200):
        g.append((r.uniform(0.0, 20.0), r.int(0, 50), r.uniform(0.05, 1.0)))
    for _ in range(200):
        g.append((full(r, 0.0, 20.0), r.int(0, 50), full(r, 0.05, 1.0)))
    return g


def kelley_grid(r):
    v = [NAN, -INF, -1.0, -0.0, 0.0, prv(0.5), 0.5, nxt(0.5), 1.0, 2.0, INF]
    g = [(0.9, 0.9, 0.9), (0.1, 0.1, 0.9), (0.9, 0.9, 0.1), (0.1, 0.9, 0.1), (0.8, 0.3, 0.9)]
    g += [(a, b, c) for a in v for b in v for c in v]
    for _ in range(300):
        g.append((r.unit(), r.unit(), r.unit()))
    return g


def fae_grid(r):
    biases = [NAN, INF, -INF, -1.0, -TINY, -0.0, 0.0, TINY, 0.3, 0.5, prv(1.0), 1.0, nxt(1.0), 2.0]
    infos = [(0.9, 0.9, 0.9), (0.8, 0.3, 0.9), (-0.0, 0.0, -0.0), (NAN, INF, -INF), (MAXF, -MAXF, TINY)]
    g = [inf + (b,) for inf in infos for b in biases]
    # model 2's gaps: a subnormal halved (a tie to even, +0.0); the least normal halved to a subnormal; consistency
    # passed through untouched, NaN and out of range
    g += [(TINY, 0.9, 0.9, 0.5), (MIN_POSITIVE, 0.9, 0.9, 0.5), (0.9, 0.9, NAN, 0.5), (0.9, 0.9, 1.5, 0.5)]
    for _ in range(200):
        g.append((r.unit(), r.unit(), r.unit(), r.unit()))
    for _ in range(200):
        g.append((full(r, 0.0, 1.0), full(r, 0.0, 1.0), full(r, 0.0, 1.0), full(r, 0.0, 1.0)))
    return g


def comparison_grid(r):
    g = [(5.0, 8.0, "Upward"), (5.0, 3.0, "Downward"), (5.0, 5.0, "Lateral"), (5.0, 3.0, "Upward"),
         (3.0, 5.0, "Downward"), (5.0, 3.0, "Lateral")]
    for d in DIRECTIONS:
        g += [(a, b, d) for a in EDGES for b in EDGES]
        g += [(5.0, x, d) for x in steps(5.0, 3)]   # equal abilities from both sides
        g += [(0.0, -0.0, d), (-0.0, 0.0, d), (TINY, 0.0, d), (0.0, TINY, d), (MAXF, -MAXF, d), (-MAXF, MAXF, d),
              (1e308, -1e308, d)]
    for _ in range(300):
        a, b = r.uniform(0.0, 10.0), r.uniform(0.0, 10.0)
        g.append((a, b, DIRECTIONS[r.int(0, 2)]))
    for _ in range(300):
        a, b = full(r, 0.0, 10.0), full(r, 0.0, 10.0)
        g.append((a, b, "Upward" if b >= a else "Downward"))
    return g


def bhava_rows(r):
    """bhava's attribution_type: each score clamped to [0, 1] before kelley_attribution."""
    out = [((0.9, 0.9, 0.9), "bhava: attribution_type"), ((0.1, 0.1, 0.9), "bhava: attribution_type")]
    for _ in range(200):
        out.append((tuple(S.rust_clamp(r.uniform(-0.5, 1.5), 0.0, 1.0) for _ in range(3)), "bhava: attribution_type"))
    return out


def json_info_grid(r):
    g = [(0.8, 0.3, 0.9), (0.0, -0.0, NAN), (INF, -INF, 1e-7), (TINY, MIN_POSITIVE, MAXF)]
    for _ in range(60):
        g.append(tuple(r.signed_log_uniform(-310.0, 308.0) for _ in range(3)))
    return g


# ── the module ──

def emit():
    m = Module(MOD)
    r = Rng(0x9E2C_0504)

    def rows(fn, cls, fun, grid, ins_of, outs_of, noted=(), note_of=None):
        seen = set()
        for args, note in list(noted) + [(a, None) for a in grid]:
            ins = ins_of(args)
            key = wire_list(ins)
            if key in seen:
                continue
            seen.add(key)
            try:
                outs = outs_of(fun(*args))
            except Refusal as x:
                outs = [err(x.variant)]
            m.row(fn, cls, ins, outs, note or (note_of(args) if note_of else None))

    one = lambda y: [f(y)]                                                 # noqa: E731
    fl = lambda a: [f(x) for x in a]                                       # noqa: E731
    rows("social::asch_conformity", "C", asch_conformity, asch_grid(r),
         lambda a: [i(a[0])] + [f(x) for x in a[1:]], one, note_of=lambda a: ROW8 if a[0] >= 1 << 63 else None)
    ig = impact_grid(r)
    impact_ins = lambda a: [f(a[0]), i(a[1]), f(a[2])]                     # noqa: E731
    row8 = lambda a: ROW8 if a[1] >= 1 << 63 else None                    # noqa: E731
    rows("social::social_impact", "C", social_impact, ig, impact_ins, one, note_of=row8)
    rows("social::social_impact_diffusion", "C", social_impact_diffusion, ig, impact_ins, one, note_of=row8)
    rows("social::kelley_attribution", "A", kelley_attribution, kelley_grid(r), fl,
         lambda y: [e("AttributionType", y)], bhava_rows(r))
    rows("social::fundamental_attribution_error", "B", fundamental_attribution_error, fae_grid(r), fl,
         lambda y: [f(x) for x in y])
    rows("social::social_comparison_shift", "B", social_comparison_shift, comparison_grid(r),
         lambda a: [f(a[0]), f(a[1]), e("ComparisonDirection", a[2])], one)
    structrows.to_json_rows(m, MOD, "CovariationInfo", json_info_grid(r))
    structrows.from_json_rows(m, MOD, "CovariationInfo", r)
    enumrows.json_rows(m, MOD, "AttributionType")
    enumrows.json_rows(m, MOD, "ComparisonDirection")
    return m


def sources():
    return [("src/social_data.cyr", datafile.source(MOD, ENUMS))]
