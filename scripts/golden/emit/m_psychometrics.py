"""`psychometrics.tsv` (M4 part 3): Rust 1.1.0's src/psychometrics.rs, transcribed statement for statement and evaluated
in binary64 (port plan §3.1), its f32 reverse-keying in binary32 (emit/semantics.py). validate.py re-derives every row
from its own reading of the source.

Rows, each fn with one class (port plan §6); every function is arithmetic (`+ − × ÷ √`), so B:
- `psychometrics::cronbachs_alpha` and `::split_half_reliability`: the item matrix → f: or E:MeasurementError. The
  matrix is written as Rust's `&[Vec<f32>]`: `v:k`, then each item as `v:n` and its n scores (each the f32's exact f64
  widening). The port takes it flat, row-major, k × n (ADR 0002 row 6), so every row's items have one length;
- `psychometrics::score_dimension` v:n f:score… v:m i:index… f:max_score (f32s) → f: or E:MeasurementError;
- `psychometrics::likert_midpoint` i:min i:max (u32s) → f:;
- `psychometrics::raw_to_t_score` f:raw f:norm_mean f:norm_std → f: or E:InvalidParameter;
- `psychometrics::profile_distance` and `::profile_similarity`: a's five fields then b's → f:;
- `psychometrics::BigFiveProfile::to_json` / `::from_json`, `psychometrics::ItemResponse::to_json` / `::from_json` (A,
  emit/structrows.py; ItemResponse's fields are f32) and `psychometrics::BigFiveDimension::to_json` / `::from_json` (A,
  emit/enumrows.py).
The grid: 1.1.0's own test cases and bench inputs; every shape from 0 × 0 to 7 × 7 on Likert, quarter-point and
wide-range f32 data; a non-finite score at each position; the scale-aware zero-variance test at its threshold (found by
bisection over f32 bit patterns, six patterns either way) for the total and each half; split halves whose correlation
rounds to just above, at and just below −1 (the Spearman-Brown refusal); reverse keys at the range's edge, duplicated
and past 2⁶³; f32's reverse-keying at its rounding and overflow edges; profile_similarity's 1e-15 cut-off from both
sides; matrices of 64 to 1,000 respondents, on both sides of the port's move from frame scratch to the work-table pool;
and seeded calls. And bhava 2.1.0's trait_reliability call (port plan §2 item 8), noted `bhava: trait_reliability`: its
f32 item matrices passed to cronbachs_alpha untouched (its doc example and tests, then seeded Likert and [-1, 1]
matrices), first and from their own seed."""
import math
import struct
from pathlib import Path

from . import datafile, enumrows, structrows
from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng, pow2
from .model import EDGES, Refusal, div, nxt, prv, validate_finite, validate_positive
from .tsv import err, f, i, v, wire_list, Module

MOD = "psychometrics"
ENUMS = [("BigFiveDimension", [])]
ROOT = Path(__file__).resolve().parents[3]
EPS = 2.220446049250313e-16                          # f64::EPSILON
F32_MAX = S.to_f32(3.4028234663852886e38)
F32_TINY = pow2(-149)
U64 = (1 << 64) - 1


# ── 1.1.0's psychometrics.rs ──

def _measurement():
    return Refusal("MeasurementError")


def validate_sums(sums):
    if any(not S.is_finite(x) for x in sums):
        raise _measurement()


def is_zero_variance(var, data):
    scale = 0.0
    for x in data:
        scale = S.rust_max(scale, abs(x))           # .fold(0.0_f64, |m, x| m.max(x.abs()))
    tol = 4.0 * EPS * scale
    return var <= tol * tol


def variance(data):
    """variance_f32 (each score widened exactly) and variance_f64: the sample variance, two passes."""
    n = S.usize_as_f64(len(data))
    if n < 2.0:
        return 0.0
    mean = S.rust_sum(data) / n
    ss = S.rust_sum([(x - mean) * (x - mean) for x in data])   # math::powi(x − mean, 2) is x · x (plan D5)
    return ss / (n - 1.0)


def pearson(x, y):
    n = S.usize_as_f64(len(x))
    if n < 2.0:
        return None
    mean_x = S.rust_sum(x) / n
    mean_y = S.rust_sum(y) / n
    cov = var_x = var_y = 0.0
    for xi, yi in zip(x, y):
        dx = xi - mean_x
        dy = yi - mean_y
        cov += dx * dy
        var_x += dx * dx
        var_y += dy * dy
    if is_zero_variance(var_x, x) or is_zero_variance(var_y, y):
        return None
    return div(cov, math.sqrt(var_x * var_y))


def cronbachs_alpha(items):
    k = len(items)
    if k < 2:
        raise _measurement()
    n = len(items[0])
    if n < 2:
        raise _measurement()
    sum_item_var = 0.0
    for item in items:
        sum_item_var += variance(item)
    totals = [0.0] * n
    for item in items:
        for j, score in enumerate(item):
            totals[j] += score
    validate_sums(totals)
    var_total = variance(totals)
    if is_zero_variance(var_total, totals):
        raise _measurement()
    k_f = S.usize_as_f64(k)
    return (k_f / (k_f - 1.0)) * (1.0 - div(sum_item_var, var_total))


def split_half_halves(items):
    n = len(items[0])
    half1 = [0.0] * n
    half2 = [0.0] * n
    for idx, item in enumerate(items):
        target = half1 if idx % 2 == 0 else half2
        for j, score in enumerate(item):
            target[j] += score
    return half1, half2


def split_half_reliability(items):
    if len(items) < 4:
        raise _measurement()
    n = len(items[0])
    if n < 2:
        raise _measurement()
    half1, half2 = split_half_halves(items)
    validate_sums(half1)
    validate_sums(half2)
    r_half = pearson(half1, half2)
    if r_half is None:
        raise _measurement()
    if 1.0 + r_half <= 0.0:
        raise _measurement()
    return div(2.0 * r_half, 1.0 + r_half)


def likert_midpoint(lo, hi):
    return (float(lo) + float(hi)) / 2.0


def score_dimension(items, reverse_keyed, max_score):
    if not items:
        raise _measurement()
    if not S.is_finite(max_score):
        raise _measurement()
    if any((idx & U64) >= len(items) for idx in reverse_keyed):
        raise _measurement()
    if any(not S.is_finite(x) for x in items):
        raise _measurement()
    rev = {idx & U64 for idx in reverse_keyed}
    total = 0.0
    for idx, score in enumerate(items):
        if idx in rev:
            adjusted = S.f32_sub(S.f32_add(max_score, 1.0), score)   # (max_score + 1.0 − score) as f64, in f32
        else:
            adjusted = score
        total += adjusted
    return total / S.usize_as_f64(len(items))


def raw_to_t_score(raw, norm_mean, norm_std):
    validate_finite(raw)
    validate_finite(norm_mean)
    validate_positive(norm_std)
    return 50.0 + 10.0 * (raw - norm_mean) / norm_std


def profile_distance(a, b):
    d = [x - y for x, y in zip(a, b)]
    acc = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3] + d[4] * d[4]
    return math.sqrt(acc)


def profile_similarity(a, b):
    dot = S.rust_sum([x * y for x, y in zip(a, b)])
    mag_a = math.sqrt(S.rust_sum([x * x for x in a]))
    mag_b = math.sqrt(S.rust_sum([x * x for x in b]))
    if mag_a < 1e-15 or mag_b < 1e-15:
        return 0.0
    return div(dot, mag_a * mag_b)


# ── grids ──

def f32s(xs):
    return [S.to_f32(x) for x in xs]


def mat(rows):
    return [f32s(r) for r in rows]


REFERENCE = [[2.0, 3.0, 3.0, 4.0, 5.0], [1.0, 3.0, 2.0, 4.0, 4.0], [2.0, 2.0, 3.0, 5.0, 4.0]]
HIGH = [[1.0, 2.0, 3.0, 4.0, 5.0], [1.1, 2.1, 3.1, 4.1, 5.1], [0.9, 1.9, 2.9, 3.9, 4.9]]
BENCH_ALPHA = [[1.0, 2.0, 3.0, 4.0, 5.0, 3.0, 2.0, 4.0, 1.0, 5.0], [1.1, 2.1, 3.1, 4.1, 5.1, 3.1, 2.1, 4.1, 1.1, 5.1],
               [0.9, 1.9, 2.9, 3.9, 4.9, 2.9, 1.9, 3.9, 0.9, 4.9], [1.0, 2.0, 3.0, 4.0, 5.0, 3.0, 2.0, 4.0, 1.0, 5.0],
               [1.2, 2.2, 3.2, 4.2, 5.2, 3.2, 2.2, 4.2, 1.2, 5.2]]


def rust_cases():
    """1.1.0's tests and bench inputs (f32 literals rounded once to binary32)."""
    nan_ref = mat(REFERENCE)
    nan_ref[1][2] = NAN
    one_e9 = S.to_f32(1e-9)
    scaled = [[S.to_f32(x * one_e9) for x in item] for item in mat(REFERENCE)]   # x * 1e-9 in f32
    split_bench = [[float((i * 7 + j * 3) % 5 + 1) for j in range(50)] for i in range(10)]
    return [mat(HIGH), mat([[5.0, 1.0, 3.0, 2.0, 4.0], [1.0, 5.0, 2.0, 4.0, 3.0], [3.0, 2.0, 5.0, 1.0, 4.0]]),
            mat([[3.0, 3.0, 3.0], [3.0, 3.0, 3.0]]), mat([[1.0, 2.0, 3.0]]), mat(HIGH + [[1.0, 2.0, 3.0, 4.0, 5.0]]),
            mat(REFERENCE), mat(REFERENCE + [[1.0, 2.0, 4.0, 4.0, 5.0]]), nan_ref,
            nan_ref + [f32s([1.0, 2.0, 4.0, 4.0, 5.0])],
            [[] for _ in range(4)], [[3.0] for _ in range(4)],
            mat([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0], [2.0, 3.0, 4.0], [3.0, 3.0, 3.0]]), scaled, mat(BENCH_ALPHA),
            mat(split_bench), [], [[]], [[], []]]


def score_value(r, kind):
    if kind == 0:
        return float(r.int(1, 5))
    if kind == 1:
        return r.int(0, 28) * 0.25
    if kind == 2:
        return S.to_f32(r.uniform(-10.0, 10.0))
    return S.to_f32(r.signed_log_uniform(-44.0, 37.0))


def random_matrix(r, k, n, kind):
    return [[score_value(r, kind) for _ in range(n)] for _ in range(k)]


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_from_bits(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def bisect_f32(pred, lo, hi):
    """The smallest positive f32 d in [lo, hi] with pred(d) false, pred true at lo and false at hi (a monotone pred)."""
    a, b = f32_bits(lo), f32_bits(hi)
    while b - a > 1:
        mid = (a + b) // 2
        if pred(f32_from_bits(mid)):
            a = mid
        else:
            b = mid
    return b


def refuses(fun, items):
    try:
        fun(items)
        return False
    except Refusal:
        return True


def around_threshold(fun, build, est):
    """Matrices build(d) for the f32 d at the refusal threshold, six bit patterns either way."""
    b = bisect_f32(lambda d: refuses(fun, build(d)), S.to_f32(est / 4.0), S.to_f32(est * 4.0))
    return [build(f32_from_bits(b + k)) for k in range(-6, 7) if 1 <= b + k <= 0x7F7FFFFF]


def threshold_grid():
    g = []
    for big in (1073741824.0, 3.0, 0.75, -96.0, 1e30, 1e-30, 16777216.0):
        sb = S.to_f32(big)
        for n in (2, 3, 5):
            est = abs(sb) * 2.0 ** -50 * math.sqrt(n)
            # cronbach: totals [S + d, S, …]
            g.append(("a", around_threshold(cronbachs_alpha, lambda d: [[sb] * n, [d] + [0.0] * (n - 1)], est)))
            # split-half: half 1 is [S + d, S, …] and half 2 varies, then the same with the halves swapped
            var = [float(j % 3 + 1) for j in range(n)]
            g.append(("s", around_threshold(split_half_reliability,
                                            lambda d: [[sb] * n, var, [d] + [0.0] * (n - 1), [0.0] * n], est)))
            g.append(("s", around_threshold(split_half_reliability,
                                            lambda d: [var, [sb] * n, [0.0] * n, [d] + [0.0] * (n - 1)], est)))
    return g


def near_minus_one(r):
    """Split halves whose correlation rounds to within 3 ulps of −1 (40 of each), from 4000 seeded anti-linear data
    sets."""
    out = []
    count = {}
    lo, hi = prv(prv(prv(-1.0))), nxt(nxt(nxt(-1.0)))
    for _ in range(4000):
        n = r.int(2, 6)
        a = S.to_f32(r.uniform(-20.0, 20.0))
        x = [S.to_f32(r.uniform(-5.0, 5.0)) for _ in range(n)]
        y = [S.f32_sub(a, xi) for xi in x]
        items = [x, y, [0.0] * n, [0.0] * n]
        h1, h2 = split_half_halves(items)
        rh = pearson(h1, h2)
        if rh is not None and lo <= rh <= hi and count.get(rh, 0) < 40:
            count[rh] = count.get(rh, 0) + 1
            out.append(items)
    return out


def matrix_grid(r):
    g = list(rust_cases())
    for k in range(0, 8):
        for n in range(0, 8):
            for kind in range(4):
                g.append(random_matrix(r, k, n, kind))
    for bad in (NAN, INF, -INF):
        for p in range(12):
            m = random_matrix(r, 4, 3, 0)
            m[p // 3][p % 3] = bad
            g.append(m)
    m = random_matrix(r, 4, 3, 0)
    m[0][1], m[1][1] = INF, -INF                     # a respondent's sum ∞ − ∞
    g.append(m)
    m = random_matrix(r, 4, 3, 0)
    m[0][0], m[2][2] = INF, -INF
    g.append(m)
    m = random_matrix(r, 4, 3, 0)
    m[1][0] = NAN                                    # half 2 non-finite, half 1 finite
    g.append(m)
    g.append([[F32_MAX] * 3, [F32_MAX, -F32_MAX, F32_MAX], [-F32_MAX] * 3, [F32_MAX, F32_MAX, -F32_MAX]])
    g.append([[F32_TINY, 0.0, F32_TINY], [0.0, F32_TINY, F32_TINY], [F32_TINY, F32_TINY, 0.0], [0.0, 0.0, F32_TINY]])
    g.append([[-0.0] * 3] * 4)
    g.append(mat([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]))          # constant totals
    g.append(mat([[1.0, 2.0, 3.0], [9.0, 9.0, 9.0], [3.0, 2.0, 1.0], [9.0, 9.0, 9.0]]))   # r_half = −1 exactly
    g.append(mat([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]))   # r_half = 1
    g.append(mat([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 2.0, 1.0], [0.0] * 4, [0.0] * 4]))   # halves with zero covariance:
    # r_half = +0.0 exactly (a seeded matrix reached it while Rng.unit was dyadic)
    for scale in (pow2(-120), pow2(-60), pow2(60), pow2(100)):
        g.append([[S.to_f32(x * scale) for x in item] for item in REFERENCE + [[1.0, 2.0, 4.0, 4.0, 5.0]]])
    for _, ms in threshold_grid():
        g += ms
    g += near_minus_one(r)
    for _ in range(200):
        g.append(random_matrix(r, r.int(2, 12), r.int(2, 24), r.int(0, 3)))
    # the port's scratch moves from its frame to the work-table pool past 128 respondents (alpha's n f64s) and past 64
    # (split-half's 2n): both sides of each, and a long test
    for k, n in ((2, 128), (2, 129), (3, 200), (4, 64), (4, 65), (5, 300), (6, 1000)):
        for kind in (0, 2):
            g.append(random_matrix(r, k, n, kind))
    big = random_matrix(r, 4, 129, 0)
    big[3][128] = NAN
    g.append(big)
    g.append([[3.0] * 200, [4.0] * 200, [3.0] * 200, [4.0] * 200])
    # model 2's gaps: r_half rounding past 1 (Ok above 1), and the count and respondent checks before finiteness
    g.append(mat([[1.0, 1.0, 2.0], [5.0, 5.0, 10.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    g.append([[NAN, 1.0, 2.0]])
    g.append([[NAN], [1.0]])
    g.append([[NAN], [1.0], [2.0], [3.0]])
    return g


MAX_SCORES = [5.0, 7.0, 4.0, 3.0, 1.0, 0.0, -0.0, 10.0, 1.5, 0.1, 16777215.0, 16777216.0, 16777218.0, F32_MAX, -F32_MAX,
              F32_TINY, -1.0, NAN, INF, -INF]


def score_grid(r):
    g = [([3.0, 4.0, 5.0, 4.0], [], 5.0), ([3.0, 2.0, 4.0], [1], 5.0), ([], [], 5.0), ([1.0, INF], [], 5.0),
         ([1.0, 2.0], [], NAN), ([1.0, 2.0], [7], 5.0), ([0.0, 4.0], [0, 1], 3.0), ([0.0], [0], 3.0),
         ([], [0], NAN), ([NAN], [5], 5.0), ([NAN], [], INF),
         ([-0.0, -0.0], [], 5.0), ([1.0], [1], NAN)]       # model 2's gaps: the +0.0 total; max_score before index
    for ms in MAX_SCORES:
        for items in ([1.0, 2.0, 3.0, 4.0, 5.0], [0.1, 2.5, 4.75], [-F32_MAX, F32_MAX, 0.0], [F32_TINY, -0.0, 0.0],
                      [16777216.0, 1.0, 3.0]):
            items = f32s(items)
            n = len(items)
            for rev in ([], [0], [n - 1], list(range(n)), [0, 0], [1, 1, 1]):
                g.append((items, rev, S.to_f32(ms)))
    for n in range(0, 5):
        items = f32s([float(j + 1) for j in range(n)])
        for rev in ([n], [n + 3], [1 << 63], [U64], [0, n], [n, 0], [(1 << 63) - 1]):
            g.append((items, rev, 5.0))
    for bad in (NAN, INF, -INF):
        for p in range(4):
            items = f32s([1.0, 2.0, 3.0, 4.0])
            items[p] = bad
            g.append((items, [p], 5.0))
            g.append((items, [], 5.0))
    for _ in range(400):
        n = r.int(0, 12)
        kind = r.int(0, 3)
        items = [score_value(r, kind) for _ in range(n)]
        rev = [r.int(0, n) for _ in range(r.int(0, 4))] if n > 0 else []
        ms = S.to_f32(MAX_SCORES[r.int(0, len(MAX_SCORES) - 4)]) if r.int(0, 3) else score_value(r, kind)
        g.append((items, rev, ms))
    return g


U32 = [0, 1, 2, 3, 4, 5, 7, 10, 100, (1 << 31) - 1, 1 << 31, (1 << 32) - 2, (1 << 32) - 1]


def likert_grid(r):
    g = [(a, b) for a in U32 for b in U32]
    for _ in range(100):
        g.append((r.int(0, (1 << 32) - 1), r.int(0, (1 << 32) - 1)))
    return g


def t_grid(r):
    g = [(a, b, c) for a in EDGES for b in EDGES for c in EDGES]
    g += [(3.0, 3.0, 1.0), (4.0, 3.0, 1.0), (1e308, -1e308, 1.0), (MAXF, -MAXF, MIN_POSITIVE), (1.0, 0.0, TINY),
          (0.0, 5.0, 1.0)]                                 # model 2's gap: 50 + −50 = +0.0
    for _ in range(300):
        g.append((r.uniform(-10.0, 10.0), r.uniform(-10.0, 10.0), r.uniform(0.01, 5.0)))
    for _ in range(100):
        g.append((r.signed_log_uniform(-300.0, 300.0), r.signed_log_uniform(-300.0, 300.0),
                  r.log_uniform(-300.0, 300.0)))
    return g


def profile_grid(r):
    p1 = [3.5, 4.0, 2.5, 3.8, 2.0]
    p2 = [4.0, 3.0, 3.5, 2.8, 3.0]
    up = [1.0, 2.0, 3.0, 4.0, 5.0]
    g = [(p1, p1), ([1.0] * 5, [5.0] * 5), ([3.0, 4.0, 2.0, 5.0, 1.0], [3.0, 4.0, 2.0, 5.0, 1.0]), (up, up[::-1]),
         (p1, p2), ([0.0] * 5, p1), (p1, [0.0] * 5), ([-0.0] * 5, [-0.0] * 5), ([0.0] * 5, [-0.0] * 5)]
    # model 2's gaps: the −0.0 seed of `sum` reaching the cosine (−0.0); orthogonal (+0.0); a NaN magnitude with the
    # other below the cut-off; cosines rounding past ±1; ∞ − ∞ in the distance; a −0.0 difference
    g += [([1.0, -0.0, -0.0, -0.0, -0.0], [-0.0, 1.0, 1.0, 1.0, 1.0]),
          ([1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]),
          ([NAN, 1.0, 1.0, 1.0, 1.0], [0.0] * 5), ([1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0, 0.0]),
          ([1.0, 1.0, 1.0, 0.0, 0.0], [-1.0, -1.0, -1.0, 0.0, 0.0]), ([INF] + p1[1:], [INF] + p2[1:]),
          ([-0.0] + p1[1:], [0.0] + p1[1:])]
    for pos in range(5):
        for e in EDGES:
            a = list(p1)
            a[pos] = e
            g.append((a, p2))
            g.append((p2, a))
    for x in (1e-15, 1e-15 / math.sqrt(5.0), 1e-15 / 2.0):
        lo = x
        for _ in range(4):
            lo = prv(lo)
        y = lo
        for _ in range(9):
            g.append(([y, 0.0, 0.0, 0.0, 0.0], p1))
            g.append((p1, [y] * 5))
            g.append(([y, y, 0.0, 0.0, 0.0], [0.0, -y, 0.0, 0.0, 0.0]))
            y = nxt(y)
    for big in (1e154, 1e155, 1e200, MAXF):
        g.append(([big] * 5, p1))
        g.append(([big, -big, 0.0, 0.0, 0.0], [-big, big, 0.0, 0.0, 0.0]))
    for _ in range(200):
        g.append(([float(r.int(1, 5)) for _ in range(5)], [r.uniform(1.0, 5.0) for _ in range(5)]))
    for _ in range(100):
        g.append(([r.signed_log_uniform(-200.0, 200.0) for _ in range(5)],
                  [r.signed_log_uniform(-200.0, 200.0) for _ in range(5)]))
    return g


def json_profile_grid(r):
    g = [[3.5, 4.0, 2.5, 3.8, 2.0], [0.0, -0.0, NAN, INF, -INF], [TINY, MIN_POSITIVE, MAXF, -MAXF, 1e-7]]
    for _ in range(60):
        g.append([r.signed_log_uniform(-310.0, 308.0) for _ in range(5)])
    return g


def json_item_grid(r):
    g = [(4.0, 0.8), (0.0, -0.0), (NAN, INF), (-INF, 1.0), (F32_TINY, F32_MAX), (-F32_MAX, 0.1), (0.25, 1e-7)]
    g = [(S.to_f32(a), S.to_f32(b)) for a, b in g]
    for _ in range(80):
        g.append((S.to_f32(r.signed_log_uniform(-45.0, 38.0)), S.to_f32(r.signed_log_uniform(-45.0, 38.0))))
    return g


# ── the module ──

# ── bhava 2.1.0's call (port plan §2 item 8) ──

BHAVA_ALPHA = "bhava: trait_reliability"


def bhava_matrices():
    """cronbachs_alpha's item matrices as bhava 2.1.0's trait_reliability passes them, its f32 scores untouched: its
    psychology.rs doc example and tests (identical items, a NaN score, no items), then seeded f32 matrices of Likert
    and [-1, 1] trait scores (2 to 6 items, 2 to 12 respondents), from their own seed."""
    r = Rng(0xB4A7_B210)
    g = [mat([[3.0, 4.0, 5.0, 3.0, 4.0], [2.0, 3.0, 4.0, 3.0, 3.0], [4.0, 5.0, 5.0, 4.0, 5.0]]),
         mat([[3.0, 4.0, 5.0, 3.0, 4.0]] * 3), [f32s([1.0, NAN, 3.0]), f32s([2.0, 3.0, 4.0])], []]
    for kind in range(40):
        k, n = r.int(2, 6), r.int(2, 12)
        if kind % 2 == 0:
            g.append([[float(r.int(1, 5)) for _ in range(n)] for _ in range(k)])
        else:
            g.append([[S.to_f32(r.uniform(-1.0, 1.0)) for _ in range(n)] for _ in range(k)])
    return g


def matrix_tokens(items):
    out = [v(len(items))]
    for item in items:
        out += [v(len(item))] + [f(x) for x in item]
    return out


def emit():
    m = Module(MOD)
    r = Rng(0x9E2C_0403)

    def rows(fn, fun, grid, tokens, noted=()):
        seen = set()
        for args, note in [(a, BHAVA_ALPHA) for a in noted] + [(a, None) for a in grid]:
            ins = tokens(args)
            key = wire_list(ins)
            if key in seen:
                continue
            seen.add(key)
            try:
                outs = [f(fun(*args))]
            except Refusal as x:
                outs = [err(x.variant)]
            m.row(fn, "B", ins, outs, note)

    mg = matrix_grid(r)
    rows("psychometrics::cronbachs_alpha", cronbachs_alpha, [(x,) for x in mg], lambda a: matrix_tokens(a[0]),
         [(x,) for x in bhava_matrices()])
    rows("psychometrics::split_half_reliability", split_half_reliability, [(x,) for x in mg],
         lambda a: matrix_tokens(a[0]))
    rows("psychometrics::score_dimension", score_dimension, score_grid(r),
         lambda a: [v(len(a[0]))] + [f(x) for x in a[0]] + [v(len(a[1]))] + [i(k) for k in a[1]] + [f(a[2])])
    rows("psychometrics::likert_midpoint", likert_midpoint, likert_grid(r), lambda a: [i(a[0]), i(a[1])])
    rows("psychometrics::raw_to_t_score", raw_to_t_score, t_grid(r), lambda a: [f(x) for x in a])
    pg = profile_grid(r)
    rows("psychometrics::profile_distance", profile_distance, pg, lambda a: [f(x) for x in a[0] + a[1]])
    rows("psychometrics::profile_similarity", profile_similarity, pg, lambda a: [f(x) for x in a[0] + a[1]])
    structrows.to_json_rows(m, MOD, "BigFiveProfile", json_profile_grid(r))
    structrows.from_json_rows(m, MOD, "BigFiveProfile", r)
    structrows.to_json_rows(m, MOD, "ItemResponse", json_item_grid(r))
    structrows.from_json_rows(m, MOD, "ItemResponse", r)
    enumrows.json_rows(m, MOD, "BigFiveDimension")
    return m


def sources():
    return [("src/psychometrics_data.cyr", datafile.source(MOD, ENUMS))]
