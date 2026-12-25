"""`math.tsv`: every f64 primitive bodh 1.1.0's library calls (port plan §8.1), and exp_m1, which 2.1 calls (ADR 0005),
over special values and bodh's argument ranges, with the value the port must give.

- **C** (0 ulp against the accurate value): exp, exp_m1, ln, ln_1p, log2, powf, tanh, atan2, correctly rounded (MPFR).
  `f64::powi` is plan D5: the general `powi(x, n)` site is the correctly rounded `pow(x, n)` (ADR 0002 row 11).
- **B**: `f64::powi2`, `powi(x, 2)` = `x * x` (plan D5).
- **A**: sqrt, abs, max, min, clamp, bodh's clamp01, is_finite / is_nan / is_normal, the −0.0-seeded `sum`,
  `usize as f64`, `usize::saturating_add`, and f32 `+` / `-` (f32 values travel as their exact f64 widening)."""
import math

from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng, pow2, specials
from .tsv import Module, bits, f, from_bits, i, v
import mpfr_ref

F32_MAX = 3.4028234663852886e38
F32_TINY = 1.401298464324817e-45


def wide(seed, n):
    out = specials()
    for k in range(-1074, 1024, 16):
        x = pow2(k)
        out.extend([x, -x])
    r = Rng(seed)
    out.extend(r.signed_log_uniform(-300.0, 300.0) for _ in range(n))
    return out


def sweep(seed, n, lo, hi):
    r = Rng(seed)
    return [r.uniform(lo, hi) for _ in range(n)]


def log_sweep(seed, n, lo, hi):
    r = Rng(seed)
    return [r.log_uniform(lo, hi) for _ in range(n)]


def signed_log_sweep(seed, n, lo, hi):
    r = Rng(seed)
    return [r.signed_log_uniform(lo, hi) for _ in range(n)]


def neighbours(xs):
    """Each value with its two binary64 neighbours (the branch-point rule: at, one ulp below, one above)."""
    out = []
    for x in xs:
        out.extend([x, from_bits(bits(x) - 1) if x > 0.0 else from_bits(bits(x) + 1), from_bits(bits(x) + 1)])
    return out


def unary_c(m, fn, xs):
    name = fn.split("::")[1]
    for x in xs:
        m.row(fn, "C", [f(x)], [f(mpfr_ref.cr(name, x))])


def binary_c(m, fn, pairs):
    name = fn.split("::")[1]
    for x, y in pairs:
        m.row(fn, "C", [f(x), f(y)], [f(mpfr_ref.cr2(name, x, y))])


def grid(xs):
    return [(x, y) for x in xs for y in xs]


def to_f32_list(xs):
    return [S.to_f32(x) for x in xs]


def emit():
    m = Module("math")

    # ── class C: the transcendentals, correctly rounded ──
    ex = wide(0xB0D1, 300) + sweep(0xB0D2, 1500, -745.5, 709.8) + sweep(0xB0D3, 600, -60.0, 5.0)
    ex += signed_log_sweep(0xB0D4, 300, -20.0, 0.0) + neighbours([709.782712893384, -745.1332191019411, -708.3964])
    unary_c(m, "f64::exp", ex)
    em = wide(0xB0F5, 300) + sweep(0xB0F6, 900, -45.0, 0.0) + sweep(0xB0F7, 300, 0.0, 709.7)
    em += [-x for x in log_sweep(0xB0F8, 900, -20.0, 1.0)] + signed_log_sweep(0xB0F9, 300, -20.0, 0.0)
    em += neighbours([709.782712893384, -37.42994775023705])        # overflow, and where the result rounds to -1
    unary_c(m, "f64::exp_m1", em)
    ln = specials() + [-1.0] + log_sweep(0xB0E1, 1500, -308.0, 308.0) + sweep(0xB0E2, 600, 0.0, 1.0)
    r = Rng(0xB0E3)
    for _ in range(300):
        d = r.log_uniform(-16.0, -1.0)
        ln += [1.0 + d, 1.0 - d]
    unary_c(m, "f64::ln", ln)
    l1 = specials() + [-1.0, -0.5, -0.9999999999999999] + signed_log_sweep(0xB0F1, 600, -300.0, 2.0)
    l1 += [-min(x, 0.9999999999999999) for x in log_sweep(0xB0F2, 600, -20.0, 0.0)]   # −α for α in (0, 1)
    unary_c(m, "f64::ln_1p", l1)
    l2 = [float(n) for n in range(1, 2002)] + specials() + log_sweep(0xB021, 600, -300.0, 300.0)
    l2 += log_sweep(0xB022, 400, -3.0, 6.0)   # Fitts' 2D/W and D/W + 1
    unary_c(m, "f64::log2", l2)
    th = specials() + sweep(0xB7A1, 800, -40.0, 40.0) + signed_log_sweep(0xB7A2, 400, -20.0, 2.0)
    th += neighbours([19.06154746539849, 0.5493061443340549])
    unary_c(m, "f64::tanh", th)

    pw = grid(specials() + [0.5, 2.0, -2.0, 0.88, -0.5])
    r = Rng(0xB0A1)
    exps = [0.88, 0.61, 0.69, 0.28, 0.33, 0.5, 0.67, 1.0, 1.33, 1.45, 3.5, -0.5, -0.2, -0.4, 2.0]
    for _ in range(600):   # Stevens, TK92's value and weighting, the power law, social impact
        pw.append((r.log_uniform(-6.0, 6.0), exps[r.int(0, len(exps) - 1)]))
    for _ in range(600):   # p^γ and (1 − p)^γ
        p = r.unit()
        pw += [(p, r.uniform(0.28, 1.0)), (1.0 - p, r.uniform(0.28, 1.0))]
    for _ in range(400):   # ACT-R's t^(−d)
        pw.append((r.log_uniform(-3.0, 8.0), -r.uniform(0.0, 2.0)))
    for _ in range(400):
        pw.append((r.log_uniform(-3.0, 3.0), r.uniform(-50.0, 50.0)))
    binary_c(m, "f64::powf", pw)
    pi = []
    for _ in range(400):   # plan D5: the spacing interval's ease^(repetition − 1)
        pi.append((r.uniform(1.3, 3.0), r.int(0, 60)))
    for x in specials() + [-2.0, -0.5, 0.5, 2.0, 10.0]:
        for n in (0, 1, 2, 3, 31, 1000, -1, -2, 2147483647):
            pi.append((x, n))
    for x, n in pi:
        m.row("f64::powi", "C", [f(x), i(n)], [f(mpfr_ref.cr2("powf", x, float(n)))])
    at = grid(specials() + [0.5, -0.5])
    for _ in range(600):   # an Affect's (arousal, valence) in [-1, 1]²
        at.append((r.uniform(-1.0, 1.0), r.uniform(-1.0, 1.0)))
    for _ in range(300):
        at.append((r.signed_log_uniform(-300.0, 300.0), r.signed_log_uniform(-300.0, 300.0)))
    binary_c(m, "f64::atan2", at)

    # ── class B: powi(x, 2) is x · x ──
    for x in specials() + sweep(0xB0B1, 300, -4.0, 4.0) + signed_log_sweep(0xB0B2, 300, -200.0, 200.0):
        m.row("f64::powi2", "B", [f(x)], [f(x * x)])

    # ── class A: exact operations and Rust's semantics ──
    for x in wide(0xB0C1, 300) + sweep(0xB0C2, 300, 0.0, 1e4) + [float(k * k) for k in range(1, 101)]:
        m.row("f64::sqrt", "A", [f(x)], [f(math.sqrt(x) if x >= 0.0 or x != x else NAN)])
    for x in wide(0xB0C3, 100):
        m.row("f64::abs", "A", [f(x)], [f(math.fabs(x))])
    mm = grid(specials())
    r = Rng(0xB0C4)
    for _ in range(80):
        x = r.signed_log_uniform(-30.0, 30.0)
        mm += [(x, x), (x, 0.0), (0.0, x), (x, -0.0), (x, NAN), (NAN, x), (x, MIN_POSITIVE)]
    for _ in range(200):
        mm.append((r.signed_log_uniform(-300.0, 300.0), r.signed_log_uniform(-300.0, 300.0)))
    for x, y in mm:
        m.row("f64::max", "A", [f(x), f(y)], [f(S.rust_max(x, y))])
        m.row("f64::min", "A", [f(x), f(y)], [f(S.rust_min(x, y))])
    bounds = [(0.0, 1.0), (-1.0, 1.0), (0.0, 0.0), (-0.0, 0.0), (0.0, INF), (-INF, INF), (0.5, 2.0)]
    for _ in range(40):
        a, c = r.signed_log_uniform(-10.0, 10.0), r.signed_log_uniform(-10.0, 10.0)
        bounds.append((a, c) if a <= c else (c, a))
    for lo, hi in bounds:
        probes = [lo, hi, 0.0, -0.0, NAN, INF, -INF, from_bits(bits(hi) + 1), r.signed_log_uniform(-10.0, 10.0)]
        for x in probes:
            m.row("f64::clamp", "A", [f(x), f(lo), f(hi)], [f(S.rust_clamp(x, lo, hi))])
    c01 = specials() + [0.5, 1.0000000000000002, 0.9999999999999999, -TINY, -0.0] + sweep(0xB0C5, 200, -2.0, 3.0)
    for x in c01:
        m.row("math::clamp01", "A", [f(x)], [f(S.clamp01(x))])
    preds = specials() + [from_bits(0xFFF8000000000000), from_bits(0x7FF0000000000001), -MAXF, -TINY,
                          from_bits(0x000FFFFFFFFFFFFF), -MIN_POSITIVE] + signed_log_sweep(0xB0C6, 40, -320.0, 300.0)
    for x in preds:
        m.row("f64::is_finite", "A", [f(x)], [i(S.is_finite(x))])
        m.row("f64::is_nan", "A", [f(x)], [i(S.is_nan(x))])
        m.row("f64::is_normal", "A", [f(x)], [i(S.is_normal(x))])
    sums = [[], [-0.0], [0.0], [-0.0, -0.0], [-0.0, 0.0], [0.0, -0.0], [1.0, -1.0], [-1.0, 1.0], [NAN], [INF, -INF],
            [MAXF, MAXF], [MAXF, -MAXF, 1.0], [0.1] * 10, [1e16, 1.0, -1e16], [TINY, TINY]]
    for _ in range(60):
        sums.append([r.signed_log_uniform(-10.0, 10.0) for _ in range(r.int(1, 40))])
    for xs in sums:
        m.row("f64::sum", "A", [v(len(xs))] + [f(x) for x in xs], [f(S.rust_sum(xs))])
    words = [0, 1, 2, 3, (1 << 53) - 1, 1 << 53, (1 << 53) + 1, (1 << 53) + 3, (1 << 63) - 1, 1 << 63, S.U64, S.U64 - 1]
    for k in range(54, 64):
        p = 1 << k
        half = 1 << (k - 53)
        words += [p | half, p | half | 1, p | (half >> 1), p + (half << 1) + half]
    for _ in range(100):
        words.append(r.next_u64() >> r.int(0, 63))
    for n in words:
        m.row("usize::as_f64", "A", [i(n)], [f(S.usize_as_f64(n))])
    sat = [(0, 0), (1, 2), (S.U64, 0), (S.U64, 1), (S.U64 - 5, 5), (S.U64 - 5, 6), (1 << 63, 1 << 63), (7, 9)]
    for _ in range(40):
        sat.append((r.next_u64() >> r.int(0, 63), r.next_u64() >> r.int(0, 63)))
    for a, c in sat:
        m.row("usize::saturating_add", "A", [i(a), i(c)], [i(S.saturating_add(a, c))])
    f32s = to_f32_list(specials() + [F32_MAX, -F32_MAX, F32_TINY, 0.1, 1.0 / 3.0, 5.0, 7.0, 1.0, 16777216.0,
                                     16777217.0] + sweep(0xB0C7, 120, -10.0, 10.0) + signed_log_sweep(0xB0C8, 60, -40.0, 38.0))
    r = Rng(0xB0C9)
    pairs = [(a, 1.0) for a in f32s] + [(F32_MAX, F32_MAX), (16777216.0, 1.0), (S.to_f32(0.1), S.to_f32(0.2))]
    for _ in range(300):
        pairs.append((f32s[r.int(0, len(f32s) - 1)], f32s[r.int(0, len(f32s) - 1)]))
    for a, c in pairs:
        m.row("f32::add", "A", [f(a), f(c)], [f(S.f32_add(a, c))])
        m.row("f32::sub", "A", [f(a), f(c)], [f(S.f32_sub(a, c))])
    return m
