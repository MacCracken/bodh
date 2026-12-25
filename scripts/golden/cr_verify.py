"""Verify ganita's correctly rounded exp, expm1, ln, pow, atan2, tanh, log1p and log2 as the pinned toolchain carries
them (lib/ganita.cyr), and src/mathx.cyr's t^(-1/2) (2.0.2), against MPFR (ADR 0003, port plan M0 probe P5), on every
target.

Adapted from ushma's scripts/oracle/cr_verify.py (ushma 2.0.0, itself kimiya's): its argument families for exp, ln,
pow, atan2 and tanh, with the published hard cases (Lefèvre–Muller for exp and ln; Hubrecht, Jeannerod and Zimmermann
for pow; arctan's worst cases), unchanged but for two bodh sections: pow at bodh's call sites (TK92's value and
weighting exponents, Stevens' exponents, the power law of practice, ACT-R's decay, social impact) in place of ushma's
x^2.5, and atan2 at an Affect's (arousal, valence) in place of ushma's bond geometry. expm1, log1p and log2 get
families of bodh's own, over the regions where the implementations change path. For each primitive it generates seeded
arguments (deterministic: random.Random with fixed seeds), builds a probe program that calls the Cyrius function on
every argument, runs it on each target, and compares every result bit for bit with MPFR's correctly rounded value
(scripts/golden/mpfr_ref.py). Each primitive gets:
- about 10^6 arguments: binade-uniform over the domain plus the dense regions where the code changes path or the
  rounding is delicate, every special and exact case, and the known hard-to-round arguments;
- the accurate path forced (ganita's private _gcr_cr_<f>_acc) on 100,000 of them plus the special section;
- the fast path checked against the full result wherever its test passes.
It also recomputes the thresholds the code reads (exp's overflow and underflow ends, expm1's overflow end and its −1
end, tanh's 1 end) by bisection on MPFR and checks them against lib/ganita.cyr's, and compares the special values of
pow, atan2, tanh, expm1, log1p and log2 with glibc's as well as MPFR's (informational).

    python3 -I -B scripts/golden/cr_verify.py                      # every function, ELF, PE (wine), aarch64 (qemu)
    python3 -I -B scripts/golden/cr_verify.py --quick              # a tenth of each family's bulk (routine gates)
    python3 -I -B scripts/golden/cr_verify.py --only tanh,exp      # a subset
    python3 -I -B scripts/golden/cr_verify.py --targets elf        # one target
    python3 -I -B scripts/golden/cr_verify.py --work DIR           # probe sources and binaries in DIR
                                                                   # (default build/cr-verify)
Exit status 1 on any mismatch or cross-target difference, 2 on a build or run failure.
"""
import math
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mpfr_ref  # noqa: E402


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def fb(b):
    return struct.unpack("<d", struct.pack("<Q", b & 0xFFFFFFFFFFFFFFFF))[0]


REF = {
    "exp": lambda x: mpfr_ref.cr("exp", x),
    "expm1": lambda x: mpfr_ref.cr("exp_m1", x),
    "ln": lambda x: mpfr_ref.cr("ln", x),
    "pow": lambda x, y: mpfr_ref.cr2("powf", x, y),
    "atan2": lambda y, x: mpfr_ref.cr2("atan2", y, x),
    "tanh": lambda x: mpfr_ref.cr("tanh", x),
    "log1p": lambda x: mpfr_ref.cr("ln_1p", x),
    "log2": lambda x: mpfr_ref.cr("log2", x),
    "rsqrt": lambda x: mpfr_ref.cr2("powf", x, -0.5),
}
FUNCS = [  # (id, name, full entry, accurate entry); ids as kimiya's and ushma's, expm1, log1p and log2 bodh's
    (0, "exp", "ganita_f64_exp_cr", "_gcr_cr_exp_acc"),
    (44, "expm1", "ganita_f64_expm1_cr", "_gcr_cr_expm1_acc"),   # since 2.1 (ADR 0005)
    (3, "ln", "ganita_f64_ln_cr", "_gcr_cr_ln_acc"),
    (5, "pow", "ganita_f64_pow_cr", "_gcr_cr_pow_acc"),
    (8, "atan2", "ganita_f64_atan2_cr", "_gcr_cr_atan2_acc"),
    (40, "tanh", "ganita_f64_tanh_cr", "_gcr_cr_tanh_acc"),
    (41, "log1p", "ganita_f64_log1p_cr", "_gcr_cr_log1p_acc"),
    (42, "log2", "ganita_f64_log2_cr", "_gcr_cr_log2_acc"),
    (43, "rsqrt", "_bdh_cr_rsqrt", "_bdh_cr_rsqrt_acc"),   # bodh's own (src/mathx.cyr, 2.0.2)
]
ARITY = {5: 2, 8: 2}   # argument words; 1 elsewhere
N_UNIFORM = 700_000
N_ACC = 100_000
INF = float("inf")
NAN = float("nan")


# ── ushma's families (exp, ln, pow, atan2, tanh), as vendored ──

def ulps(x, k):
    """x moved k ulps along the ordered bit line (k may be negative), staying finite."""
    b = bits(x)
    o = b if b < (1 << 63) else -(b & ((1 << 63) - 1))
    o += k
    nb = o if o >= 0 else ((-o) | (1 << 63))
    y = fb(nb)
    return y if math.isfinite(y) else x


def binade_uniform(rng, n, emin, emax, signs=(1, -1)):
    """n doubles with a uniformly random binade 2^e (emin <= e <= emax; the subnormal binades too) and a
    uniformly random significand in it."""
    out = []
    for _ in range(n):
        e = rng.randint(emin, emax)
        if e < -1022:   # a subnormal binade: the leading bit at 2^e
            k = e + 1074
            x = fb((1 << k) | rng.randrange(0, 1 << k))
        else:
            x = fb(((e + 1023) << 52) | rng.randrange(0, 1 << 52))
        out.append(rng.choice(signs) * x)
    return out


def around(x, k, rng=None, n=None):
    """x and k ulps either side (all of them), or n random offsets within +-k."""
    if n is None:
        return [ulps(x, d) for d in range(-k, k + 1)]
    return [ulps(x, rng.randint(-k, k)) for _ in range(n)]


SPECIALS = [0.0, -0.0, INF, -INF, NAN, fb(1), -fb(1), fb(0x0010000000000000), -fb(0x0010000000000000),
            fb(0x7FEFFFFFFFFFFFFF), -fb(0x7FEFFFFFFFFFFFFF), 1.0, -1.0, 2.0, 0.5, 10.0, 0.1, -0.1,
            fb(0x000FFFFFFFFFFFFF), 2.0 ** -54, -2.0 ** -54, 2.0 ** -53, -2.0 ** -53, 2.0 ** -30, -2.0 ** -30,
            2.0 ** -6, -2.0 ** -6, 708.0, -708.0, 307.0, -307.0]


def _b2f(mant, e, neg=False):
    ip, fp = mant.split(".")
    from fractions import Fraction
    v = Fraction(int(ip + fp, 2), 2 ** len(fp)) * Fraction(2) ** e
    x = float(v)
    return -x if neg else x


# Lefèvre–Muller 2003 worst-case database (Tables 4 and 5): exp and ln hardest-to-round arguments.
HARD_EXP = [
    _b2f("1.1110110100110001100011101111101101100010011111101010", -27, True),
    _b2f("1.0100000000000000000000000000000000000000000000110010", -46, True),
    _b2f("1.0000000000000000000000000000000000000000000000000001", -51, True),
    _b2f("1.1111111111111111111111111111111111111111111111111111", -53),
    _b2f("1.1111111111111111111111111111111111111111111110000000", -46),
    _b2f("1.0001111111111111111111111111111111111111111110101111", -45),
    _b2f("110.00001111010100101111001101111010111011001111110100", 0),
]
HARD_LN = [
    _b2f("1.1110101001110001110110000101110011101110000000100000", -509),
    _b2f("1.1001010001110110111000110000010011001101011111000111", -384),
    _b2f("1.0010011011101001110001001101001100100111100101100000", -232),
    _b2f("1.0110000100111001010101011101110010000000001011111000", -35),
    _b2f("1.0110001010101000100001100001001101100010100110110110", 678),
]
LN2 = 0.6931471805599453
LN10 = 2.302585092994046


def args_exp(rng, lim):
    ovf, unf = lim["EXP_OVF"], lim["EXP_UNF"]
    red = []
    for _ in range(30_000):  # reduction boundaries: (K + 1/2)·ln2/512 (K's rounding flips), K·ln2/512 (r ≈ 0)
        k = rng.randint(-550_000, 524_000)
        red.append(ulps((k + 0.5) * LN2 / 512, rng.randint(-3, 3)))
        red.append(ulps(k * LN2 / 512, rng.randint(-3, 3)))
    return [
        ("special+hard", list(SPECIALS) + HARD_EXP + [-h for h in HARD_EXP]),
        ("binade-uniform", binade_uniform(rng, N_UNIFORM, -1074, 9)),
        ("typical [-700,700]", [rng.uniform(-700.0, 700.0) for _ in range(50_000)]),
        ("[-1,1]", [rng.uniform(-1.0, 1.0) for _ in range(50_000)]),
        ("subnormal results", [rng.uniform(unf - 0.01, -708.0) for _ in range(120_000)]),
        ("overflow end", [rng.uniform(700.0, ovf + 0.01) for _ in range(40_000)]),
        ("thresholds+-ulps", around(ovf, 2000) + around(unf, 2000) + around(708.0, 500) + around(-708.0, 500)
         + around(-708.3964185322641, 2000)),                               # the last: results near DBL_MIN
        ("tiny |x|", [math.copysign(2.0 ** rng.uniform(-60, -25), rng.random() - 0.5) for _ in range(60_000)]
         + around(2.0 ** -54, 300) + around(-2.0 ** -54, 300) + around(2.0 ** -30, 300) + around(-2.0 ** -30, 300)),
        ("reduction edges", red),
    ]


def args_log(rng, lim, log10=False):
    edges = []
    for _ in range(40_000):     # interval edges of the 512-entry table, in random binades
        j = rng.randrange(0, 512)
        e = rng.randint(-1021, 1022)
        b = 0x3FE7FC0000000000 + j * (1 << 43) + rng.randint(-4, 4)
        b = (b & 0x000FFFFFFFFFFFFF) | (((b >> 52) + e) << 52)
        if 0 < b < 0x7FF0000000000000:
            edges.append(fb(b))
    return [
        ("special+hard", list(SPECIALS) + HARD_LN + [-1.0, -INF, -2.5]),
        ("powers of 10", [10.0 ** k for k in range(-30, 31)]
         + [ulps(10.0 ** k, d) for k in range(-25, 26) for d in range(-50, 51) if d]),
        ("binade-uniform", binade_uniform(rng, N_UNIFORM, -1074, 1023, signs=(1,))),
        ("negative", binade_uniform(rng, 20_000, -1074, 1023, signs=(-1,))),
        ("near 1", [rng.uniform(1 - 2.0 ** -6, 1 + 2.0 ** -6) for _ in range(150_000)] + around(1.0, 3000)),
        ("[0.5,2]", [rng.uniform(0.5, 2.0) for _ in range(50_000)]),
        ("subnormal x", [fb(rng.randrange(1, 1 << 52)) for _ in range(30_000)]),
        ("table edges", edges),
    ]


# Published hard pow cases (Hubrecht, Jeannerod and Zimmermann, "Towards a correctly-rounded and fast power
# function in binary64 arithmetic", ARITH 2023, slides 2, 5 and 6): libraries that misrounded them.
HARD_POW = [
    (float.fromhex("0x1.0fbcd29b56829p-1"), float.fromhex("0x1.57347b643eac2p-1")),
    (float.fromhex("0x1.30b3e414e3d3bp-1"), float.fromhex("0x1.a6c0a38da8066p-1")),
    (float.fromhex("0x1.470574d68e0afp+1"), float.fromhex("0x1.02e0706205c0ep+1")),
    (float.fromhex("0x1.f80b060553772p-1"), float.fromhex("0x1.99cp+13")),      # 49 identical bits
    (float.fromhex("0x1.524ebae943097p+1"), float.fromhex("0x1.ep-2")),         # 64 identical bits
]


def pow_specials():
    """Every C99 Annex F special pair, over the special values of x and y."""
    xs = [0.0, -0.0, 1.0, -1.0, INF, -INF, NAN, 0.5, -0.5, 2.0, -2.0, fb(1), -fb(1), 1.5, -1.5,
          fb(0x7FEFFFFFFFFFFFFF), -fb(0x7FEFFFFFFFFFFFFF), 10.0, -10.0]
    ys = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.5, -0.5, 2.5, -2.5, INF, -INF, NAN,
          fb(0x7FEFFFFFFFFFFFFF), -fb(0x7FEFFFFFFFFFFFFF), 2.0 ** 53, 2.0 ** 53 + 2, 2.0 ** 53 - 1,
          -(2.0 ** 53 - 1), 2.0 ** 64, 2.0 ** 63 + 2 ** 11, fb(1), -fb(1), 1e-300, 1075.0, -1075.0]
    return [(x, y) for x in xs for y in ys]


def args_pow(rng, lim):
    """(x, y) pairs over the regions that matter, by section."""
    def t_over(lo, hi, n, xgen):
        out = []
        for _ in range(n):
            x = xgen()
            l = math.log(x)
            if l == 0.0:
                continue
            out.append((x, rng.uniform(lo, hi) / l))
        return out
    pos = lambda: binade_uniform(rng, 1, -1074, 1023, signs=(1,))[0]
    near1 = lambda: 1.0 + math.copysign(2.0 ** rng.uniform(-52, -1), rng.random() - 0.5)
    exact = []
    for m in (1, 3, 5, 7, 9, 11, 13, 15, 17, 21, 25, 27, 49, 81, 125, 243, 625, 2187, 3**10, 3**20, 3**33, 5**22, 7**18):
        for e in range(-1100, 1050, 37):
            x = math.ldexp(float(m), e) if -1200 < e + m.bit_length() < 1024 else 0.0
            if not (0 < x < INF) or x != x:
                continue
            for n in range(1, 41):
                exact.append((x, float(n)))
                exact.append((x, -float(n)))
    for a in (1, 3, 5, 7, 9, 11, 13, 15, 27, 31, 101, 1001, 3**6, 65535, 2**26 - 1):
        for e in range(-540, 520, 23):
            for k, root in ((1, 2), (2, 4), (3, 8), (1, 2)):
                if a ** root >= 2 ** 53 or not (-1074 < root * e + (a ** root).bit_length() < 1024):
                    continue
                x = math.ldexp(float(a ** root), root * e)
                if not (0 < x < INF):
                    continue
                for n in range(1, 36, 2):
                    exact.append((x, n / 2 ** k))
                    exact.append((x, -n / 2 ** k))
    for e in range(-1080, 1024):                       # powers of two: exact, the tie 2^-1075, out of range
        for y in (0.5, 1.5, 2.0, 3.0, -0.5, -1.0, 0.25, 1.25):
            exact.append((math.ldexp(1.0, max(e, -1074)), y))
    exact += [(3 * 2.0 ** -215, 5.0), (9 * 2.0 ** -430, 2.5), (0.5, 1075.0), (0.5, 1074.0), (2.0, -1075.0),
              (4.0, -537.5), (0.25, 537.5), (10.0, 23.0), (10.0, 22.0), (27.0, float.fromhex("0x1.5555555555555p-2"))]
    sq = []                                            # perfect squares and cubes with y = 0.5, 1.5, 2.5, 1/3
    for _ in range(20_000):
        a = rng.randrange(1, 1 << 26)
        e = rng.randint(-330, 330)
        xs = math.ldexp(float(a * a), 2 * e)
        xc = math.ldexp(float(a ** 3), 3 * e) if a < (1 << 17) else xs
        for y in (0.5, 1.5, 2.5, -0.5, float.fromhex("0x1.5555555555555p-2")):
            sq.append((xs, y))
            sq.append((xc, y))
    negint = []
    for _ in range(60_000):
        x = -binade_uniform(rng, 1, -60, 60, signs=(1,))[0]
        n = rng.choice([rng.randint(-300, 300), rng.randint(-40, 40), 2 ** 53 + 2 * rng.randint(0, 99),
                        2 ** 53 - 1 - 2 * rng.randint(0, 99), rng.randint(-2000, 2000)])
        negint.append((x, float(n)))
    return [
        ("special", pow_specials() + HARD_POW),
        ("x binade-uniform, y in [-1100,1100]", [(pos(), rng.uniform(-1100.0, 1100.0)) for _ in range(250_000)]),
        ("x binade-uniform, |y ln x| <= 745", t_over(-745.0, 709.0, 200_000, pos)),
        ("typical x in (0,100], y in [-10,10]", [(rng.uniform(1e-3, 100.0), rng.uniform(-10.0, 10.0)) for _ in range(50_000)]),
        ("subnormal results", t_over(-745.2, -708.3, 80_000, pos)),
        ("overflow end", t_over(700.0, 709.8, 60_000, pos)),
        ("x near 1, huge y", t_over(-745.0, 709.0, 120_000, near1)),
        ("x subnormal", [(fb(rng.randrange(1, 1 << 52)), rng.uniform(-1.5, 1.5)) for _ in range(30_000)]),
        ("negative x, integer y", negint),
        ("exact and midpoint families", exact),
        ("squares/cubes, y = 1/2, 3/2, 5/2, 1/3", sq),
        ("tiny |y|", [(pos(), math.copysign(2.0 ** rng.uniform(-80, -20), rng.random() - 0.5)) for _ in range(30_000)]),
        ("bodh: TK92, Stevens, power law, ACT-R, social impact exponents", bodh_pow(rng)),
    ]


HARD_ATAN = [float.fromhex(h) for h in (
    "0x1.e000000000546p-21", "0x1.22e8d75e2bc7fp-11", "0x1.a933fe176b375p-3", "0x1.7ba49f739829fp-1",
    "0x1.06b8e2c3cc000p+52")]  # the last: 4621447055448553/2^11, arctan's worst case above 2.25e12 (1 0^45)


def atan2_specials():
    vals = [0.0, -0.0, fb(1), -fb(1), 1.0, -1.0, 2.0, -0.5, fb(0x7FEFFFFFFFFFFFFF), -fb(0x7FEFFFFFFFFFFFFF),
            INF, -INF, NAN, 3.0, -3.0, 2.0 ** -1022, -(2.0 ** -1022), 1e300, -1e-300]
    return [(y, x) for y in vals for x in vals]


def args_atan2(rng, lim):
    sgn = lambda: rng.choice((1.0, -1.0))
    quad = [(sgn() * binade_uniform(rng, 1, -1074, 1023, signs=(1,))[0],
             sgn() * binade_uniform(rng, 1, -1074, 1023, signs=(1,))[0]) for _ in range(300_000)]
    diffs = []
    for _ in range(200_000):                     # every exponent difference, -2097 ... 2097
        d = rng.randint(-2097, 2097)
        lo, hi = max(-1074, -1074 - d), min(1023, 1023 - d)
        e = rng.randint(lo, hi)
        y = binade_uniform(rng, 1, e + d, e + d, signs=(1,))[0]
        x = binade_uniform(rng, 1, e, e, signs=(1,))[0]
        diffs.append((sgn() * y, sgn() * x))
    near_pi = [(sgn() * x * 2.0 ** -rng.uniform(0, 80), -x) for x in
               (binade_uniform(rng, 1, -900, 900, signs=(1,))[0] for _ in range(60_000))]
    near_pio2 = [(sgn() * y, sgn() * y * 2.0 ** -rng.uniform(0, 80)) for y in
                 (binade_uniform(rng, 1, -900, 900, signs=(1,))[0] for _ in range(60_000))]
    sub = []
    for _ in range(60_000):                      # quotients from 2^-1100 to 2^-1015 (x > 0): subnormal, and below
        eq = rng.randint(-1100, -1015)
        ex = rng.randint(-1074 - eq, 1023)
        x = binade_uniform(rng, 1, ex, ex, signs=(1,))[0]
        y = binade_uniform(rng, 1, eq + ex, eq + ex, signs=(1,))[0]
        sub.append((sgn() * y, x))
    for _ in range(20_000):                      # exact quotients, midpoints (2K+1)*2^-1075 among them
        k = rng.randint(1, 1 << rng.randint(1, 52)) | 1
        b = rng.randint(1, 1021)
        a = rng.choice([-1075, -1075, -1076, -1074, -1060, rng.randint(-1100, -1000)])
        y = math.ldexp(float(k), a + b)
        if y != 0.0 and math.isfinite(y):
            sub.append((sgn() * y, math.ldexp(1.0, b)))
            sub.append((sgn() * y * 3.0, math.ldexp(3.0, b)))
    sub += [(3 * 2.0 ** -60, 2.0 ** 1015), (-3 * 2.0 ** -60, 2.0 ** 1015), (5 * 2.0 ** -61, 2.0 ** 1015),
            (2.0 ** -1074, 1.5), (2.0 ** -1074, 2.0 ** 1023), (fb(3), 2.0)]
    jpts = []
    for _ in range(30_000):                      # |y/x| near (j + 1/2)/256, near j/256, near 1
        j = rng.randint(0, 255)
        x = sgn() * binade_uniform(rng, 1, -500, 500, signs=(1,))[0]
        for z in ((j + 0.5) / 256, j / 256 + 2.0 ** -rng.uniform(20, 52), 1.0 - 2.0 ** -rng.uniform(1, 53)):
            jpts.append((sgn() * abs(x) * z, x))
    jpts += [(v, v) for v in binade_uniform(rng, 2000, -1074, 1023)] + \
        [(v, -v) for v in binade_uniform(rng, 2000, -1074, 1023)]
    affect = [(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)) for _ in range(100_000)]   # bodh: Affect::angle
    affect += [(sgn() * 2.0 ** -rng.uniform(1, 60), sgn() * rng.uniform(0.0, 1.0)) for _ in range(20_000)]
    affect += [(sgn() * rng.uniform(0.0, 1.0), sgn() * 2.0 ** -rng.uniform(1, 60)) for _ in range(20_000)]
    hard = [(h, 1.0) for h in HARD_ATAN] + [(-h, 1.0) for h in HARD_ATAN] + \
        [(h * 2.0 ** k, 2.0 ** k) for h in HARD_ATAN for k in (-1000, -60, -1, 1, 60, 900)] + \
        [(1.0, h) for h in HARD_ATAN] + [(-1.0, -h) for h in HARD_ATAN]
    return [
        ("special", atan2_specials() + hard),
        ("quadrants, binade-uniform", quad),
        ("every exponent difference", diffs),
        ("near +-pi (|y| << |x|, x < 0)", near_pi),
        ("near +-pi/2 (|x| << |y|)", near_pio2),
        ("subnormal and exact quotients", sub),
        ("|y/x| near j/256 and 1, |y| = |x|", jpts),
        ("bodh: (arousal, valence) in [-1,1]^2, near the axes", affect),
    ]


def args_tanh(rng, lim):
    """ushma's own (its M0 part 2c-3): the regions where the tanh changes path or the rounding is delicate."""
    one = lim["TANH_ONE"]
    tiny = 2.0 ** -27
    red = []
    for _ in range(30_000):     # 2a at the exp core's reduction points: K·ln2/512 and (K + 1/2)·ln2/512, 2a ≤ 38.2
        kk = rng.randint(1, 28_200)
        red.append(ulps((kk + 0.5) * LN2 / 1024, rng.randint(-3, 3)))
        red.append(ulps(kk * LN2 / 1024, rng.randint(-3, 3)))
    sgn = lambda: rng.choice((1.0, -1.0))
    return [
        ("special", list(SPECIALS) + [one, -one, ulps(one, 1), -ulps(one, 1), tiny, -tiny, ulps(tiny, -1),
                                      -ulps(tiny, -1), 2.0 ** -7, -2.0 ** -7, 19.0, 20.0, 50.0, 709.0]),
        ("binade-uniform |x| < 64", binade_uniform(rng, N_UNIFORM, -1074, 5)),
        ("typical [-20,20]", [rng.uniform(-20.0, 20.0) for _ in range(100_000)]),
        ("fins: mL in [0,50]", [rng.uniform(0.0, 50.0) for _ in range(50_000)]),
        ("[-1,1]", [rng.uniform(-1.0, 1.0) for _ in range(50_000)]),
        ("tiny end 2^-27", around(tiny, 3000) + around(-tiny, 3000)
         + [sgn() * 2.0 ** rng.uniform(-40, -20) for _ in range(60_000)]),
        ("expm1 branch 2a = 2^-6", around(2.0 ** -7, 2000) + around(-2.0 ** -7, 2000)),
        ("the 1 end", around(one, 3000) + around(-one, 3000) + [sgn() * rng.uniform(15.0, 19.1) for _ in range(30_000)]),
        ("2a at K·ln2/512", red),
    ]

# ── bodh's own families ──


def bodh_pow(rng):
    """pow at bodh 1.1.0's call sites: v(x) = x^α and (−x)^β with TK92's 0.88 over outcome magnitudes; the weighting
    p^γ, (1 − p)^γ and (p^γ + (1 − p)^γ)^(1/γ) for γ in [0.28, 1]; Stevens' S = k·I^a over his exponent table; the power
    law T·N^(−α); ACT-R's t^(−d); social impact's N^t, t in (0, 1]."""
    out = []
    for _ in range(40_000):
        out.append((binade_uniform(rng, 1, -30, 60, signs=(1,))[0], 0.88))
    for _ in range(60_000):
        g = rng.uniform(0.28, 1.0)
        p = rng.random()
        out += [(p, g), (1.0 - p, g), (rng.uniform(0.0, 2.0), 1.0 / g)]
    stevens = (0.33, 0.5, 0.55, 0.6, 0.67, 0.7, 0.8, 1.0, 1.1, 1.2, 1.33, 1.45, 1.67, 3.5)
    for _ in range(40_000):
        out.append((binade_uniform(rng, 1, -30, 60, signs=(1,))[0], rng.choice(stevens)))
    for _ in range(40_000):
        out.append((float(rng.randint(1, 1 << 20)), -rng.uniform(0.0, 2.0)))
    for _ in range(40_000):
        out.append((binade_uniform(rng, 1, -20, 40, signs=(1,))[0], -rng.uniform(0.0, 2.0)))
    for _ in range(20_000):
        out.append((float(rng.randint(0, 1 << 16)), rng.uniform(0.0, 1.0)))
    return out


def args_expm1(rng, lim):
    """expm1, where it changes path: |x| < 2^-53 returns x, |x| < 2^-6 is a polynomial on x, otherwise exp's core less
    1, up to the −1 end (37.43 below zero) and the overflow end; exp's reduction boundaries, its hard cases, and
    bodh's arguments, −x for burnout_risk's exposure and asch_conformity's k · n."""
    ovf, m1 = lim["EXPM1_OVF"], lim["EXPM1_M1"]
    sgn = lambda: rng.choice((1.0, -1.0))
    red = []
    for _ in range(30_000):
        k = rng.randint(-27_600, 524_000)
        red.append(ulps((k + 0.5) * LN2 / 512, rng.randint(-3, 3)))
        red.append(ulps(k * LN2 / 512, rng.randint(-3, 3)))
    return [
        ("special+hard", list(SPECIALS) + HARD_EXP + [-h for h in HARD_EXP]),
        ("binade-uniform", binade_uniform(rng, N_UNIFORM, -1074, 9)),
        ("[-40,0]", [rng.uniform(-40.0, 0.0) for _ in range(150_000)]),
        ("[-1,1]", [rng.uniform(-1.0, 1.0) for _ in range(100_000)]),
        ("the 2^-53 and 2^-6 switches", around(2.0 ** -53, 2000) + around(-(2.0 ** -53), 2000)
         + around(2.0 ** -6, 3000) + around(-(2.0 ** -6), 3000)
         + [sgn() * 2.0 ** rng.uniform(-54, -5) for _ in range(150_000)]),
        ("overflow end", [rng.uniform(700.0, ovf + 0.01) for _ in range(20_000)]),
        ("thresholds+-ulps", around(ovf, 2000) + around(m1, 3000) + around(708.0, 500)),
        ("reduction boundaries", red),
        ("bodh: -exposure, -k * n", [-(rng.uniform(0.0, 1.0) * rng.uniform(0.0, 20.0) / rng.uniform(0.1, 5.0))
                                      for _ in range(40_000)]
         + [-rng.uniform(0.1, 2.0) * float(rng.randint(1, 20)) for _ in range(20_000)]),
    ]


def args_log1p(rng, lim):
    """log1p (pramana's): the regions where it changes path. |x| < 2^-60 returns x; |x| < 2^-10 is ln's core on x
    itself; otherwise 1 + x = s + t exactly (TwoSum) and ln s + log1p(t/s). The −1 end, where 1 + x is tiny, and x
    where 1 + x is exact or rounds."""
    sgn = lambda: rng.choice((1.0, -1.0))
    neg = [-x for x in binade_uniform(rng, 200_000, -1074, -1, signs=(1,))] + \
        [ulps(-1.0, k) for k in range(1, 3001)]
    return [
        ("special", list(SPECIALS) + [-1.0, ulps(-1.0, 1), -0.5, -0.9999999999999999, -2.0, 2.0 ** -60,
                                      -(2.0 ** -60), 2.0 ** -10, -(2.0 ** -10)]),
        ("binade-uniform x > 0", binade_uniform(rng, N_UNIFORM // 2, -1074, 1023, signs=(1,))),
        ("x in (-1, 0)", neg),
        ("the 2^-60 switch", around(2.0 ** -60, 3000) + around(-(2.0 ** -60), 3000)),
        ("the 2^-10 switch", around(2.0 ** -10, 3000) + around(-(2.0 ** -10), 3000)
         + [sgn() * 2.0 ** rng.uniform(-60, -10) for _ in range(150_000)]),
        ("1 + x exact or rounding", [math.ldexp(float(rng.randint(1, 1 << 52)), -rng.randint(0, 52))
                                     for _ in range(60_000)] + [rng.uniform(-0.99, 10.0) for _ in range(60_000)]),
        ("bodh: -alpha, alpha in (0, 1)", [-rng.random() for _ in range(40_000)]),
    ]


def args_log2(rng, lim):
    """log2 (pramana's): exact at the powers of 2; near 1, where the result is tiny; the ln table's interval edges;
    subnormal x; bodh's Fitts (2D/W, D/W + 1) and Hick (n, n + 1) arguments."""
    pw = [math.ldexp(1.0, k) for k in range(-1074, 1024)]
    near = [ulps(p, d) for p in (math.ldexp(1.0, k) for k in range(-1020, 1024, 7)) for d in (-3, -2, -1, 1, 2, 3)]
    sections = args_log(rng, lim)
    return [
        ("special", list(SPECIALS) + [-1.0, -INF, -2.5] + HARD_LN),
        ("powers of 2 (exact)", pw),
        ("powers of 2, +-3 ulps", near),
        ("binade-uniform", binade_uniform(rng, N_UNIFORM, -1074, 1023, signs=(1,))),
        ("near 1", [rng.uniform(1 - 2.0 ** -6, 1 + 2.0 ** -6) for _ in range(150_000)] + around(1.0, 3000)),
        ("subnormal x", [fb(rng.randrange(1, 1 << 52)) for _ in range(30_000)]),
        ("table edges (ln's)", dict(sections)["table edges"]),
        ("bodh: integers 1..2^17, Fitts' ratios", [float(n) for n in range(1, 1 << 17)]
         + [rng.uniform(1.0, 1e6) for _ in range(40_000)]),
    ]


def args_rsqrt(rng, lim):
    """t^(-1/2) (bodh's, src/mathx.cyr), for a positive finite t: base_level_activation's terms at decay 0.5. Every
    binade, the subnormals included; the powers of 4 (exact) and of 2; u = t·2^(-2k) at the ends of [1, 4), where
    √u or its reciprocal rounds to a power of 2; the arguments where the first candidate RN(1/RN(√u)) is not the
    correctly rounded value, so the exact test has to step (found here with MPFR); exact squares' reciprocals; ACT-R's
    ages, in seconds. The probe's second result is ganita_f64_pow_cr(t, -0.5), so `fast path: 0 differ` says the two agree
    bit for bit."""
    def scaled(u):
        k = rng.randint(-537, 511)
        x = math.ldexp(u, 2 * k)
        return x if 0.0 < x < INF else u
    pool = [rng.uniform(1.0, 4.0) for _ in range(300_000)]
    stepped = []
    for u in pool:
        y0 = 1.0 / math.sqrt(u)
        if bits(y0) != bits(mpfr_ref.cr2("powf", u, -0.5)):
            stepped.append(u)
    ends = around(1.0, 3000)[3000:] + around(4.0, 3000)[:3000] + around(2.0, 3000)
    squares = [math.ldexp(float(v * v), -52) for v in (rng.randrange(1 << 26, 1 << 27) for _ in range(40_000))]
    return [
        ("special", [1.0, 4.0, 0.25, 2.0, 0.5, fb(1), fb(2), fb(3), fb(0x000FFFFFFFFFFFFF), fb(0x0010000000000000),
                     fb(0x7FEFFFFFFFFFFFFF), fb(0x7FEFFFFFFFFFFFFE), 3.0, 1e300, 1e-300]),
        ("binade-uniform", binade_uniform(rng, N_UNIFORM, -1074, 1023, signs=(1,))),
        ("subnormal t", [fb(rng.randrange(1, 1 << 52)) for _ in range(30_000)]),
        ("powers of 2 (of 4 exact)", [math.ldexp(1.0, k) for k in range(-1074, 1024)]),
        ("u at the ends of [1, 4)", ends + [scaled(u) for u in ends]),
        ("the candidate steps", stepped + [scaled(u) for u in stepped]),
        ("exact squares' reciprocals", squares + [scaled(u) for u in squares]),
        ("bodh: ACT-R ages, seconds", [rng.uniform(0.001, 1e6) for _ in range(40_000)]
         + [float(n) for n in range(1, 20_001)]),
    ]


def gen_args(name, lim, quick):
    seeds = {"exp": 1001, "ln": 1004, "pow": 1006, "atan2": 1009, "tanh": 1040, "log1p": 1041, "log2": 1042,
             "rsqrt": 1043, "expm1": 1044}
    rng = random.Random(seeds[name])
    sections = {"exp": args_exp, "ln": args_log, "pow": args_pow, "atan2": args_atan2, "tanh": args_tanh,
                "log1p": args_log1p, "log2": args_log2, "rsqrt": args_rsqrt, "expm1": args_expm1}[name](rng, lim)
    if quick:   # the special section whole; a seeded tenth of every other
        pick = random.Random(5)
        sections = [sections[0]] + [(tag, pick.sample(sec, max(1, len(sec) // 10))) for tag, sec in sections[1:]]
    xs = [x for _, sec in sections for x in sec]
    spans = []
    i = 0
    for tag, sec in sections:
        spans.append((tag, i, i + len(sec)))
        i += len(sec)
    head = len(sections[0][1])
    n_acc = min(N_ACC // (10 if quick else 1), len(xs))
    acc = xs[:head] + [xs[i] for i in random.Random(77).sample(range(len(xs)), n_acc)]
    return xs, acc, spans


# ── the probe ──

PROBE = r'''# GENERATED by scripts/golden/cr_verify.py. Reads job.bin (u64 words: function id, mode, n, then n arguments,
# two words each for pow and atan2) and writes res.bin. Mode 0: for each argument the function's result, the fast
# path's result and one byte, 1 if the fast path's test passed. Mode 1: the accurate path's result alone.
# The probe's own names carry `crv_`: the stdlib leaves share one namespace with it.
include "src/mathx.cyr"

var WORDS = WMAX;

# The arity of function id fid, in argument words.
#must_use
fn crv_arity(fid): i64 {
    if (fid == 5 || fid == 8) { return 2; }
    return 1;
}

# (full result, fast result, fast flag) in mode 0, (accurate result, accurate result, 0) in mode 1.
#must_use
fn crv_run(fid, mode, x: f64, y: f64): (f64, f64, i64) {
    if (mode == 1) {
        if (fid == 0) { var a: f64 = _gcr_cr_exp_acc(x); return (a, a, 0); }
        if (fid == 3) { var d: f64 = _gcr_cr_ln_acc(x); return (d, d, 0); }
        if (fid == 8) { var ta: f64 = _gcr_cr_atan2_acc(x, y); return (ta, ta, 0); }
        if (fid == 40) { var th: f64 = _gcr_cr_tanh_acc(x); return (th, th, 0); }
        if (fid == 41) { var lp: f64 = _gcr_cr_log1p_acc(x); return (lp, lp, 0); }
        if (fid == 42) { var l2: f64 = _gcr_cr_log2_acc(x); return (l2, l2, 0); }
        if (fid == 43) { var rq: f64 = _bdh_cr_rsqrt_acc(x); return (rq, rq, 0); }
        if (fid == 44) { var em: f64 = _gcr_cr_expm1_acc(x); return (em, em, 0); }
        var f: f64 = _gcr_cr_pow_acc(x, y);
        return (f, f, 0);
    }
    if (fid == 0) { var g: f64 = ganita_f64_exp_cr(x); var gf, go = _gcr_cr_exp_fast(x); return (g, gf, go); }
    if (fid == 3) { var j: f64 = ganita_f64_ln_cr(x); var jf, jo = _gcr_cr_ln_fast(x); return (j, jf, jo); }
    if (fid == 8) { var o: f64 = ganita_f64_atan2_cr(x, y); var of, oo = _gcr_cr_atan2_fast(x, y); return (o, of, oo); }
    if (fid == 40) { var t: f64 = ganita_f64_tanh_cr(x); var tf, to = _gcr_cr_tanh_fast(x); return (t, tf, to); }
    if (fid == 41) { var p: f64 = ganita_f64_log1p_cr(x); var pf, po = _gcr_cr_log1p_fast(x); return (p, pf, po); }
    if (fid == 42) { var q: f64 = ganita_f64_log2_cr(x); var qf, qo = _gcr_cr_log2_fast(x); return (q, qf, qo); }
    if (fid == 44) { var m: f64 = ganita_f64_expm1_cr(x); var mf, mo = _gcr_cr_expm1_fast(x); return (m, mf, mo); }
    if (fid == 43) {                                 # rsqrt beside pow(x, -0.5): the "fast" word is pow's
        var rs: f64 = _bdh_cr_rsqrt(x);
        var mh: f64 = -0.5;
        var rp: f64 = ganita_f64_pow_cr(x, mh);
        return (rs, rp, 1);
    }
    var l: f64 = ganita_f64_pow_cr(x, y);
    var lf, lo = _gcr_cr_pow_fast(x, y);
    return (l, lf, lo);
}

# Reads the job, runs every argument, writes the results.
fn main(): i64 {
    alloc_init();
    var cap = 8 * (3 + WORDS);
    var buf = alloc(cap);
    var got = file_read_all("job.bin", buf, cap);
    if (got < 24) { return 2; }
    var fid = load64(buf);
    var mode = load64(buf + 8);
    var n = load64(buf + 16);
    var ar = crv_arity(fid);
    if (got != 8 * (3 + ar * n)) { return 3; }
    var out = alloc(17 * n + 8);
    var i = 0;
    while (i < n) {
        var at = buf + 24 + 8 * ar * i;
        var x: f64 = load64(at);
        var y: f64 = 0.0;
        if (ar == 2) { y = load64(at + 8); }
        var r, rf, ok = crv_run(fid, mode, x, y);
        store64(out + 8 * i, r);
        store64(out + 8 * n + 8 * i, rf);
        store8(out + 16 * n + i, ok);
        i = i + 1;
    }
    var w = file_write_all("res.bin", out, 17 * n);
    if (w != 17 * n) { return 4; }
    return 0;
}

var r = main();
sys_exit_group(r);
'''

TARGETS = {
    "elf": ([], "probe", []),
    "pe": (["--win"], "probe.exe", ["wine"]),
    "aarch64": (["--aarch64"], "probe-aarch64", ["qemu-aarch64"]),
}
# Diagnostics from vendored lib/; anything else fails the build.
KNOWN = ("large static data", "refusing to overwrite stdlib leaf", "warning:lib/")


def build(root, work, wmax, targets):
    src = work / "probe.cyr"
    src.write_text(PROBE.replace("WMAX", str(wmax)))
    for t in targets:
        flags, out, _ = TARGETS[t]
        r = subprocess.run(["cyrius", "build", *flags, str(src), str(work / out)], cwd=root,
                           capture_output=True, text=True)
        log = r.stdout + r.stderr
        bad = [ln for ln in log.splitlines() if "warning" in ln and not any(k in ln for k in KNOWN)]
        if r.returncode != 0 or bad:
            print(log)
            print(f"cr_verify: probe build failed for {t}")
            sys.exit(2)


def run_probe(work, target, fid, mode, args):
    """(results, fast results, fast flags) for the arguments (floats, or (x, y) pairs for pow and atan2)."""
    _, out, runner = TARGETS[target]
    n = len(args)
    flat = [bits(v) for a in args for v in (a if isinstance(a, tuple) else (a,))]
    (work / "job.bin").write_bytes(struct.pack(f"<3Q{len(flat)}Q", fid, mode, n, *flat))
    res = work / "res.bin"
    for _attempt in range(2):            # wine has been seen to exit 0 without writing the file, once (ushma)
        if res.exists():
            res.unlink()
        r = subprocess.run([*runner, str(work / out)], cwd=work, capture_output=True)
        if r.returncode == 0 and res.exists():
            break
    if r.returncode != 0 or not res.exists():
        print(r.stdout.decode(errors="replace")[-2000:], r.stderr.decode(errors="replace")[-2000:])
        print(f"cr_verify: probe failed on {target} (exit {r.returncode})")
        sys.exit(2)
    data = res.read_bytes()
    words = struct.unpack(f"<{2 * n}Q", data[:16 * n])
    return list(words[:n]), list(words[n:]), data[16 * n:17 * n]


def same(a, b):
    """Bit-identical, or both NaN (the results compared against MPFR, whose NaN has no sign)."""
    if a == b:
        return True
    return math.isnan(fb(a)) and math.isnan(fb(b))


def ref_of(ref, a):
    return ref(*a) if isinstance(a, tuple) else ref(a)


def _libm(name, arity):
    import ctypes
    f = getattr(ctypes.CDLL("libm.so.6"), name)
    f.argtypes = [ctypes.c_double] * arity
    f.restype = ctypes.c_double
    return f


def special_checks(work, targets, plan):
    """The special values of pow, atan2, tanh, expm1, log1p and log2: ours, MPFR and glibc. True if ours differs from MPFR."""
    failed = False
    for name, fid, sp, f, ar in (("pow", 5, pow_specials() + HARD_POW if "pow" in plan else [], "pow", 2),
                                 ("atan2", 8, atan2_specials() if "atan2" in plan else [], "atan2", 2),
                                 ("tanh", 40, SPECIALS if "tanh" in plan else [], "tanh", 1),
                                 ("expm1", 44, SPECIALS if "expm1" in plan else [], "expm1", 1),
                                 ("log1p", 41, SPECIALS + [-1.0, -2.0] if "log1p" in plan else [], "log1p", 1),
                                 ("log2", 42, SPECIALS + [-1.0] if "log2" in plan else [], "log2", 1)):
        if not sp:
            continue
        g = _libm(f, ar)
        got, _, _ = run_probe(work, targets[0], fid, 0, sp)
        n_om = n_og = n_mg = 0
        for i, a in enumerate(sp):
            m = bits(ref_of(REF[name], a))
            gl = bits(g(*a) if isinstance(a, tuple) else g(a))
            if not same(m, gl):
                n_mg += 1
                args = ", ".join(map(repr, a if isinstance(a, tuple) else (a,)))
                print(f"  special: MPFR and glibc differ at {name}({args}): MPFR {m:016x}, glibc {gl:016x}")
            n_om += not same(got[i], m)
            n_og += not same(got[i], gl)
        print(f"{name} special values: {len(sp)}; ours vs MPFR {n_om} differ, ours vs glibc {n_og}, "
              f"MPFR vs glibc {n_mg}")
        failed |= bool(n_om)
    return failed


def _last_true(pred, lo, hi):
    """The last bit pattern b in [lo, hi] (lo's pred true, hi's false; patterns monotone in the property)."""
    assert pred(lo) and not pred(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if pred(mid):
            lo = mid
        else:
            hi = mid
    return lo


def limits(root):
    """exp's overflow and underflow ends, expm1's overflow end and its −1 end, and tanh's 1 end, by bisection on MPFR,
    checked against lib/ganita.cyr's (`cyrius deps` copies it from the pinned toolchain)."""
    got = {
        "EXP_OVF": _last_true(lambda w: REF["exp"](fb(w)) < INF, bits(700.0), bits(720.0)),
        "EXP_UNF": _last_true(lambda w: REF["exp"](fb(w)) > 0.0, bits(-740.0), bits(-750.0)),
        "EXPM1_OVF": _last_true(lambda w: REF["expm1"](fb(w)) < INF, bits(700.0), bits(720.0)),
        "EXPM1_M1": _last_true(lambda w: REF["expm1"](fb(w)) > -1.0, bits(-36.0), bits(-40.0)),
        "TANH_ONE": _last_true(lambda w: REF["tanh"](fb(w)) < 1.0, bits(18.0), bits(20.0)),
    }
    data = (root / "lib" / "ganita.cyr").read_text(encoding="utf-8")
    for name, w in got.items():
        line = next(l for l in data.split("\n") if l.startswith(f"const _GCR_CR_{name} = "))
        theirs = int(line.split("=")[1].split(";")[0].strip(), 16)
        if theirs != w:
            raise SystemExit(f"cr_verify: _GCR_CR_{name} is {theirs:016x} in lib/ganita.cyr, MPFR gives {w:016x}")
    print(f"thresholds: {', '.join(got)} recomputed on MPFR, equal to lib/ganita.cyr's")
    return {k: fb(v) for k, v in got.items()}


def main():
    argv = sys.argv[1:]
    root = HERE.parents[1]
    work = root / "build" / "cr-verify"
    targets = ["elf", "pe", "aarch64"]
    if "--work" in argv:
        work = Path(argv[argv.index("--work") + 1]).resolve()
    if "--targets" in argv:
        targets = argv[argv.index("--targets") + 1].split(",")
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None
    quick = "--quick" in argv
    work.mkdir(parents=True, exist_ok=True)
    lim = limits(root)

    funcs = [f for f in FUNCS if only is None or f[1] in only]
    plan = {}
    wmax = 0
    for fid, name, _, _ in funcs:
        xs, acc, spans = gen_args(name, lim, quick)
        plan[name] = (xs, acc, spans)
        wmax = max(wmax, ARITY.get(fid, 1) * len(xs))
    wmax = max(wmax, 2 * 4_000)
    build(root, work, wmax, targets)
    print(f"cr_verify: MPFR {mpfr_ref.VERSION}; targets {', '.join(targets)}; {'quick' if quick else 'full'}; "
          f"probe in {work}")

    failed = False
    for fid, name, full, accname in funcs:
        ref = REF[name]
        xs, acc, spans = plan[name]
        t0 = time.time()
        want = [bits(ref_of(ref, a)) for a in xs]
        want_acc = [bits(ref_of(ref, a)) for a in acc]
        first = None
        for t in targets:
            got, gotf, flags = run_probe(work, t, fid, 0, xs)
            got_acc, _, _ = run_probe(work, t, fid, 1, acc)
            bad = [i for i in range(len(xs)) if not same(got[i], want[i])]
            bad_acc = [i for i in range(len(acc)) if not same(got_acc[i], want_acc[i])]
            bad_fast = [i for i in range(len(xs)) if flags[i] == 1 and gotf[i] != got[i]]
            for i in bad[:5]:
                print(f"  MISMATCH {full}{xs[i]!r} on {t}: got {got[i]:016x}, want {want[i]:016x}")
            for i in bad_acc[:5]:
                print(f"  MISMATCH {accname}{acc[i]!r} on {t}: got {got_acc[i]:016x}, want {want_acc[i]:016x}")
            for i in bad_fast[:5]:
                print(f"  FAST/FULL DIFFER {full}_fast{xs[i]!r} on {t}: {gotf[i]:016x} vs {got[i]:016x}")
            slow = len(xs) - sum(flags)
            if first is None:
                first = (got, got_acc, flags)
                xdiff = 0
            else:
                xdiff = sum(1 for a, b in zip(got, first[0]) if a != b) + \
                    sum(1 for a, b in zip(got_acc, first[1]) if a != b) + \
                    sum(1 for a, b in zip(flags, first[2]) if a != b)
            print(f"{name:6} {t:8} {len(xs):9,} args: {len(bad)} mismatches; accurate path forced on "
                  f"{len(acc):,}: {len(bad_acc)} mismatches; fast path: {len(bad_fast)} differ, fell back "
                  f"{slow:,} ({slow / len(xs):.2e}); bits or flags differing from {targets[0]}: {xdiff}")
            failed |= bool(bad or bad_acc or bad_fast or xdiff)
            if t == targets[0]:
                rates = [f"{tag} {(b - a) - sum(flags[a:b])}/{b - a}" for tag, a, b in spans]
                print("         fallbacks by region: " + "; ".join(rates))
        print(f"       [{time.time() - t0:.0f} s]")
    failed |= special_checks(work, targets, plan)
    print("cr_verify: " + ("FAILED" if failed else "all results correctly rounded, identical on every target"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
