"""Probe P7 for M2's closed forms (port plan D4, ADR 0003 item 5): how accurate each composite function is.

Class C holds the port to its operation order (1.1.0's, but for what ADR 0005 changes from 2.1) on correctly rounded
primitives, at 0 ulp. This probe asks how far that value is from the true value of the formula the function names,
evaluated at 256 bits from the same binary64 inputs: `k · ln(S / S0)`, not ln of the rounded quotient. The port's
values are the golden rows' (tests/golden/<module>.tsv: the parity harness holds the port to them bit for bit, over the
full binary64 range), the model's values over a study's range of inputs, and dedicated sweeps where a result nears 0
and a rounding before the last primitive dominates. Bounds are measured, not gated (D4): a function worse than a few
ulp is a 2.1 candidate.

    python3 -I -B scripts/probes/p7_closed_forms.py [module ...]     # default: every module listed below

M2 part 1: psychophysics; part 2: learning; part 3: decision; part 4: irt; part 5: bridge. M3 part 1: cognition;
part 2: memory; part 3: attention. M4 part 1: bayesian; part 2: perception; part 3: psychometrics. M5 part 1: emotion;
part 2: stress; part 3: motivation; part 4: social. Each later part adds its module's truths."""
import ctypes
import math
from fractions import Fraction
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "golden"))
import mpfr_ref  # noqa: E402
from emit import m_attention as ATT  # noqa: E402  (the models: 1.1.0's order, MPFR primitives)
from emit import m_bayesian as BAY  # noqa: E402
from emit import m_bridge as BRG  # noqa: E402
from emit import m_cognition as COG  # noqa: E402
from emit import m_emotion as EMO  # noqa: E402
from emit import m_decision as DEC  # noqa: E402
from emit import m_irt as IRT  # noqa: E402
from emit import m_learning as LRN  # noqa: E402
from emit import m_memory as MEM  # noqa: E402
from emit import m_motivation as MOT  # noqa: E402
from emit import m_perception as PER  # noqa: E402
from emit import m_psychophysics as PSY  # noqa: E402
from emit import m_social as SOC  # noqa: E402
from emit import m_psychometrics as PSM  # noqa: E402
from emit import m_stress as STR  # noqa: E402
from emit.model import Refusal  # noqa: E402

# ── MPFR at 256 bits ──

_m = mpfr_ref._m
_T = ctypes.c_byte * 32
_P = ctypes.c_void_p
B = ctypes.byref
R = 0
PREC = 256
for name, args in (("log", [_P, _P, ctypes.c_int]), ("exp", [_P, _P, ctypes.c_int]), ("neg", [_P, _P, ctypes.c_int]), ("log2", [_P, _P, ctypes.c_int]),
                   ("pow", [_P, _P, _P, ctypes.c_int]), ("mul", [_P, _P, _P, ctypes.c_int]),
                   ("div", [_P, _P, _P, ctypes.c_int]), ("add", [_P, _P, _P, ctypes.c_int]),
                   ("sub", [_P, _P, _P, ctypes.c_int]), ("mul_2si", [_P, _P, ctypes.c_long, ctypes.c_int]),
                   ("set_ui", [_P, ctypes.c_ulong, ctypes.c_int]), ("set_str", [_P, ctypes.c_char_p, ctypes.c_int,
                                                                               ctypes.c_int])):
    getattr(_m, "mpfr_" + name).argtypes = args
_m.mpfr_sgn.argtypes = [_P]
_m.mpfr_cmp.argtypes = [_P, _P]
_m.mpfr_set_si.argtypes = [_P, ctypes.c_long, ctypes.c_int]
_m.mpfr_log1p.argtypes = [_P, _P, ctypes.c_int]
_m.mpfr_expm1.argtypes = [_P, _P, ctypes.c_int]
_m.mpfr_set.argtypes = [_P, _P, ctypes.c_int]
_m.mpfr_sqrt.argtypes = [_P, _P, ctypes.c_int]
_m.mpfr_erfc.argtypes = [_P, _P, ctypes.c_int]
_m.mpfr_const_pi.argtypes = [_P, ctypes.c_int]
_m.mpfr_clear.argtypes = [_P]
_m.mpfr_get_emin_min.restype = ctypes.c_long
_m.mpfr_get_emax_max.restype = ctypes.c_long
_REGS = [_T() for _ in range(8)]
for _v in _REGS:
    _m.mpfr_init2(B(_v), PREC)


class Wide:
    """A register file of 256-bit MPFR numbers with the exponent range opened up, for the truths."""

    def __enter__(self):
        _m.mpfr_set_emin(_m.mpfr_get_emin_min())
        _m.mpfr_set_emax(_m.mpfr_get_emax_max())
        return self

    def __exit__(self, *exc):
        _m.mpfr_set_emin(-1073)
        _m.mpfr_set_emax(1024)

    @staticmethod
    def d(k, x):
        _m.mpfr_set_d(B(_REGS[k]), x, R)

    @staticmethod
    def u(k, n):
        _m.mpfr_set_str(B(_REGS[k]), str(n).encode(), 10, R)

    @staticmethod
    def op(name, dst, a, b=None):
        if b is None:
            getattr(_m, "mpfr_" + name)(B(_REGS[dst]), B(_REGS[a]), R)
        else:
            getattr(_m, "mpfr_" + name)(B(_REGS[dst]), B(_REGS[a]), B(_REGS[b]), R)

    @staticmethod
    def ulps(k, got):
        """(got − register k) in ulps of the register's value rounded to binary64; None when that is 0 or ±∞."""
        truth = _m.mpfr_get_d(B(_REGS[k]), R)
        if truth == 0.0 or math.isinf(truth):
            return None, truth
        e = max(math.frexp(abs(truth))[1] - 53, -1074)
        _m.mpfr_set_d(B(_REGS[7]), got, R)
        _m.mpfr_sub(B(_REGS[7]), B(_REGS[7]), B(_REGS[k]), R)
        _m.mpfr_mul_2si(B(_REGS[7]), B(_REGS[7]), -e, R)
        return _m.mpfr_get_d(B(_REGS[7]), R), truth


# ── the truths: register 0 gets the formula's exact value ──

def t_weber_fechner(s, r, k):                    # k · ln(S / S0) = k · (ln S − ln S0)
    W.d(1, s); W.d(2, r); W.d(3, k)
    W.op("log", 1, 1); W.op("log", 2, 2); W.op("sub", 0, 1, 2); W.op("mul", 0, 0, 3)


def t_stevens(s, k, n):                          # k · S^n
    W.d(1, s); W.d(2, k); W.d(3, n)
    W.op("pow", 0, 1, 3); W.op("mul", 0, 0, 2)


def _id(d, w, shannon):                          # register 4: log2(2D / W) or log2(D / W + 1)
    W.d(1, d); W.d(2, w)
    W.op("div", 4, 1, 2)
    if shannon:
        _m.mpfr_set_ui(B(_REGS[5]), 1, R)
        W.op("add", 4, 4, 5)
    else:
        _m.mpfr_mul_2si(B(_REGS[4]), B(_REGS[4]), 1, R)
    W.op("log2", 4, 4)


def t_fitts(d, w, shannon=False):
    _id(d, w, shannon)
    _m.mpfr_set_ui(B(_REGS[5]), 0, R)
    W.op("add", 0, 4, 5)


def t_fitts_full(d, w, a, b, shannon=False):     # a + b · ID
    _id(d, w, shannon)
    W.d(5, a); W.d(6, b)
    W.op("mul", 0, 4, 6); W.op("add", 0, 0, 5)


def t_hicks(n, b, a=None):                       # b · log2(n), plus a
    W.u(1, n); W.d(2, b)
    W.op("log2", 1, 1); W.op("mul", 0, 1, 2)
    if a is not None:
        W.d(3, a)
        W.op("add", 0, 0, 3)


def t_ebbinghaus(t, s, strength=None):          # e^(−t / S), times strength
    W.d(1, t); W.d(2, s)
    W.op("div", 0, 1, 2); W.op("neg", 0, 0); W.op("exp", 0, 0)
    if strength is not None:
        W.d(3, strength)
        W.op("mul", 0, 0, 3)


def t_spaced(n, ease):                           # ease^(n − 1), the exponent capped at i32::MAX as 1.1.0 caps it
    W.d(1, ease); W.u(2, min(n - 1, (1 << 31) - 1))
    W.op("pow", 0, 1, 2)


def t_power_law(n, a, b):                        # a · N^(−b)
    W.u(1, n); W.d(2, a); W.d(3, b)
    W.op("neg", 3, 3); W.op("pow", 0, 1, 3); W.op("mul", 0, 0, 2)


def t_rescorla(a, b, lam, v):                    # α · β · (λ − ΣV)
    W.d(1, a); W.d(2, b); W.d(3, lam); W.d(4, v)
    W.op("sub", 3, 3, 4); W.op("mul", 0, 1, 2); W.op("mul", 0, 0, 3)


def t_prospect(o, r, a, b, lam):                 # x^α for x = o − r ≥ 0, else −λ · (−x)^β, x exact
    W.d(1, o); W.d(2, r); W.op("sub", 1, 1, 2)
    if o - r >= 0.0:                             # the branch the port takes (x's sign survives rounding)
        W.d(3, a); W.op("pow", 0, 1, 3)
    else:
        W.op("neg", 1, 1); W.d(3, b); W.d(4, lam)
        W.op("pow", 0, 1, 3); W.op("mul", 0, 0, 4); W.op("neg", 0, 0)


def t_expected_utility(*pairs):                  # Σ p · u, exact
    _m.mpfr_set_ui(B(_REGS[0]), 0, R)
    for pr, u in pairs:
        W.d(1, pr); W.d(2, u); W.op("mul", 1, 1, 2); W.op("add", 0, 0, 1)


def t_anchoring(a, tv, k):                       # a + k · (t − a), exact
    W.d(1, a); W.d(2, tv); W.d(3, k)
    W.op("sub", 2, 2, 1); W.op("mul", 2, 2, 3); W.op("add", 0, 1, 2)


def t_regret(c, b):                              # max(b − c, 0), exact
    W.d(1, c); W.d(2, b); W.op("sub", 0, 2, 1)
    if _m.mpfr_sgn(B(_REGS[0])) < 0:
        _m.mpfr_set_ui(B(_REGS[0]), 0, R)


def t_weighting(p, g):                           # p^γ / (p^γ + (1 − p)^γ)^(1/γ), exact
    W.d(1, p); W.d(2, g)
    _m.mpfr_set_ui(B(_REGS[3]), 1, R)
    W.op("sub", 3, 3, 1)                         # 1 − p
    W.op("pow", 4, 1, 2); W.op("pow", 3, 3, 2)   # p^γ, (1 − p)^γ
    W.op("add", 3, 3, 4)
    _m.mpfr_set_ui(B(_REGS[5]), 1, R)
    W.op("div", 5, 5, 2)                         # 1 / γ
    W.op("pow", 3, 3, 5); W.op("div", 0, 4, 3)


def _p3(theta, b, a, c, k):                      # register k: c + (1 − c) / (1 + e^−a(θ − b)), exact
    W.d(1, theta); W.d(2, b); W.d(3, a)
    W.op("sub", 1, 1, 2); W.op("mul", 1, 1, 3); W.op("neg", 1, 1); W.op("exp", 1, 1)
    _m.mpfr_set_ui(B(_REGS[2]), 1, R)
    W.op("add", 1, 1, 2); W.op("div", 1, 2, 1)   # the logistic
    W.d(3, c)
    W.op("sub", 2, 2, 3); W.op("mul", 1, 1, 2); W.op("add", k, 1, 3)


def t_rasch(theta, b):
    _p3(theta, b, 1.0, 0.0, 0)


def t_2pl(theta, b, a):
    _p3(theta, b, a, 0.0, 0)


def t_3pl(theta, b, a, c):
    _p3(theta, b, a, c, 0)


def t_info3(theta, b, a, c):                     # a² · ((P − c) / ((1 − c)·P))² · P · (1 − P), P exact
    _p3(theta, b, a, c, 4)                       # P in register 4
    W.d(3, c)
    W.op("sub", 5, 4, 3)                         # P − c
    _m.mpfr_set_ui(B(_REGS[6]), 1, R)
    W.op("sub", 6, 6, 3); W.op("mul", 6, 6, 4)   # (1 − c)·P
    W.op("div", 5, 5, 6); W.op("mul", 5, 5, 5)   # ratio²
    W.d(3, a); W.op("mul", 3, 3, 3)              # a²
    W.op("mul", 0, 3, 5); W.op("mul", 0, 0, 4)
    _m.mpfr_set_ui(B(_REGS[6]), 1, R)
    W.op("sub", 6, 6, 4); W.op("mul", 0, 0, 6)


def t_info2(theta, b, a):                        # a² · P · (1 − P), P exact
    _p3(theta, b, a, 0.0, 4)
    W.d(3, a); W.op("mul", 3, 3, 3)
    W.op("mul", 0, 3, 4)
    _m.mpfr_set_ui(B(_REGS[6]), 1, R)
    W.op("sub", 6, 6, 4); W.op("mul", 0, 0, 6)


def _sum_terms(theta, items):
    total = _T()
    _m.mpfr_init2(B(total), PREC)
    _m.mpfr_set_ui(B(total), 0, R)
    for b, a in items:
        t_info2(theta, b, a)
        _m.mpfr_add(B(total), B(total), B(_REGS[0]), R)
    _m.mpfr_set(B(_REGS[0]), B(total), R)
    _m.mpfr_clear(B(total))


def t_se(x):                                     # 1 / √x
    W.d(1, x)
    _m.mpfr_sqrt(B(_REGS[1]), B(_REGS[1]), R)
    _m.mpfr_set_ui(B(_REGS[0]), 1, R)
    W.op("div", 0, 0, 1)


SKIP = object()          # a truth function returns it for an input 1.1.0 guards with a fixed value (no formula to measure)


def t_d_prime(t, n):                             # t / √n
    if n == 0:
        return SKIP
    W.d(1, t); W.u(2, n); _m.mpfr_sqrt(B(_REGS[2]), B(_REGS[2]), R); W.op("div", 0, 1, 2)


def t_cohens_d(t, n1, n2):                       # t · √(1/n1 + 1/n2)
    if n1 == 0 or n2 == 0 or n1 + n2 < 3:
        return SKIP
    _m.mpfr_set_ui(B(_REGS[3]), 1, R)
    W.u(1, n1); W.op("div", 1, 3, 1)
    W.u(2, n2); W.op("div", 2, 3, 2)
    W.op("add", 1, 1, 2); _m.mpfr_sqrt(B(_REGS[1]), B(_REGS[1]), R)
    W.d(2, t); W.op("mul", 0, 1, 2)


def t_smoothing(a):                              # −1 / ln(1 − α), ln(1 − α) as MPFR's log1p(−α)
    if not 0.0 < a < 1.0:
        return SKIP
    W.d(1, a); W.op("neg", 1, 1); _m.mpfr_log1p(B(_REGS[1]), B(_REGS[1]), R)
    _m.mpfr_set_si(B(_REGS[2]), -1, R); W.op("div", 0, 2, 1)


def t_odds(p):                                   # p / (1 − p)
    if not 0.0 < p < 1.0:
        return SKIP
    _m.mpfr_set_ui(B(_REGS[1]), 1, R)
    W.d(2, p); W.op("sub", 1, 1, 2); W.op("div", 0, 2, 1)


def t_eta(fv, dfb, dfw):                         # F·df_b / (F·df_b + df_w)
    if dfb == 0 or dfw == 0 or not 0.0 < fv < math.inf:
        return SKIP
    W.d(1, fv); W.u(2, dfb); W.op("mul", 1, 1, 2)
    W.u(3, dfw); W.op("add", 3, 3, 1); W.op("div", 0, 1, 3)


def t_available(p, v, load):                     # (p + v) · (1 − clamp01(load)), the sum saturating as 1.1.0's
    tot = min(p + v, (1 << 64) - 1)
    lo = 0.0 if load != load else min(max(load, 0.0), 1.0)
    W.u(1, tot); W.d(2, lo)
    _m.mpfr_set_ui(B(_REGS[3]), 1, R)
    W.op("sub", 3, 3, 2); W.op("mul", 0, 1, 3)


def t_speed(s1, s2):                             # s2 / s1
    if s1 == 0.0:
        return SKIP
    W.d(1, s2); W.d(2, s1); W.op("div", 0, 1, 2)


def t_load(*args):                               # Σ (i + e) / capacity, exact
    pairs, cap = args[:-1], args[-1]
    _m.mpfr_set_ui(B(_REGS[0]), 0, R)
    for a, b in pairs:
        W.d(1, a); W.d(2, b); W.op("add", 0, 0, 1); W.op("add", 0, 0, 2)
    W.d(1, cap); W.op("div", 0, 0, 1)


def t_nback(n, cap, decay):                      # min(cap / n, 1) · e^(−decay·(n − 1))
    W.d(1, cap); W.u(2, n); W.op("div", 1, 1, 2)
    _m.mpfr_set_ui(B(_REGS[3]), 1, R)
    if _m.mpfr_cmp(B(_REGS[1]), B(_REGS[3])) > 0:
        _m.mpfr_set_ui(B(_REGS[1]), 1, R)
    W.u(2, n - 1); W.d(3, decay); W.op("mul", 2, 2, 3); W.op("neg", 2, 2); W.op("exp", 2, 2)
    W.op("mul", 0, 1, 2)


def t_span(s, d, e):                             # s · (1 − d) · e, d and e clamped
    d = min(max(d, 0.0), 1.0); e = min(max(e, 0.0), 1.0)
    W.d(1, s); W.d(2, d); W.d(3, e)
    _m.mpfr_set_ui(B(_REGS[4]), 1, R)
    W.op("sub", 4, 4, 2); W.op("mul", 0, 1, 4); W.op("mul", 0, 0, 3)


def t_updating(b, s, n, i, m):                   # b + s·n + i·clamp(m)
    m = min(max(m, 0.0), 1.0)
    W.d(1, s); W.u(2, n); W.op("mul", 1, 1, 2)
    W.d(3, i); W.d(4, m); W.op("mul", 3, 3, 4)
    W.d(0, b); W.op("add", 0, 0, 1); W.op("add", 0, 0, 3)


def t_base_level(*args):                         # ln Σ t^(−d), exact
    ages, d = args[:-1], args[-1]
    total = _T()
    _m.mpfr_init2(B(total), PREC)
    _m.mpfr_set_ui(B(total), 0, R)
    W.d(2, d); W.op("neg", 2, 2)
    for a in ages:
        W.d(1, a); W.op("pow", 1, 1, 2)
        _m.mpfr_add(B(total), B(total), B(_REGS[1]), R)
    _m.mpfr_log(B(_REGS[0]), B(total), R)
    _m.mpfr_clear(B(total))


def t_spreading(base, *pairs):                   # B + Σ w·s, exact
    W.d(0, base)
    for w, s in pairs:
        W.d(1, w); W.d(2, s); W.op("mul", 1, 1, 2); W.op("add", 0, 0, 1)


def t_retrieval_p(a, tau, s):                    # 1 / (1 + e^((τ − A)/s))
    W.d(1, tau); W.d(2, a); W.d(3, s)
    W.op("sub", 1, 1, 2); W.op("div", 1, 1, 3); W.op("exp", 1, 1)
    _m.mpfr_set_ui(B(_REGS[2]), 1, R)
    W.op("add", 1, 1, 2); W.op("div", 0, 2, 1)


def t_latency(a, fa, fe):                        # F · e^(−f·A)
    W.d(1, fe); W.d(2, a); W.op("mul", 1, 1, 2); W.op("neg", 1, 1); W.op("exp", 1, 1)
    W.d(2, fa); W.op("mul", 0, 1, 2)


def t_specificity(b, cm, sp):                    # b · clamp(cm)^sp (the outer clamp left to the value)
    cm = min(max(cm, 0.0), 1.0)
    W.d(1, cm); W.d(2, sp); W.op("pow", 1, 1, 2)
    W.d(2, b); W.op("mul", 0, 1, 2)


def t_posner(b, validity, n, c):                # base_rt − benefit, base_rt, or base_rt + cost
    W.d(0, b)
    if validity == "Valid":
        W.d(1, n); W.op("sub", 0, 0, 1)
    elif validity == "Invalid":
        W.d(1, c); W.op("add", 0, 0, 1)


def t_orienting(n, c):                           # cost + benefit
    W.d(0, c); W.d(1, n); W.op("add", 0, 0, 1)


def t_ior(soa, b, c, k):                         # b · (1 − 2 / (1 + e^(−(soa − c) / k)))
    W.d(1, soa); W.d(2, c); W.op("sub", 1, 1, 2); W.d(2, k); W.op("div", 1, 1, 2); W.op("neg", 1, 1)
    W.op("exp", 1, 1); _m.mpfr_set_ui(B(_REGS[2]), 1, R); W.op("add", 1, 1, 2); W.op("div", 1, 2, 1)
    W.op("add", 3, 1, 1); W.op("sub", 3, 2, 3); W.d(4, b); W.op("mul", 0, 4, 3)


def t_search(kind, n, b, p, present):            # b, or b + slope · n with the slope p or 2p
    W.d(0, b)
    if kind == "Conjunction":
        W.d(1, p)
        if not present:
            W.op("add", 1, 1, 1)
        W.u(2, n); W.op("mul", 1, 1, 2); W.op("add", 0, 0, 1)


def t_slope(r1, n1, r2, n2):                     # (r2 − r1) / (n2 − n1), the sizes' difference exact
    W.d(1, r2); W.d(2, r1); W.op("sub", 1, 1, 2); W.u(2, n2 - n1); W.op("div", 0, 1, 2)


def t_blink(lag, b, d, c, s):                    # b at lag 1, else b − d · e^(−½ ((lag − c) / s)²); the floor at 0
    if lag == 1:
        W.d(0, b)
        return None
    W.u(1, lag); W.d(2, c); W.op("sub", 1, 1, 2); W.d(2, s); W.op("div", 1, 1, 2); W.op("mul", 1, 1, 1)
    _m.mpfr_mul_2si(B(_REGS[1]), B(_REGS[1]), -1, R); W.op("neg", 1, 1); W.op("exp", 1, 1)
    W.d(2, d); W.op("mul", 1, 1, 2); W.d(0, b); W.op("sub", 0, 0, 1)
    if _m.mpfr_sgn(B(_REGS[0])) <= 0:
        return SKIP                              # 1.1.0's floor gives 0: no formula to measure
    return None


def t_throughput(d, c):                          # min(c / d, 1)
    W.d(1, c); W.d(2, d); W.op("div", 0, 1, 2)
    _m.mpfr_set_ui(B(_REGS[1]), 1, R)
    if _m.mpfr_cmp(B(_REGS[0]), B(_REGS[1])) > 0:
        _m.mpfr_set_ui(B(_REGS[0]), 1, R)


def _bayes_into(k, p, lh, lhc):                  # register k: lh·p / (lh·p + lhc·(1 − p)), exact
    W.d(1, lh); W.d(2, p); W.op("mul", 1, 1, 2)
    _m.mpfr_set_ui(B(_REGS[3]), 1, R); W.op("sub", 3, 3, 2); W.d(4, lhc); W.op("mul", 3, 3, 4)
    W.op("add", 3, 1, 3); W.op("div", k, 1, 3)


def t_bayes(p, lh, lhc):
    if lh * p == 0.0 or p == 1.0 or lhc == 0.0:
        return SKIP                              # an exact 0 or 1, or P(E) = 0: no formula to measure
    _bayes_into(0, p, lh, lhc)
    return None


def t_neglect(p, lh, lhc, w):                    # Bayes on w·p + (1 − w)/2, exact
    if lh == 0.0 or lhc == 0.0:
        return SKIP
    W.d(5, w); W.d(6, p); W.op("mul", 6, 5, 6)
    _m.mpfr_set_ui(B(_REGS[4]), 1, R); W.op("sub", 5, 4, 5); _m.mpfr_mul_2si(B(_REGS[5]), B(_REGS[5]), -1, R)
    W.op("add", 6, 6, 5)
    W.d(1, lh); W.op("mul", 1, 1, 6)
    _m.mpfr_set_ui(B(_REGS[3]), 1, R); W.op("sub", 3, 3, 6); W.d(4, lhc); W.op("mul", 3, 3, 4)
    W.op("add", 3, 1, 3); W.op("div", 0, 1, 3)
    return None


def t_o2p(o):                                    # o / (1 + o)
    W.d(1, o); _m.mpfr_set_ui(B(_REGS[2]), 1, R); W.op("add", 2, 2, 1); W.op("div", 0, 1, 2)


def t_p2o(p):                                    # p / (1 − p)
    W.d(1, p); _m.mpfr_set_ui(B(_REGS[2]), 1, R); W.op("sub", 2, 2, 1); W.op("div", 0, 1, 2)


def t_conservative(p, lh, lhc, c):               # 1 / (1 + e^−(ln(p / (1 − p)) + c · ln(lh / lhc)))
    if c == 0.0:
        W.d(0, p)
        return None
    if p in (0.0, 1.0) or lh == 0.0 or lhc == 0.0:
        return SKIP                              # ±∞ log-odds: an exact 0 or 1
    W.d(1, p); _m.mpfr_set_ui(B(_REGS[2]), 1, R); W.op("sub", 2, 2, 1); W.op("div", 1, 1, 2); W.op("log", 1, 1)
    W.d(2, lh); W.d(3, lhc); W.op("div", 2, 2, 3); W.op("log", 2, 2); W.d(3, c); W.op("mul", 2, 2, 3)
    W.op("add", 1, 1, 2); W.op("neg", 1, 1); W.op("exp", 1, 1)
    _m.mpfr_set_ui(B(_REGS[2]), 1, R); W.op("add", 1, 1, 2); W.op("div", 0, 2, 1)
    return None


def t_sequential(p, *flat):                      # O·Π LR / (1 + O·Π LR), O = p / (1 − p), exact
    pairs = list(zip(flat[0::2], flat[1::2]))
    if not pairs:
        W.d(0, p)
        return None
    if p in (0.0, 1.0) or any(a == 0.0 or b == 0.0 for a, b in pairs):
        return SKIP
    W.d(1, p); _m.mpfr_set_ui(B(_REGS[2]), 1, R); W.op("sub", 2, 2, 1); W.op("div", 1, 1, 2)
    for a, b in pairs:
        W.d(2, a); W.d(3, b); W.op("div", 2, 2, 3); W.op("mul", 1, 1, 2)
    _m.mpfr_set_ui(B(_REGS[2]), 1, R); W.op("add", 2, 2, 1); W.op("div", 0, 1, 2)
    return None


def _invnorm(k, p):                              # register k: Φ⁻¹(p) at 256 bits (Newton on erfc from the model)
    W.d(k, PER.probit(p))                        # within 6 ulp: five quadratic steps pass 256 bits
    _m.mpfr_set_ui(B(_REGS[3]), 2, R); W.op("sqrt", 3, 3)                           # √2
    _m.mpfr_const_pi(B(_REGS[6]), R); _m.mpfr_mul_2si(B(_REGS[6]), B(_REGS[6]), 1, R); W.op("sqrt", 6, 6)   # √(2π)
    for _ in range(5):
        W.op("div", 4, k, 3); W.op("neg", 4, 4); W.op("erfc", 4, 4)
        _m.mpfr_mul_2si(B(_REGS[4]), B(_REGS[4]), -1, R)                             # Φ(z) = erfc(−z/√2) / 2
        W.d(5, p); W.op("sub", 4, 4, 5)                                              # Φ(z) − p
        W.op("mul", 5, k, k); _m.mpfr_mul_2si(B(_REGS[5]), B(_REGS[5]), -1, R); W.op("neg", 5, 5); W.op("exp", 5, 5)
        W.op("div", 5, 5, 6)                                                         # φ(z)
        W.op("div", 4, 4, 5); W.op("sub", k, k, 4)


def t_dprime(h, fa):                             # Φ⁻¹(h) − Φ⁻¹(f)
    _invnorm(1, h); _invnorm(2, fa); W.op("sub", 0, 1, 2)


def t_criterion(h, fa):                          # −(Φ⁻¹(h) + Φ⁻¹(f)) / 2
    _invnorm(1, h); _invnorm(2, fa); W.op("add", 0, 1, 2)
    _m.mpfr_mul_2si(B(_REGS[0]), B(_REGS[0]), -1, R); W.op("neg", 0, 0)


def _set_frac(k, q):                             # register k: the rational q at 256 bits (one rounding)
    W.u(k, q.numerator); W.u(6, q.denominator); W.op("div", k, k, 6)


def _var_exact(xs):                              # the sample variance, exact
    n = len(xs)
    m = sum(xs) / n
    return sum((x - m) * (x - m) for x in xs) / (n - 1)


def t_alpha(items):                              # (k / (k − 1)) · (1 − Σ var_i / var_total), exact
    k, n = len(items), len(items[0])
    fs = [[Fraction(x) for x in it] for it in items]
    totals = [sum(fs[i][j] for i in range(k)) for j in range(n)]
    vt = _var_exact(totals)
    if vt == 0:
        return SKIP
    _set_frac(0, Fraction(k, k - 1) * (1 - sum(_var_exact(it) for it in fs) / vt))
    return None


def t_split(items):                              # 2r / (1 + r), r the halves' correlation at 256 bits
    n = len(items[0])
    h = [[sum(Fraction(it[j]) for it in items[p::2]) for j in range(n)] for p in (0, 1)]
    mx, my = sum(h[0]) / n, sum(h[1]) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(h[0], h[1]))
    vv = sum((x - mx) ** 2 for x in h[0]) * sum((y - my) ** 2 for y in h[1])
    if vv == 0:
        return SKIP
    _set_frac(1, vv); W.op("sqrt", 1, 1); _set_frac(2, cov); W.op("div", 1, 2, 1)       # r
    _m.mpfr_set_ui(B(_REGS[2]), 1, R); W.op("add", 2, 2, 1)                             # 1 + r
    if _m.mpfr_sgn(B(_REGS[2])) <= 0:
        return SKIP
    _m.mpfr_mul_2si(B(_REGS[1]), B(_REGS[1]), 1, R); W.op("div", 0, 1, 2)
    return None


def t_score_dim(items, rev, max_score):          # the mean of the items, each reversed one max + 1 − score exactly
    keyed = {k & ((1 << 64) - 1) for k in rev}
    adj = [Fraction(max_score) + 1 - Fraction(x) if j in keyed else Fraction(x) for j, x in enumerate(items)]
    _set_frac(0, sum(adj) / len(items))
    return None


def t_likert(lo, hi):                            # (min + max) / 2, exact
    _set_frac(0, Fraction(lo + hi, 2))
    return None


def t_tscore(raw, m, sd):                        # 50 + 10 · (raw − mean) / sd, exact
    _set_frac(0, 50 + 10 * (Fraction(raw) - Fraction(m)) / Fraction(sd))
    return None


def t_distance(*ab):                             # √Σ (a_i − b_i)², the sum exact
    _set_frac(0, sum((Fraction(x) - Fraction(y)) ** 2 for x, y in zip(ab[:5], ab[5:]))); W.op("sqrt", 0, 0)
    return None


def t_similarity(*ab):                           # a·b / √(|a|²·|b|²), exact under the root; the 1e-15 cut-off guarded
    a, b = ab[:5], ab[5:]
    for v in (a, b):
        if math.sqrt(sum(x * x for x in v)) < 1e-15:
            return SKIP
    sa = sum(Fraction(x) ** 2 for x in a)
    sb = sum(Fraction(x) ** 2 for x in b)
    _set_frac(1, sa * sb); W.op("sqrt", 1, 1)
    _set_frac(2, sum(Fraction(x) * Fraction(y) for x, y in zip(a, b))); W.op("div", 0, 2, 1)
    return None


def t_hypot(dv, da):                             # √(dv² + da²), dv and da exact differences
    _set_frac(0, dv * dv + da * da); W.op("sqrt", 0, 0)
    return None


def t_distance2(sv, sa, ov, oa):                 # √((v₁ − v₂)² + (a₁ − a₂)²)
    return t_hypot(Fraction(sv) - Fraction(ov), Fraction(sa) - Fraction(oa))


def t_intensity(v, a):
    return t_hypot(Fraction(v), Fraction(a))


def t_angle(v, a):                               # atan2(a, v) at 256 bits
    W.d(1, a); W.d(2, v); W.op("atan2", 0, 1, 2)
    return None


def _clampq(x, lo, hi):
    return min(max(x, lo), hi)


def t_blend(k, sv, sa, ov, oa, t):               # field k of self + t·(other − self), t clamped, exact
    tc = _clampq(Fraction(t), 0, 1)
    s, o = (sv, ov) if k == 0 else (sa, oa)
    _set_frac(0, Fraction(s) + tc * (Fraction(o) - Fraction(s)))
    return None


def t_appraise(k, n, p, g, c, nc):               # field k: 0.5p + 0.5g, or 0.6n − 0.4c, clamped (weights as rustc reads)
    if k == 0:
        x = Fraction(0.5) * (Fraction(p) + Fraction(g))
    else:
        x = Fraction(0.6) * Fraction(n) - Fraction(0.4) * Fraction(c)
    _set_frac(0, _clampq(x, -1, 1))
    return None


def t_regulate(k, v, a, strategy, effort):       # field k times 1 − effectiveness · clamp(effort), exact
    red = Fraction(EMO.EFFECT[strategy]) * _clampq(Fraction(effort), 0, 1)
    _set_frac(0, Fraction(v if k == 0 else a) * (1 - red))
    return None


def t_yerkes(a, o, s):                           # max(1 − (a − o)² / s², 0), exact
    _set_frac(0, max(1 - (Fraction(a) - Fraction(o)) ** 2 / Fraction(s) ** 2, Fraction(0)))
    return None


def t_mood_bias(base, cv, ca, mv, ma, w):        # base · (1 + w · (1 − min(d / 2√2, 1))), clamped; √ at 256 bits
    d2 = (Fraction(cv) - Fraction(mv)) ** 2 + (Fraction(ca) - Fraction(ma)) ** 2
    if d2 >= 8:
        _set_frac(0, _clampq(Fraction(base), 0, 1))
        return None
    _set_frac(1, d2 / 8); W.op("sqrt", 1, 1)                             # d / 2√2
    _m.mpfr_set_ui(B(_REGS[2]), 1, R); W.op("sub", 1, 2, 1)              # 1 − d / 2√2
    _set_frac(2, Fraction(w)); W.op("mul", 1, 1, 2)
    _m.mpfr_set_ui(B(_REGS[2]), 1, R); W.op("add", 1, 1, 2)
    _set_frac(2, Fraction(base)); W.op("mul", 0, 1, 2)
    y = _m.mpfr_get_d(B(_REGS[0]), R)
    if y < 0.0 or y > 1.0:
        _set_frac(0, Fraction(min(max(y, 0.0), 1.0)))
    return None


def t_stress_intensity(primary, pc, cr, se):    # threat · (1 − mean of the clamped components), exact
    coping = sum(_clampq(Fraction(x), 0, 1) for x in (pc, cr, se)) / 3
    _set_frac(0, Fraction(STR.THREAT[primary]) * (1 - coping))
    return None


def t_coping(strategy, c):                       # peak · fit, clamped, exact
    c = Fraction(c)
    pk = Fraction(STR.AVERAGE["ProblemFocused"])
    if strategy == "ProblemFocused":
        v = pk * (Fraction(0.5) + Fraction(0.5) * c)
    elif strategy == "EmotionFocused":
        v = pk * (Fraction(0.5) + Fraction(0.5) * (1 - c))
    elif strategy == "SocialSupport":
        v = Fraction(STR.AVERAGE[strategy]) * Fraction(0.8)
    else:
        v = Fraction(STR.AVERAGE[strategy]) * (Fraction(0.3) + Fraction(0.4) * (1 - c))
    _set_frac(0, _clampq(v, 0, 1))
    return None


def t_depletion(init, s, d, rate):               # initial · e^(−rate · clamp(s) · d), the exponent exact
    _set_frac(1, -Fraction(rate) * _clampq(Fraction(s), 0, 1) * Fraction(d)); W.op("exp", 1, 1)
    _set_frac(2, Fraction(init)); W.op("mul", 0, 1, 2)
    return None


def t_stress_perf(s, o, sp, pk):                 # max(peak · (1 − ((s − o) / spread)²), 0), exact
    _set_frac(0, max(Fraction(pk) * (1 - ((Fraction(s) - Fraction(o)) / Fraction(sp)) ** 2), Fraction(0)))
    return None


def t_burnout(i, d, r):                          # clamp(1 − e^(−max(i, 0) · d / r)), the exponent exact
    _set_frac(1, -max(Fraction(i), Fraction(0)) * Fraction(d) / Fraction(r)); W.op("expm1", 0, 1)
    W.op("neg", 0, 0)                            # expm1, since 1 − e^(−x) keeps no bit at 256 bits below 2^-256
    return None


def t_satisfaction(a, c, r):                     # (a + c + r) / 3, exact
    _set_frac(0, (Fraction(a) + Fraction(c) + Fraction(r)) / 3)
    return None


def t_rai(i, d, j, e):                           # 2i + d − j − 2e, exact
    _set_frac(0, 2 * Fraction(i) + Fraction(d) - Fraction(j) - 2 * Fraction(e))
    return None


def t_ev(e, v):                                  # e · v, exact
    _set_frac(0, Fraction(e) * Fraction(v))
    return None


def t_net(i, a, u, c):                           # (i + a + u) / 3 − c, exact
    _set_frac(0, (Fraction(i) + Fraction(a) + Fraction(u)) / 3 - Fraction(c))
    return None


def t_flow(c, s):                                # (1 − |c − s|) · (c + s) / 2, exact
    c, s = Fraction(c), Fraction(s)
    _set_frac(0, (1 - abs(c - s)) * (c + s) / 2)
    return None


def t_gradient(p, b, g):                         # b · (1 + g · p / (1 − p + 1e-6)), the 1e-6 as rustc reads it
    p = Fraction(p)
    _set_frac(0, Fraction(b) * (1 + Fraction(g) * p / (1 - p + Fraction(1e-6))))
    return None


def t_asch(n, u, m, k):                          # max · (1 − e^(−k·n)) · unanimity, the exponent exact
    _set_frac(1, -Fraction(k) * n); W.op("expm1", 1, 1); W.op("neg", 1, 1)
    _set_frac(2, Fraction(m) * Fraction(u)); W.op("mul", 0, 1, 2)
    return None


def t_impact(s, n, t):                           # s · n^t at 256 bits
    W.u(1, n); W.d(2, t); W.op("pow", 1, 1, 2); W.d(2, s); W.op("mul", 0, 1, 2)
    return None


def t_diffusion(s, n, t):                        # s / n^t at 256 bits
    W.u(1, n); W.d(2, t); W.op("pow", 1, 1, 2); W.d(2, s); W.op("div", 0, 2, 1)
    return None


def t_fae(k, c, d, s, b):                        # field k of (c·(1 − b), d·(1 − b), s), exact
    v = [Fraction(c), Fraction(d), Fraction(s)][k]
    _set_frac(0, v * (1 - Fraction(b)) if k < 2 else v)
    return None


def t_comparison(a, b, direction):               # weight · (other − self), exact
    _set_frac(0, Fraction(SOC.WEIGHT[direction]) * (Fraction(b) - Fraction(a)))
    return None


W = Wide()


# ── inputs: the golden rows, and sweeps near a zero result ──

def golden(module, drop_counts=False):
    """{fn: [(inputs, output)]} for the Ok rows with a finite output; with drop_counts, a list's `v:` count is left out
    and its elements kept flat (bayesian's evidence pairs)."""
    out = {}
    path = ROOT / "tests" / "golden" / f"{module}.tsv"
    for line in path.read_text(encoding="utf-8").split("\n")[5:]:
        if not line:
            continue
        fn, cls, ins, outs, _ = line.split("\t")
        if not outs.startswith("f:") or " " in outs:
            continue
        y = struct.unpack("<d", struct.pack("<Q", int(outs[2:], 16)))[0]
        if not math.isfinite(y):
            continue
        args = []
        for t in ins.split(" "):
            if t.startswith("f:"):
                args.append(struct.unpack("<d", struct.pack("<Q", int(t[2:], 16)))[0])
            elif t.startswith("i:"):
                args.append(int(t[2:]) & ((1 << 64) - 1))
            elif drop_counts and t.startswith("v:"):
                continue
            else:
                args = None
                break
        if args is not None:
            out.setdefault(fn.split("::", 1)[1], []).append((tuple(args), y))
    return out


def study_range():
    """Inputs of a study's range, 20,000 a function (a seeded random.Random: a measurement, not a golden grid): stimuli and
    references across eight decades, Fitts distances and widths in pixels, intercepts and slopes in seconds."""
    import random
    g = random.Random(0x70C1)

    def lu(lo, hi):
        return 10.0 ** g.uniform(lo, hi)

    n = 20000
    g = random.Random(0x70C2)
    learning = {
        "ebbinghaus_forgetting": [((lu(-2, 3), lu(-0.3, 2)), None) for _ in range(n)],
        "ebbinghaus_forgetting_full": [((g.uniform(0.0, 1.0), lu(-2, 3), lu(-0.3, 2)), None) for _ in range(n)],
        "spaced_repetition_interval": [((g.randint(1, 30), g.uniform(1.3, 3.0)), None) for _ in range(n)],
        "power_law_of_practice": [((g.randint(1, 1000), g.uniform(1.0, 60.0), g.uniform(0.1, 0.6)), None)
                                  for _ in range(n)],
        "rescorla_wagner": [((g.random(), g.random(), float(g.randint(0, 1)), g.uniform(-1.0, 2.0)), None)
                            for _ in range(n)],
    }
    g = random.Random(0x70C1)
    return learning, {
        "weber_fechner": [((lu(-2, 6), lu(-2, 6), g.uniform(0.1, 30.0)), None) for _ in range(n)],
        "stevens_power_law": [((lu(-3, 5), g.uniform(0.1, 10.0), g.uniform(0.3, 3.5)), None) for _ in range(n)],
        "fitts_law": [((lu(0, 3.3), lu(0, 2.3)), None) for _ in range(n)],
        "fitts_law_shannon": [((lu(-0.3, 3.3), lu(0, 2.3)), None) for _ in range(n)],
        "fitts_law_full": [((lu(0, 3.3), lu(0, 2.3), g.uniform(0.0, 0.5), g.uniform(0.05, 0.3)), None)
                           for _ in range(n)],
        "fitts_law_shannon_full": [((lu(-0.3, 3.3), lu(0, 2.3), g.uniform(0.0, 0.5), g.uniform(0.05, 0.3)), None)
                                   for _ in range(n)],
        "hicks_law": [((g.randint(1, 64), g.uniform(0.05, 0.3)), None) for _ in range(n)],
        "hicks_law_full": [((g.randint(1, 64), g.uniform(0.1, 0.5), g.uniform(0.05, 0.3)), None) for _ in range(n)],
    }


def near_one(k):
    """1 + j·2^-k for small j: a ratio whose log nears 0."""
    return [1.0 + j * 2.0 ** -k for j in (1, 3, -1, 7)] if k < 53 else [1.0]


def sweeps_psychophysics():
    """Where a result nears 0, the quotient's rounding before the log dominates: S / S0, 2D / W and D / W + 1 near 1."""
    wf, fl, sh, shf = [], [], [], []
    for k in range(1, 53):
        for x in near_one(k):
            wf.append(((x * 3.0, 3.0, 1.0), None))
            wf.append(((x, 1.0, 1.0), None))
            fl.append(((x * 5.0, 10.0), None))
    for k in range(1, 70):
        for w in (1.0, 3.0, 10.0):
            sh.append(((w * 2.0 ** -k, w), None))
            shf.append(((w * 2.0 ** -k, w, 0.1, 0.05), None))
    return {"weber_fechner": wf, "fitts_law": fl, "fitts_law_shannon": sh, "fitts_law_shannon_full": shf}


MODEL_LEARNING = {
    "ebbinghaus_forgetting": (LRN.ebbinghaus_forgetting, t_ebbinghaus),
    "ebbinghaus_forgetting_full": (LRN.ebbinghaus_forgetting_full, lambda st, t, s: t_ebbinghaus(t, s, st)),
    "spaced_repetition_interval": (LRN.spaced_repetition_interval, t_spaced),
    "power_law_of_practice": (LRN.power_law_of_practice, t_power_law),
    "rescorla_wagner": (LRN.rescorla_wagner, t_rescorla),
}

MODEL = {
    "weber_fechner": (PSY.weber_fechner, t_weber_fechner),
    "stevens_power_law": (PSY.stevens_power_law, t_stevens),
    "fitts_law": (PSY.fitts_law, lambda d, w: t_fitts(d, w)),
    "fitts_law_shannon": (PSY.fitts_law_shannon, lambda d, w: t_fitts(d, w, True)),
    "fitts_law_full": (PSY.fitts_law_full, lambda d, w, a, b: t_fitts_full(d, w, a, b)),
    "fitts_law_shannon_full": (PSY.fitts_law_shannon_full, lambda d, w, a, b: t_fitts_full(d, w, a, b, True)),
    "hicks_law": (PSY.hicks_law, lambda n, b: t_hicks(n, b)),
    "hicks_law_full": (PSY.hicks_law_full, lambda n, a, b: t_hicks(n, b, a)),
}


def measure(name, cases, models=None):
    model, truth = (models or MODEL)[name]
    errs, zero_truth = [], 0
    with W:
        for args, y in cases:
            if y is None:
                try:
                    y = model(*args)
                except Refusal:
                    continue
                if not math.isfinite(y):
                    continue
            if truth(*args) is SKIP:
                continue
            err, t = W.ulps(0, y)
            if err is None:
                zero_truth += (t == 0.0 and y != 0.0)
                continue
            errs.append((abs(err), args, y, t))
    return errs, zero_truth


def report(name, tag, errs, zero_truth):
    if not errs:
        print(f"  {name:24} {tag:28} no finite non-zero results")
        return 0.0
    errs.sort(key=lambda e: e[0])
    n = len(errs)
    cr = sum(1 for e in errs if e[0] <= 0.5)
    le1 = sum(1 for e in errs if e[0] <= 1.0)
    le2 = sum(1 for e in errs if e[0] <= 2.0)
    mx = errs[-1]
    big = f"{mx[0]:.3g}" if mx[0] < 1e6 else f"{mx[0]:.2e}"
    zt = f"; {zero_truth} with a true 0 and a non-zero result" if zero_truth else ""
    at = repr(mx[1]) if len(repr(mx[1])) <= 120 else repr(mx[1])[:116] + " …)"
    print(f"  {name:24} {tag:28} {n:6}: max {big} ulp at {at}; correctly rounded {100 * cr / n:.1f} %, "
          f"<= 1 ulp {100 * le1 / n:.1f} %, <= 2 ulp {100 * le2 / n:.1f} %{zt}")
    return mx[0]


def psychophysics():
    rows = golden("psychophysics")
    study = study_range()[1]
    sweeps = sweeps_psychophysics()
    for name in MODEL:
        errs, zt = measure(name, study[name])
        report(name, "a study's range", errs, zt)
        errs, zt = measure(name, rows.get(name, []))
        report(name, "golden rows (full range)", errs, zt)
        if name in sweeps:
            errs, zt = measure(name, sweeps[name])
            report(name, "result near 0 (sweep)", errs, zt)


def learning():
    rows = golden("learning")
    study = study_range()[0]
    for name in MODEL_LEARNING:
        errs, zt = measure(name, study[name], MODEL_LEARNING)
        report(name, "a study's range", errs, zt)
        errs, zt = measure(name, rows.get(name, []), MODEL_LEARNING)
        report(name, "golden rows (full range)", errs, zt)


MODEL_DECISION = {
    "prospect_theory_value": (DEC.prospect_theory_value, t_prospect),
    "expected_utility": (lambda *prs: DEC.expected_utility(prs), t_expected_utility),
    "anchoring_bias": (DEC.anchoring_bias, t_anchoring),
    "regret": (DEC.regret, t_regret),
    "probability_weighting": (DEC.probability_weighting, t_weighting),
}


def golden_pairs(module, fn):
    """expected_utility's Ok rows: (the pairs, the output)."""
    out = []
    path = ROOT / "tests" / "golden" / f"{module}.tsv"
    for line in path.read_text(encoding="utf-8").split("\n")[5:]:
        if not line.startswith(f"{module}::{fn}\t"):
            continue
        _, _, ins, outs, _ = line.split("\t")
        if not outs.startswith("f:"):
            continue
        y = struct.unpack("<d", struct.pack("<Q", int(outs[2:], 16)))[0]
        xs = [struct.unpack("<d", struct.pack("<Q", int(tok[2:], 16)))[0] for tok in ins.split(" ")[1:]]
        if math.isfinite(y):
            out.append((tuple(zip(xs[0::2], xs[1::2])), y))
    return out


def decision():
    import random
    g = random.Random(0x70C3)
    n = 20000

    def partition():
        k = g.randint(1, 8)
        cuts = sorted(g.random() for _ in range(k - 1))
        b = [0.0] + cuts + [1.0]
        return tuple((b[j + 1] - b[j], g.uniform(-100.0, 100.0)) for j in range(k))

    study = {
        "prospect_theory_value": [((g.uniform(-1000.0, 1000.0), g.uniform(-1000.0, 1000.0), g.uniform(0.5, 1.0),
                                    g.uniform(0.5, 1.0), g.uniform(1.0, 3.0)), None) for _ in range(n)],
        "expected_utility": [(partition(), None) for _ in range(n)],
        "anchoring_bias": [((g.uniform(0.0, 1000.0), g.uniform(0.0, 1000.0), g.random()), None) for _ in range(n)],
        "regret": [((g.uniform(-100.0, 100.0), g.uniform(-100.0, 100.0)), None) for _ in range(n)],
        "probability_weighting": [((g.random(), g.uniform(0.28, 1.5)), None) for _ in range(n)],
    }
    rows = golden("decision")
    rows["expected_utility"] = golden_pairs("decision", "expected_utility")
    near = [((1.0 - 2.0 ** -k, gm), None) for k in range(1, 54) for gm in (0.28, 0.61, 0.69, 1.0)]
    for name in MODEL_DECISION:
        errs, zt = measure(name, study[name], MODEL_DECISION)
        report(name, "a study's range", errs, zt)
        errs, zt = measure(name, rows.get(name, []), MODEL_DECISION)
        report(name, "golden rows (full range)", errs, zt)
    errs, zt = measure("probability_weighting", near, MODEL_DECISION)
    report("probability_weighting", "p = 1 − 2^-k (sweep)", errs, zt)


MODEL_IRT = {
    "rasch_probability": (IRT.rasch_probability, t_rasch),
    "two_pl_probability": (IRT.two_pl_probability, t_2pl),
    "three_pl_probability": (IRT.three_pl_probability, t_3pl),
    "item_information_2pl": (IRT.item_information_2pl, t_info2),
    "item_information_3pl": (IRT.item_information_3pl, t_info3),
    "test_information_2pl": (lambda th, *its: IRT.test_information_2pl(th, its), lambda th, *its: _sum_terms(th, its)),
    "ability_standard_error": (IRT.ability_standard_error, t_se),
}


def irt():
    import random
    g = random.Random(0x70C4)
    n = 20000

    def ab():
        return g.uniform(-4.0, 4.0), g.uniform(-3.0, 3.0), g.uniform(0.2, 2.5)

    study = {
        "rasch_probability": [((g.uniform(-4.0, 4.0), g.uniform(-3.0, 3.0)), None) for _ in range(n)],
        "two_pl_probability": [(ab(), None) for _ in range(n)],
        "three_pl_probability": [(ab() + (g.uniform(0.0, 0.35),), None) for _ in range(n)],
        "item_information_2pl": [(ab(), None) for _ in range(n)],
        "item_information_3pl": [(ab() + (g.uniform(0.0, 0.35),), None) for _ in range(n)],
        "test_information_2pl": [((g.uniform(-4.0, 4.0),) + tuple((g.uniform(-3.0, 3.0), g.uniform(0.3, 2.5))
                                  for _ in range(g.randint(5, 20))), None) for _ in range(5000)],
        "ability_standard_error": [((g.uniform(0.1, 50.0),), None) for _ in range(n)],
    }
    rows = golden("irt")
    for name in MODEL_IRT:
        errs, zt = measure(name, study[name], MODEL_IRT)
        report(name, "a study's range", errs, zt)
        if name != "test_information_2pl":
            errs, zt = measure(name, rows.get(name, []), MODEL_IRT)
            report(name, "golden rows (full range)", errs, zt)
    tail = [((th, 0.0, 1.0), None) for th in (2.0, 5.0, 10.0, 15.0, 20.0, 30.0, -5.0, -20.0)]
    errs, zt = measure("item_information_2pl", tail, MODEL_IRT)
    report("item_information_2pl", "θ − b from −20 to 30", errs, zt)


MODEL_BRIDGE = {
    "t_statistic_to_d_prime": (BRG.t_statistic_to_d_prime, t_d_prime),
    "t_statistic_to_cohens_d": (BRG.t_statistic_to_cohens_d, t_cohens_d),
    "smoothing_alpha_to_stability": (BRG.smoothing_alpha_to_stability, t_smoothing),
    "posterior_to_odds": (BRG.posterior_to_odds, t_odds),
    "f_statistic_to_eta_squared": (BRG.f_statistic_to_eta_squared, t_eta),
}


def bridge():
    """The composite bridges; exp (logistic_coeff_to_odds_ratio, loglog_regression's a), tanh and the clamps are one
    correctly rounded primitive or exact."""
    import random
    g = random.Random(0x70C5)
    n = 20000
    study = {
        "t_statistic_to_d_prime": [((g.uniform(-10.0, 10.0), g.randint(1, 10000)), None) for _ in range(n)],
        "t_statistic_to_cohens_d": [((g.uniform(-6.0, 6.0), g.randint(1, 500), g.randint(1, 500)), None)
                                    for _ in range(n)],
        "smoothing_alpha_to_stability": [((g.random(),), None) for _ in range(n)],
        "posterior_to_odds": [((g.random(),), None) for _ in range(n)],
        "f_statistic_to_eta_squared": [((g.uniform(0.0, 20.0), g.randint(1, 10), g.randint(1, 200)), None)
                                       for _ in range(n)],
    }
    rows = golden("bridge")
    for name in MODEL_BRIDGE:
        errs, zt = measure(name, study[name], MODEL_BRIDGE)
        report(name, "a study's range", errs, zt)
        errs, zt = measure(name, rows.get(name, []), MODEL_BRIDGE)
        report(name, "golden rows (full range)", errs, zt)
    near = [((1.0 - 2.0 ** -k,), None) for k in range(1, 54)]
    errs, zt = measure("posterior_to_odds", near, MODEL_BRIDGE)
    report("posterior_to_odds", "p = 1 − 2^-k (sweep)", errs, zt)


MODEL_COGNITION = {
    "available_capacity": (COG.available_capacity, t_available),
    "speed_ratio": (COG.speed_ratio, t_speed),
    "cognitive_load": (lambda *a: COG.cognitive_load(a[:-1], a[-1]), t_load),
    "nback_accuracy": (COG.nback_accuracy, t_nback),
    "complex_span_capacity": (COG.complex_span_capacity, t_span),
    "updating_cost": (COG.updating_cost, t_updating),
}


def cognition():
    import random
    g = random.Random(0x70C6)
    n = 20000

    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    study = {
        "available_capacity": [((g.randint(3, 9), g.randint(2, 6), f32(g.random())), None) for _ in range(n)],
        "speed_ratio": [((g.uniform(50.0, 500.0), g.uniform(500.0, 5000.0)), None) for _ in range(n)],
        "cognitive_load": [(tuple((g.uniform(0.0, 0.5), g.uniform(0.0, 0.3)) for _ in range(g.randint(1, 8)))
                            + (g.uniform(0.5, 4.0),), None) for _ in range(n)],
        "nback_accuracy": [((g.randint(1, 6), g.uniform(2.0, 7.0), g.uniform(0.2, 0.6)), None) for _ in range(n)],
        "complex_span_capacity": [((g.uniform(3.0, 5.0), g.random(), g.uniform(0.5, 0.9)), None) for _ in range(n)],
        "updating_cost": [((g.uniform(300.0, 700.0), g.uniform(10.0, 100.0), g.randint(0, 20), g.uniform(0.0, 80.0),
                            g.random()), None) for _ in range(n)],
    }
    for name in MODEL_COGNITION:
        errs, zt = measure(name, study[name], MODEL_COGNITION)
        report(name, "a study's range", errs, zt)


MODEL_MEMORY = {
    "base_level_activation": (lambda *a: MEM.base_level_activation(a[:-1], a[-1]), t_base_level),
    "spreading_activation": (lambda b, *prs: MEM.spreading_activation(b, prs), t_spreading),
    "retrieval_probability": (MEM.retrieval_probability, t_retrieval_p),
    "retrieval_latency": (MEM.retrieval_latency, t_latency),
    "encoding_specificity": (MEM.encoding_specificity, t_specificity),
}


def memory():
    import random
    g = random.Random(0x70C7)
    n = 20000
    study = {
        "base_level_activation": [(tuple(10.0 ** g.uniform(0.0, 4.0) for _ in range(g.randint(1, 12)))
                                   + (g.uniform(0.2, 0.8),), None) for _ in range(5000)],
        "spreading_activation": [((g.uniform(-1.0, 2.0),) + tuple((g.random(), g.uniform(0.0, 2.0))
                                  for _ in range(g.randint(1, 8))), None) for _ in range(n)],
        "retrieval_probability": [((g.uniform(-3.0, 3.0), g.uniform(-1.0, 1.0), g.uniform(0.2, 1.0)), None)
                                  for _ in range(n)],
        "retrieval_latency": [((g.uniform(-3.0, 3.0), g.uniform(0.2, 2.0), g.uniform(0.2, 1.0)), None)
                              for _ in range(n)],
        "encoding_specificity": [((g.random(), g.random(), g.uniform(1.0, 3.0)), None) for _ in range(n)],
    }
    for name in MODEL_MEMORY:
        errs, zt = measure(name, study[name], MODEL_MEMORY)
        report(name, "a study's range", errs, zt)


MODEL_ATTENTION = {
    "posner_cueing_rt": (ATT.posner_cueing_rt, t_posner),
    "orienting_effect": (ATT.orienting_effect, t_orienting),
    "inhibition_of_return": (ATT.inhibition_of_return, t_ior),
    "visual_search_rt": (ATT.visual_search_rt, t_search),
    "search_slope": (ATT.search_slope, t_slope),
    "attentional_blink": (ATT.attentional_blink, t_blink),
    "capacity_throughput": (ATT.capacity_throughput, t_throughput),
}


def attention():
    import random
    g = random.Random(0x70C8)
    n = 20000

    def sizes():
        a = g.randint(1, 32)
        b = g.randint(1, 31)
        return a, (b if b < a else b + 1)

    def slope_case():
        a, b = sizes()
        return (g.uniform(300.0, 1500.0), a, g.uniform(300.0, 1500.0), b), None

    study = {
        "posner_cueing_rt": [((g.uniform(200.0, 600.0), g.choice(ATT.VALIDITIES), g.uniform(20.0, 50.0),
                               g.uniform(30.0, 80.0)), None) for _ in range(n)],
        "orienting_effect": [((g.uniform(20.0, 50.0), g.uniform(30.0, 80.0)), None) for _ in range(n)],
        "inhibition_of_return": [((g.uniform(0.0, 1000.0), g.uniform(10.0, 50.0), g.uniform(200.0, 400.0),
                                   g.uniform(20.0, 100.0)), None) for _ in range(n)],
        "visual_search_rt": [((g.choice(ATT.SEARCHES), g.randint(1, 32), g.uniform(300.0, 700.0),
                               g.uniform(5.0, 60.0), g.randint(0, 1)), None) for _ in range(n)],
        "search_slope": [slope_case() for _ in range(n)],
        "attentional_blink": [((g.randint(1, 10), g.uniform(0.8, 1.0), g.uniform(0.2, 0.6), g.uniform(2.0, 4.0),
                                g.uniform(1.0, 2.0)), None) for _ in range(n)],
        "capacity_throughput": [((g.uniform(1.0, 12.0), g.uniform(4.0, 9.0)), None) for _ in range(n)],
    }
    rows = golden("attention")
    for name in MODEL_ATTENTION:
        errs, zt = measure(name, study[name], MODEL_ATTENTION)
        report(name, "a study's range", errs, zt)
        if name in rows:
            errs, zt = measure(name, rows[name], MODEL_ATTENTION)
            report(name, "golden rows", errs, zt)
    # Near the crossover 1 − 2σ cancels: σ's rounding near ½ is left in a result near 0.
    near = [((300.0 + j * 2.0 ** -k, 30.0, 300.0, 50.0), None) for k in range(1, 45) for j in (1, 3, -1, -5)]
    errs, zt = measure("inhibition_of_return", near, MODEL_ATTENTION)
    report("inhibition_of_return", "soa = crossover + j·2^-k", errs, zt)
    # Near the floor the subtraction cancels: the product depth · curve's rounding is left in a result near 0.
    floor = []
    for lag, c in ((3, 2.0), (5, 3.0), (2, 4.0)):
        curve = ATT.exp(-0.5 * ATT.powi((float(lag) - c) / 1.5, 2))
        for k in range(1, 50):
            for j in (1, 3, 7):
                floor.append(((lag, 0.4 * curve * (1.0 + j * 2.0 ** -k), 0.4, c, 1.5), None))
    errs, zt = measure("attentional_blink", floor, MODEL_ATTENTION)
    report("attentional_blink", "baseline = depth·curve·(1 + j·2^-k)", errs, zt)


MODEL_BAYESIAN = {
    "bayes_posterior": (BAY.bayes_posterior, t_bayes),
    "base_rate_neglect": (BAY.base_rate_neglect, t_neglect),
    "odds_to_probability": (BAY.odds_to_probability, t_o2p),
    "probability_to_odds": (BAY.probability_to_odds, t_p2o),
    "conservative_updating": (BAY.conservative_updating, t_conservative),
    "sequential_update": (lambda p, *flat: BAY.sequential_update(p, list(zip(flat[0::2], flat[1::2]))), t_sequential),
}


def bayesian():
    import random
    g = random.Random(0x70C9)
    n = 20000

    def lu(lo, hi):
        return 10.0 ** g.uniform(lo, hi)

    def chain_case():
        k = g.randint(1, 20)
        return (g.uniform(0.05, 0.95),) + tuple(x for _ in range(k) for x in (g.uniform(0.05, 0.95),
                                                                              g.uniform(0.05, 0.95))), None

    study = {
        "bayes_posterior": [((lu(-4, -0.3), g.uniform(0.5, 1.0), g.uniform(0.01, 0.5)), None) for _ in range(n)],
        "base_rate_neglect": [((lu(-4, -0.3), g.uniform(0.5, 1.0), g.uniform(0.01, 0.5), g.random()), None)
                              for _ in range(n)],
        "odds_to_probability": [((lu(-6, 6),), None) for _ in range(n)],
        "probability_to_odds": [((g.random(),), None) for _ in range(n)],
        "conservative_updating": [((g.uniform(0.05, 0.95), g.uniform(0.5, 0.95), g.uniform(0.05, 0.5),
                                    g.uniform(0.2, 0.5)), None) for _ in range(n)],
        "sequential_update": [chain_case() for _ in range(5000)],
    }
    rows = golden("bayesian", drop_counts=True)
    for name in MODEL_BAYESIAN:
        errs, zt = measure(name, study[name], MODEL_BAYESIAN)
        report(name, "a study's range", errs, zt)
        if name in rows:
            errs, zt = measure(name, rows[name], MODEL_BAYESIAN)
            report(name, "golden rows", errs, zt)
    # The log-odds route near a zero result: logistic(x) for x far below 0 carries x's rounding times |x|.
    tiny = [((10.0 ** -k, 0.9, 0.1, 0.5), None) for k in range(2, 300, 3)]
    errs, zt = measure("conservative_updating", tiny, MODEL_BAYESIAN)
    report("conservative_updating", "prior 10^-k (sweep)", errs, zt)
    # 1.1.0's long chains, out past the odds' overflow on the log path and back.
    chains = []
    for lh, m in ((0.6, 91), (0.8, 27), (0.9, 17), (0.99, 9), (0.9, 400), (0.9, 330), (0.7, 900)):
        flat = (lh, 1.0 - lh) * m + (1.0 - lh, lh) * m
        chains.append(((0.5,) + flat, None))
    errs, zt = measure("sequential_update", chains, MODEL_BAYESIAN)
    report("sequential_update", "1.1.0's there-and-back chains", errs, zt)


MODEL_PERCEPTION = {
    "d_prime": (PER.d_prime, t_dprime),
    "criterion_c": (PER.criterion_c, t_criterion),
}


def perception():
    import random
    g = random.Random(0x70CA)
    n = 5000
    study = {
        "d_prime": [((g.uniform(0.5, 0.99), g.uniform(0.01, 0.5)), None) for _ in range(n)],
        "criterion_c": [((g.uniform(0.5, 0.99), g.uniform(0.01, 0.5)), None) for _ in range(n)],
    }
    rows = golden("perception")
    for name in MODEL_PERCEPTION:
        errs, zt = measure(name, study[name], MODEL_PERCEPTION)
        report(name, "a study's range", errs, zt)
        errs, zt = measure(name, rows[name], MODEL_PERCEPTION)
        report(name, "golden rows", errs, zt)
    # The probit alone: d′(p, ½) is z(p) − 0 bit for bit.
    sweep = [((p, 0.5), None) for p in PER.probit_sweep()]
    errs, zt = measure("d_prime", sweep, MODEL_PERCEPTION)
    report("probit", "the golden sweep, as d′(p, ½)", errs, zt)
    # Near a zero result d′ and c subtract two probits of nearly equal size: ill-conditioned in the rates themselves.
    near = [((0.3 * (1.0 + j * 2.0 ** -k), 0.3), None) for k in range(4, 50, 3) for j in (1, 3)]
    errs, zt = measure("d_prime", near, MODEL_PERCEPTION)
    report("d_prime", "h = f·(1 + j·2^-k), f = 0.3", errs, zt)


MODEL_PSYCHOMETRICS = {
    "cronbachs_alpha": (PSM.cronbachs_alpha, t_alpha),
    "split_half_reliability": (PSM.split_half_reliability, t_split),
    "score_dimension": (PSM.score_dimension, t_score_dim),
    "likert_midpoint": (PSM.likert_midpoint, t_likert),
    "raw_to_t_score": (PSM.raw_to_t_score, t_tscore),
    "profile_distance": (lambda *ab: PSM.profile_distance(ab[:5], ab[5:]), t_distance),
    "profile_similarity": (lambda *ab: PSM.profile_similarity(ab[:5], ab[5:]), t_similarity),
}


def golden_psychometrics():
    """{fn: [(args, output)]} for psychometrics' Ok rows with a finite output, the matrices and lists rebuilt from
    their `v:` counts."""
    def fv(tok):
        return struct.unpack("<d", struct.pack("<Q", int(tok[2:], 16)))[0]

    out = {}
    path = ROOT / "tests" / "golden" / "psychometrics.tsv"
    for line in path.read_text(encoding="utf-8").split("\n")[5:]:
        if not line:
            continue
        fn, cls, ins, outs, _ = line.split("\t")
        name = fn.split("::", 1)[1]
        if name not in MODEL_PSYCHOMETRICS or not outs.startswith("f:"):
            continue
        y = fv(outs)
        if not math.isfinite(y):
            continue
        toks = ins.split(" ")
        if name in ("cronbachs_alpha", "split_half_reliability"):
            k, at, items = int(toks[0][2:]), 1, []
            for _ in range(k):
                n = int(toks[at][2:])
                items.append([fv(x) for x in toks[at + 1:at + 1 + n]])
                at += 1 + n
            args = (items,)
        elif name == "score_dimension":
            n = int(toks[0][2:])
            items = [fv(x) for x in toks[1:1 + n]]
            m = int(toks[1 + n][2:])
            rev = [int(x[2:]) for x in toks[2 + n:2 + n + m]]
            args = (items, rev, fv(toks[-1]))
        else:
            args = tuple(fv(x) if x.startswith("f:") else int(x[2:]) & ((1 << 64) - 1) for x in toks)
        out.setdefault(name, []).append((args, y))
    return out


def psychometrics():
    import random
    g = random.Random(0x70CB)
    f32 = PSM.S.to_f32

    def likert_matrix(k, n, noise):
        theta = [g.gauss(0.0, 1.0) for _ in range(n)]
        return [[f32(float(min(5, max(1, round(3.0 + th + g.gauss(0.0, noise)))))) for th in theta] for _ in range(k)]

    def profile():
        return [g.uniform(1.0, 5.0) for _ in range(5)]

    study = {
        "cronbachs_alpha": [((likert_matrix(g.randint(2, 12), g.randint(10, 80), g.uniform(0.3, 2.0)),), None)
                            for _ in range(600)],
        "split_half_reliability": [((likert_matrix(g.randint(4, 12), g.randint(10, 80), g.uniform(0.3, 2.0)),), None)
                                   for _ in range(600)],
        "score_dimension": [(([f32(float(g.randint(1, 5))) for _ in range(10)], [g.randint(0, 9) for _ in range(3)],
                              5.0), None) for _ in range(3000)],
        "likert_midpoint": [((g.randint(0, 10), g.randint(0, 10)), None) for _ in range(1000)],
        "raw_to_t_score": [((g.uniform(1.0, 5.0), g.uniform(2.0, 4.0), g.uniform(0.5, 1.5)), None) for _ in range(5000)],
        "profile_distance": [(tuple(profile() + profile()), None) for _ in range(5000)],
        "profile_similarity": [(tuple(profile() + profile()), None) for _ in range(5000)],
    }
    rows = golden_psychometrics()
    for name in MODEL_PSYCHOMETRICS:
        errs, zt = measure(name, study[name], MODEL_PSYCHOMETRICS)
        report(name, "a study's range", errs, zt)
        errs, zt = measure(name, rows.get(name, []), MODEL_PSYCHOMETRICS)
        report(name, "golden rows", errs, zt)
    # A usable scale: alpha ≥ 0.5 (the study's range reaches toward 0 as the noise grows).
    usable = []
    while len(usable) < 600:
        m = likert_matrix(g.randint(2, 12), g.randint(10, 80), g.uniform(0.3, 2.0))
        try:
            if PSM.cronbachs_alpha(m) >= 0.5:
                usable.append(((m,), None))
        except Refusal:
            pass
    errs, zt = measure("cronbachs_alpha", usable, MODEL_PSYCHOMETRICS)
    report("cronbachs_alpha", "a usable scale (alpha >= 0.5)", errs, zt)
    # Alpha near 0: Σ var_i ≈ var_total, the items uncorrelated, so 1 − Σ var_i / var_total cancels.
    flat = [((likert_matrix(g.randint(2, 6), g.randint(10, 40), 40.0),), None) for _ in range(600)]
    errs, zt = measure("cronbachs_alpha", flat, MODEL_PSYCHOMETRICS)
    report("cronbachs_alpha", "uncorrelated items (alpha ≈ 0)", errs, zt)


MODEL_EMOTION = {
    "Affect::distance": (EMO.distance, t_distance2),
    "Affect::intensity": (EMO.intensity, t_intensity),
    "Affect::angle": (EMO.angle, t_angle),
    "Affect::blend.valence": (lambda *a: EMO.blend(*a)[0], lambda *a: t_blend(0, *a)),
    "Affect::blend.arousal": (lambda *a: EMO.blend(*a)[1], lambda *a: t_blend(1, *a)),
    "appraise.valence": (lambda *a: EMO.appraise(*a)[0], lambda *a: t_appraise(0, *a)),
    "appraise.arousal": (lambda *a: EMO.appraise(*a)[1], lambda *a: t_appraise(1, *a)),
    "regulate.valence": (lambda *a: EMO.regulate(*a)[0], lambda *a: t_regulate(0, *a)),
    "regulate.arousal": (lambda *a: EMO.regulate(*a)[1], lambda *a: t_regulate(1, *a)),
    "yerkes_dodson": (EMO.yerkes_dodson, t_yerkes),
    "mood_congruent_bias": (EMO.mood_congruent_bias, t_mood_bias),
}


def emotion():
    import random
    g = random.Random(0x70CC)
    n = 5000

    def u(lo=-1.0, hi=1.0):                        # full 53-bit significands (uniform()'s carry at most 52)
        return g.uniform(lo, hi) * 0.7853981633974483 / 0.7853981633974484

    study = {
        "Affect::distance": [((u(), u(), u(), u()), None) for _ in range(n)],
        "Affect::intensity": [((u(), u()), None) for _ in range(n)],
        "Affect::angle": [((u(), u()), None) for _ in range(n)],
        "Affect::blend.valence": [((u(), u(), u(), u(), g.random()), None) for _ in range(n)],
        "appraise.valence": [(tuple(u() for _ in range(5)), None) for _ in range(n)],
        "regulate.valence": [((u(), u(), g.choice(EMO.STRATEGIES), g.random()), None) for _ in range(n)],
        "yerkes_dodson": [((g.random(), g.random(), g.uniform(0.1, 1.0)), None) for _ in range(n)],
        "mood_congruent_bias": [((g.random(), u(), u(), u(), u(), g.uniform(0.0, 1.0)), None) for _ in range(n)],
    }
    for k in ("Affect::blend", "appraise", "regulate"):
        study[k + ".arousal"] = study[k + ".valence"]
    rows = golden("emotion", drop_counts=False)
    for name in MODEL_EMOTION:
        errs, zt = measure(name, study[name], MODEL_EMOTION)
        report(name, "a study's range", errs, zt)
        key = name.split(".")[0]
        if key in rows and name in ("Affect::distance", "Affect::intensity", "Affect::angle", "yerkes_dodson",
                                    "mood_congruent_bias"):
            errs, zt = measure(name, rows[key], MODEL_EMOTION)
            report(name, "golden rows", errs, zt)


MODEL_STRESS = {
    "stress_intensity": (STR.stress_intensity, t_stress_intensity),
    "coping_effectiveness": (STR.coping_effectiveness, t_coping),
    "resource_depletion": (STR.resource_depletion, t_depletion),
    "stress_performance": (STR.stress_performance, t_stress_perf),
    "burnout_risk": (STR.burnout_risk, t_burnout),
}


def stress():
    import random
    g = random.Random(0x70CD)
    n = 5000

    def u(lo, hi):                                 # full 53-bit significands
        return g.uniform(lo, hi) * 0.7853981633974483 / 0.7853981633974484

    study = {
        "stress_intensity": [((g.choice(STR.PRIMARY), u(0, 1), u(0, 1), u(0, 1)), None) for _ in range(n)],
        "coping_effectiveness": [((g.choice(STR.STRATEGIES), u(0, 1)), None) for _ in range(n)],
        "resource_depletion": [((u(0.1, 10), u(0, 1), u(0, 50), u(0.01, 2)), None) for _ in range(n)],
        "stress_performance": [((u(0, 1), u(0, 1), u(0.05, 1), u(0, 2)), None) for _ in range(n)],
        "burnout_risk": [((u(0, 1), u(0, 20), u(0.1, 5)), None) for _ in range(n)],
    }
    rows = golden("stress")
    for name in MODEL_STRESS:
        errs, zt = measure(name, study[name], MODEL_STRESS)
        report(name, "a study's range", errs, zt)
        if name in ("resource_depletion", "stress_performance", "burnout_risk"):
            errs, zt = measure(name, rows.get(name, []), MODEL_STRESS)
            report(name, "golden rows", errs, zt)
    # burnout risk near 0, where the risk is x − x²/2 …: 1 − e^(−x) cancels for a small exposure x, so 1.1.0's order
    # and 2.0's lost every bit below 2^-53, and expm1 keeps them all (2.1, ADR 0005)
    tiny = [((10.0 ** -k, 1.0, 1.0), None) for k in range(1, 300, 4)]
    errs, zt = measure("burnout_risk", tiny, MODEL_STRESS)
    report("burnout_risk", "exposure 10^-k (sweep)", errs, zt)


MODEL_MOTIVATION = {
    "BasicNeeds::satisfaction": (MOT.satisfaction, t_satisfaction),
    "relative_autonomy_index": (MOT.relative_autonomy_index, t_rai),
    "expectancy_value": (MOT.expectancy_value, t_ev),
    "TaskValue::net_value": (MOT.net_value, t_net),
    "flow_state": (MOT.flow_state, t_flow),
    "goal_gradient": (MOT.goal_gradient, t_gradient),
}


def motivation():
    import random
    g = random.Random(0x70CE)
    n = 5000

    def u(lo, hi):                                 # full 53-bit significands
        return g.uniform(lo, hi) * 0.7853981633974483 / 0.7853981633974484

    study = {
        "BasicNeeds::satisfaction": [((u(0, 1), u(0, 1), u(0, 1)), None) for _ in range(n)],
        "relative_autonomy_index": [((u(1, 7), u(1, 7), u(1, 7), u(1, 7)), None) for _ in range(n)],
        "expectancy_value": [((u(0, 1), u(-10, 10)), None) for _ in range(n)],
        "TaskValue::net_value": [((u(0, 1), u(0, 1), u(0, 1), u(0, 1)), None) for _ in range(n)],
        "flow_state": [((u(0, 1), u(0, 1)), None) for _ in range(n)],
        "goal_gradient": [((u(0, 0.999), u(0, 5), u(0, 3)), None) for _ in range(n)],
    }
    for name in MODEL_MOTIVATION:
        errs, zt = measure(name, study[name], MODEL_MOTIVATION)
        report(name, "a study's range", errs, zt)


MODEL_SOCIAL = {
    "asch_conformity": (SOC.asch_conformity, t_asch),
    "social_impact": (SOC.social_impact, t_impact),
    "social_impact_diffusion": (SOC.social_impact_diffusion, t_diffusion),
    "fundamental_attribution_error.consensus": (lambda *a: SOC.fundamental_attribution_error(*a)[0],
                                                lambda *a: t_fae(0, *a)),
    "social_comparison_shift": (SOC.social_comparison_shift, t_comparison),
}


def social():
    import random
    g = random.Random(0x70CF)
    n = 5000

    def u(lo, hi):                                 # full 53-bit significands
        return g.uniform(lo, hi) * 0.7853981633974483 / 0.7853981633974484

    def cmp_case():
        a, b = u(0, 10), u(0, 10)
        return (a, b, "Upward" if b >= a else "Downward")

    study = {
        "asch_conformity": [((g.randint(1, 20), u(0, 1), u(0, 0.5), u(0.1, 2)), None) for _ in range(n)],
        "social_impact": [((u(0, 20), g.randint(1, 100), u(0.05, 1)), None) for _ in range(n)],
        "social_impact_diffusion": [((u(0, 20), g.randint(1, 100), u(0.05, 1)), None) for _ in range(n)],
        "fundamental_attribution_error.consensus": [((u(0, 1), u(0, 1), u(0, 1), u(0, 1)), None) for _ in range(n)],
        "social_comparison_shift": [(cmp_case(), None) for _ in range(n)],
    }
    for name in MODEL_SOCIAL:
        errs, zt = measure(name, study[name], MODEL_SOCIAL)
        report(name, "a study's range", errs, zt)
    # Asch near a zero group effect, where 1 − e^(−k·n) cancels for a small k·n, as burnout_risk's does: expm1 since 2.1
    tiny = [((1, 1.0, 0.37, 10.0 ** -e), None) for e in range(1, 300, 4)]
    errs, zt = measure("asch_conformity", tiny, MODEL_SOCIAL)
    report("asch_conformity", "k = 10^-e, n = 1 (sweep)", errs, zt)


MODULES = {"psychophysics": psychophysics, "learning": learning, "decision": decision, "irt": irt, "bridge": bridge,
           "cognition": cognition, "memory": memory, "attention": attention, "bayesian": bayesian,
           "perception": perception, "psychometrics": psychometrics, "emotion": emotion, "stress": stress,
           "motivation": motivation, "social": social}


def main(argv):
    which = argv[1:] or list(MODULES)
    print(f"P7: the closed forms on correctly rounded primitives, against the formula at {PREC} bits "
          f"(MPFR {mpfr_ref.VERSION})")
    for m in which:
        print(f"== {m}")
        MODULES[m]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
