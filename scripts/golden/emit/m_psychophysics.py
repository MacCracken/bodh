"""`psychophysics.tsv` (M2 part 1): Rust 1.1.0's src/psychophysics.rs, transcribed statement for statement and
evaluated in binary64 (port plan §3.1): `+ − × ÷` are Python's float operations, ln / log2 / powf are MPFR's correctly
rounded values (mpfr_ref.py), and the validators run in 1.1.0's check order. validate.py re-derives every row from its
own reading of the source.

Rows, each fn with one class (port plan §6):
- `psychophysics::weber_fechner` f:stimulus_intensity f:reference f:k (C);
- `psychophysics::weber_fraction` f:delta_intensity f:reference_intensity (B);
- `psychophysics::stevens_power_law` f:stimulus f:k f:exponent (C);
- `psychophysics::StevensExponent::value` e:StevensExponent.<Variant> → f: (A);
- `psychophysics::fitts_law`, `fitts_law_shannon` f:distance f:width (C);
- `psychophysics::fitts_law_full`, `fitts_law_shannon_full` f:distance f:width f:a f:b (C);
- `psychophysics::hicks_law` i:choices f:b, and `hicks_law_full` i:choices f:a f:b (C). `choices` is a usize: a word
  at or past 2⁶³ (`i:` negative) keeps 1.1.0's result, and its note names ADR 0002 row 8, under which the port refuses
  it with InvalidParameter;
- `psychophysics::StevensExponent::to_json` e: → s:<serde_json's text> and `::from_json` s:<document> → e: or
  E:Deserialize (A), serde_json 1.0.154's verdict from serde_read.py (ADR 0004).
Each fn's grid: every argument over 16 edges (crossed in full up to three arguments; a four-argument fn crosses each
pair with the other pair held), 1.1.0's own test cases, every branch point at, one ulp below and one ulp above
(weber_fechner's normal-ratio test at MIN_POSITIVE and at overflow; fitts_law's 2·d and d/w + 1 roundings), and 300 or
more seeded calls."""
from pathlib import Path

import mpfr_ref
import rustsrc
from . import datafile
from . import semantics as S
from . import serde_read as R
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng, pow2
from .tsv import Module, bits, e, err, f, from_bits, i, s

ROOT = Path(__file__).resolve().parents[3]
MOD = "psychophysics"
ENUMS = [("StevensExponent", ["value"])]
ROW8 = "ADR 0002 row 8: a usize at or past 2^63 is refused"


class Refusal(Exception):
    def __init__(self, variant):
        super().__init__(variant)
        self.variant = variant


# ── 1.1.0's error.rs and math.rs, as gen.py's model ──

def validate_finite(x):
    if not S.is_finite(x):
        raise Refusal("InvalidParameter")


def validate_positive(x):
    validate_finite(x)
    if not x > 0.0:
        raise Refusal("InvalidParameter")


def validate_non_negative(x):
    validate_finite(x)
    if not x >= 0.0:
        raise Refusal("InvalidParameter")


def finite_result(x):
    if not S.is_finite(x):
        raise Refusal("ComputationError")
    return x


def ln(x):
    return mpfr_ref.cr("ln", x)


def log2(x):
    return mpfr_ref.cr("log2", x)


def powf(x, y):
    return mpfr_ref.cr2("powf", x, y)


# ── 1.1.0's psychophysics.rs ──

def weber_fechner(stimulus_intensity, reference, k):
    validate_positive(stimulus_intensity)
    validate_positive(reference)
    validate_finite(k)
    ratio = stimulus_intensity / reference
    if S.is_finite(ratio) and ratio >= MIN_POSITIVE:
        log_ratio = ln(ratio)
    else:
        log_ratio = ln(stimulus_intensity) - ln(reference)
    return finite_result(k * log_ratio)


def weber_fraction(delta_intensity, reference_intensity):
    validate_non_negative(delta_intensity)
    validate_positive(reference_intensity)
    return delta_intensity / reference_intensity


def stevens_power_law(stimulus, k, exponent):
    validate_non_negative(stimulus)
    validate_finite(k)
    validate_positive(exponent)
    return finite_result(k * powf(stimulus, exponent))


def fitts_law(distance, width):
    validate_positive(distance)
    validate_positive(width)
    return log2(2.0 * distance / width)


def fitts_law_shannon(distance, width):
    validate_non_negative(distance)
    validate_positive(width)
    return log2(distance / width + 1.0)


def fitts_law_full(distance, width, a, b):
    id_ = fitts_law(distance, width)
    validate_finite(a)
    validate_finite(b)
    return a + b * id_


def fitts_law_shannon_full(distance, width, a, b):
    id_ = fitts_law_shannon(distance, width)
    validate_finite(a)
    validate_finite(b)
    return a + b * id_


def hicks_law(choices, b):
    if choices == 0:
        raise Refusal("InvalidParameter")
    validate_finite(b)
    return b * log2(S.usize_as_f64(choices))


def hicks_law_full(choices, a, b):
    validate_finite(a)
    info_component = hicks_law(choices, b)
    return a + info_component


# ── grids ──

SUB_MAX = from_bits(0x000FFFFFFFFFFFFF)
EDGES = [0.0, -0.0, TINY, -TINY, SUB_MAX, MIN_POSITIVE, 0.5, 1.0, 2.0, 10000000000.0, MAXF, -MAXF, INF, -INF, NAN,
         -1.0]
CHOICES = [0, 1, 2, 3, 4, 7, 8, 9, 1000, 1 << 32, (1 << 53) - 1, 1 << 53, (1 << 53) + 1, (1 << 63) - 1, 1 << 63,
           (1 << 64) - 1]


def nxt(x):
    return from_bits(bits(x) + 1) if x >= 0.0 else from_bits(bits(x) - 1)


def prv(x):
    return from_bits(bits(x) - 1) if x > 0.0 else from_bits(bits(x) + 1)


def around(x):
    """x and its two neighbours, those that are positive and finite."""
    return [y for y in (prv(x), x, nxt(x)) if 0.0 < y < INF]


def weber_fechner_grid(r):
    g = [(x, y, z) for x in EDGES for y in EDGES for z in EDGES]
    g += [(100.0, 100.0, 1.0), (200.0, 100.0, 1.0), (0.0, 100.0, 1.0), (100.0, 0.0, 1.0),
          (1e300, 1e-300, 1.0), (1e-300, 1e300, 1.0)]
    # The normal-ratio test, ratio >= MIN_POSITIVE: s / r at MIN_POSITIVE and a ulp either side, through exact and
    # inexact divisions, and the overflow edge, s / r at MAX and past it.
    refs = [pow2(j) for j in (0, 1, 3, -3, 52, 100, 1000, -50, -1000)] + [3.0, 0.1, 10.0, 1e-300, 1e300, 7.0 * pow2(-40)]
    for ref in refs:
        for st in around(MIN_POSITIVE * ref):
            g += [(st, ref, 1.0), (st, ref, -2.5)]
    for ref in [1.0, prv(1.0), nxt(1.0), 0.5, 0.25, 2.0, 1e-300, MIN_POSITIVE, TINY, 0.3]:
        top = MAXF * ref if ref <= 1.0 else MAXF
        for st in around(top) + [MAXF, prv(MAXF)]:
            g += [(st, ref, 1.0), (st, ref, 0.001)]
    # A subnormal ratio far below MIN_POSITIVE, where ln(ratio) would lose bits: the difference of logs takes over.
    for st in [3e-308, 1e-300, 1e-200, TINY, SUB_MAX]:
        for ref in [2.0, 1e10, 1e100, 1e300, MAXF]:
            g.append((st, ref, 1.0))
    for _ in range(300):
        g.append((r.log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0), r.signed_log_uniform(-3.0, 3.0)))
    for _ in range(100):        # k large enough that k · ln(ratio) overflows: ComputationError
        g.append((r.log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0), r.signed_log_uniform(300.0, 308.0)))
    for _ in range(100):        # stimuli of an experiment's range
        g.append((r.log_uniform(-2.0, 6.0), r.log_uniform(-2.0, 6.0), r.uniform(0.1, 30.0)))
    return g


def weber_fraction_grid(r):
    g = [(x, y) for x in EDGES for y in EDGES]
    g += [(10.0, 100.0), (-1.0, 100.0)]
    g += [(MAXF, y) for y in around(1.0) + [0.5, TINY]] + [(TINY, y) for y in [2.0, 3.0, MAXF, 0.5]]
    for _ in range(300):
        g.append((r.log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0)))
    for _ in range(100):
        g.append((r.uniform(0.0, 50.0), r.uniform(1.0, 1000.0)))
    return g


def stevens_grid(r, exponents):
    g = [(x, y, z) for x in EDGES for y in EDGES for z in EDGES]
    g += [(100.0, 1.0, 0.33), (200.0, 1.0, 0.33), (50.0, 2.0, 1.0), (0.0, 1.0, -0.5), (1.0, 1.0, 0.0),
          (1e100, 1.0, 3.5)]
    stim = [0.0, -0.0, TINY, 0.5, 1.0, 2.0, 10.0, 1e100, MAXF]
    exps = [TINY, 1e-300, 0.33, 0.5, 1.0, 2.0, 3.0, 3.5, 1.45, 1.6, 0.67, 0.95, 10000000000.0, MAXF]
    for x in stim:
        for n in exps:
            for k in (1.0, -1.0, 0.0, 2.5):
                g.append((x, k, n))
    for n in exponents:
        for x in (1.0, 2.0, 100.0, 1000.0, 0.01, 1e-5):
            g.append((x, 1.0, n))
    for _ in range(300):
        g.append((r.log_uniform(-50.0, 50.0), r.signed_log_uniform(-5.0, 5.0), r.uniform(0.1, 4.0)))
    for _ in range(100):        # overflow: ComputationError
        g.append((r.log_uniform(50.0, 308.0), r.signed_log_uniform(-5.0, 300.0), r.uniform(1.0, 10.0)))
    return g


def fitts_grid(r, shannon):
    g = [(x, y) for x in EDGES for y in EDGES]
    g += [(256.0, 4.0), (10.0, 10.0), (0.0, 4.0), (256.0, 0.0), (-1.0, 4.0), (10.0, 0.0)]
    if shannon:
        # d / w + 1.0 at the rounding of 1 + 2^-53 (a tie, to 1.0) and around it: log2 of 1.0 or of its successor.
        for d in around(pow2(-53)) + around(pow2(-52)) + [3.0 * pow2(-54), TINY, MIN_POSITIVE, pow2(53), pow2(53) - 1.0,
                                                          pow2(54), prv(MAXF)]:
            g += [(d, 1.0), (d, 4.0)]
    else:
        # 2 · d at overflow, and (2 · d) / w at underflow (to 0, so log2 gives −∞).
        for d in around(MAXF / 2.0) + [MAXF]:
            g += [(d, 1.0), (d, 2.0), (d, 4.0)]
        for d in (TINY, 2.0 * TINY, 3.0 * TINY, SUB_MAX):
            g += [(d, 4.0), (d, 2.0), (d, 3.0), (d, 1e300)]
    for _ in range(300):
        g.append((r.log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0)))
    for _ in range(300):        # a pointing study's range: distances and widths in pixels or millimetres
        g.append((r.log_uniform(-1.0, 4.0), r.log_uniform(-1.0, 3.0)))
    return g


def fitts_full_grid(r, shannon):
    g = [(d, w, 0.1, 0.05) for d, w in [(x, y) for x in EDGES for y in EDGES]]
    held = [(256.0, 4.0), (10.0, 10.0), (MAXF, TINY), (TINY, MAXF), (0.0, 4.0), (5.0, 10.0)]
    g += [(d, w, a, b) for d, w in held for a in EDGES for b in EDGES]
    g += [(256.0, 4.0, 0.1, 0.05)]
    for _ in range(300):
        g.append((r.log_uniform(-1.0, 4.0), r.log_uniform(-1.0, 3.0), r.signed_log_uniform(-3.0, 1.0),
                  r.signed_log_uniform(-3.0, 1.0)))
    for _ in range(100):
        g.append((r.log_uniform(-310.0, 308.0), r.log_uniform(-310.0, 308.0), r.signed_log_uniform(-300.0, 300.0),
                  r.signed_log_uniform(-300.0, 300.0)))
    return g


def hicks_grid(r):
    g = [(c, b) for c in CHOICES for b in EDGES]
    g += [(8, 1.0), (1, 1.0), (0, 1.0)]
    for _ in range(300):
        c = r.int(1, 1 << 20) if r.next_u64() & 3 else r.word()
        g.append((c, r.signed_log_uniform(-3.0, 1.0)))
    for _ in range(100):
        g.append((r.int(1, 64), r.signed_log_uniform(300.0, 308.0)))
    return g


def hicks_full_grid(r):
    g = [(c, a, b) for c in CHOICES for a in EDGES for b in EDGES]
    g += [(8, 0.2, 0.1), (4, 0.0, 1.0)]
    for _ in range(300):
        c = r.int(1, 1 << 20) if r.next_u64() & 3 else r.word()
        g.append((c, r.signed_log_uniform(-3.0, 1.0), r.signed_log_uniform(-3.0, 1.0)))
    return g


def enum_docs(names):
    """StevensExponent documents: each name in both of serde's unit-variant forms, then the malformed and the near."""
    out = []
    for n in names:
        b = n.encode()
        out += [b'"' + b + b'"', b' "' + b + b'"\n', b'{"' + b + b'":null}', b'{ "' + b + b'" : null }',
                b'"' + b.lower() + b'"', b'"' + b.upper() + b'"', b'{"' + b + b'":1}', b'{"' + b + b'":{}}',
                b'"' + b + b'" x', b'"' + b[:-1] + b'"', b'"' + b + b'\\u0000"', b'["' + b + b'"]',
                b'"' + b"".join(b"\\u%04x" % c for c in b) + b'"', b'"' + b + b'\xff"', b'"' + b,
                b'{"' + b + b'":null', b'{"' + b + b'":null,"' + b + b'":null}']
    out += [b'0', b'5', b'6', b'-1', b'null', b'true', b'""', b'{}', b'[]', b'"Nope"', b'{"Nope":null}', b'"\\ud800"',
            b'{"\\ud800":null}', b'"Brightness"\x00', b'{"Brightness":nul}', b'{"Brightness":null,}', b'',
            b'{"Brightness":null} ', b'{"Brightness" null}']
    return out


# ── the module ──

def emit():
    m = Module(MOD)
    names = rustsrc.enum_variants(ROOT, MOD, "StevensExponent")
    values = rustsrc.method_table(ROOT, MOD, "StevensExponent", "value")
    R.UNIT_ENUMS["StevensExponent"] = list(names)

    def rows(fn, cls, model, grid, tokens):
        seen = set()
        for args in grid:
            ins = tokens(args)
            key = tuple(ins)
            if key in seen:
                continue
            seen.add(key)
            try:
                outs = [f(model(*args))]
            except Refusal as r:
                outs = [err(r.variant)]
            note = ROW8 if fn.startswith("psychophysics::hicks") and args[0] >= 1 << 63 else None
            m.row(fn, cls, ins, outs, note)

    def fl(args):
        return [f(x) for x in args]

    def ch(args):
        return [i(args[0])] + [f(x) for x in args[1:]]

    r = Rng(0x9C1F_0001)
    rows("psychophysics::weber_fechner", "C", weber_fechner, weber_fechner_grid(r), fl)
    rows("psychophysics::weber_fraction", "B", weber_fraction, weber_fraction_grid(r), fl)
    rows("psychophysics::stevens_power_law", "C", stevens_power_law, stevens_grid(r, [values[n] for n in names]), fl)
    for n in names:
        m.row("psychophysics::StevensExponent::value", "A", [e("StevensExponent", n)], [f(values[n])])
    rows("psychophysics::fitts_law", "C", fitts_law, fitts_grid(r, False), fl)
    rows("psychophysics::fitts_law_shannon", "C", fitts_law_shannon, fitts_grid(r, True), fl)
    rows("psychophysics::fitts_law_full", "C", fitts_law_full, fitts_full_grid(r, False), fl)
    rows("psychophysics::fitts_law_shannon_full", "C", fitts_law_shannon_full, fitts_full_grid(r, True), fl)
    rows("psychophysics::hicks_law", "C", hicks_law, hicks_grid(r), ch)
    rows("psychophysics::hicks_law_full", "C", hicks_law_full, hicks_full_grid(r), ch)
    for n in names:
        m.row("psychophysics::StevensExponent::to_json", "A", [e("StevensExponent", n)], [s('"%s"' % n)])
    for doc in enum_docs(names):
        toks, bayan = R.serde_read("StevensExponent", doc)
        outs = [err("Deserialize") if t[0] == "E" else e(t[1], t[2]) for t in toks]
        note = None if bayan is None else "ADR 0002 row 16: bayan refuses the document (%s)" % bayan
        m.row("psychophysics::StevensExponent::from_json", "A", [s(doc)], outs, note)
    return m


def sources():
    return [("src/psychophysics_data.cyr", datafile.source(MOD, ENUMS))]
