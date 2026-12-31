"""The second reading (port plan §3.2): re-derives every golden row from rust-old/src and MPFR, independently of gen.py's
emitters, and fails on any difference.

    python3 -I -B scripts/golden/validate.py .

Written apart from gen.py on purpose, with other methods wherever there is a choice:
- constants: a token scanner that tracks braces to find each `const` and the fn around it (gen.py's rustsrc.py reads
  line by line with regular expressions);
- exact operations (f64 `+`, `x · x`, sums, `usize as f64`, f32 `+` / `-`): exact rational arithmetic rounded by this
  file's own round-to-nearest-even, with IEEE's signed-zero and special-value rules written out (gen.py uses the
  hardware's float operations and struct packing);
- sqrt: a result is checked by bracketing, (r − ½ulp)² < x < (r + ½ulp)², in exact arithmetic, never recomputed;
- Rust's max / min / clamp from their documented definitions, on the bit patterns;
- class C: MPFR through mpfr_ref.py's binding, the one shared piece (a mechanical call);
- science modules (psychophysics, learning, …): each fn transcribed by hand from rust-old/src in its operation order,
  every `+ − × ÷` in exact rational arithmetic rounded once, with IEEE's special values written out on the bit
  patterns; a fieldless enum's variants and `match self` table read with the token scanner (unit_enum_from_source),
  its rows checked by UnitEnumRows, serde_json's verdicts from SerdeModel. learning's `math::powi(x, n)` is the
  correctly rounded pow(x, n) (port plan D5), its exponent `repetition − 1` saturated to i32::MAX as 1.1.0 converts it.
  decision's comparisons are IEEE 754's on the bit patterns (order_key), its consts come from the token scanner, and
  expected_utility's `1.0 + 1e-9` is read from the source and added in binary64. irt's sqrt is a candidate from the
  integer square root, proved by the bracketing above; its `1e-15`, its pub fns and ItemParameters' fields are read
  with the token scanner; the struct's serde_json text is proved field by field (check_float_text), its documents read
  by SerdeModel.struct (serde derive's map and sequence forms). bridge's usizes are the rows' u64s (`as f64` rounded
  once, `saturating_add` capped at 2^64 − 1), its sqrt irt's, its literals (correlation_effect_size's bound and
  thresholds, eta squared's `1e-15`) and EffectSize's variants read with the token scanner; correlation_to_determination
  (#[deprecated] in 1.1.0) is not carried. cognition's usizes likewise, its f32 load the f64 it widens to;
  attention_bottleneck's stable sort is modelled by counting each index's place (the greater saliences, then the equal
  ones before it), not by sorting; WorkingMemory's and DualProcess' fields and `impl Default` literals are read with
  the token scanner, their texts proved by struct_json_fails (an f32 by f32's shortest digits), their documents read
  by SerdeModel.struct. memory's base_level_activation takes both of 1.1.0's paths as written: the direct sum from +0.0
  under its `MIN_POSITIVE` guard, else the log-space fold (f64::max, accumulator first) and the −0.0-seeded sum through
  finite_result; ProcessingLevel's table, ChunkHistory's Vec<f64> field, the guard's constant and partial_matching's
  similarity bounds are read with the token scanner, ChunkHistory's text proved element by element. attention's fns
  are matched against rust-old/src token by token (each signature, the validator calls that open its body in their
  order, every statement modelled) and CueValidity's and SearchType's variants read likewise; its usizes are the rows'
  u64s, attentional_blink's `math::powi(x, 2)` the correctly rounded pow(x, 2) and its `.max(0.0)` rust_maxmin_safe
  (a −0.0 accuracy gives +0.0). bayesian's fns, its private helpers too, are matched against rust-old/src token by
  token, each whole from signature to closing brace (base_rate_neglect's `0.5` read there); sequential_update takes both
  of 1.1.0's paths as written, the odds product while `ratio.is_normal() && odds.is_normal()`, else the log-odds sum
  from the first pair, and every output is compared bit for bit, NaN's and zeros' signs included. perception's fns,
  probit too, are matched likewise, AS241's 48 coefficients and probit's literals read there and each rounded once from
  its exact decimal; probit's Horner folds round each product and each sum (no fused multiply-add), its ln is MPFR's,
  its sqrt irt's, and the rows must reach the closest arguments either side of `|q| <= 0.425` and of `r <= 5.0`, below
  ½ and above ½; SignalDetection's text and documents are checked as irt's struct's, GestaltPrinciple's rows by
  UnitEnumRows. psychometrics' fns, its private helpers too, are matched likewise, is_zero_variance's `4.0`, the
  T-score's `50.0` and `10.0`, likert's and Spearman-Brown's `2.0`, score_dimension's f32 `1.0` and profile_similarity's
  `1e-15` read there; score_dimension's `max_score + 1.0 - score` is binary32 arithmetic, each operation rounded once by
  round_rational's F32 (overflow to ±∞ included); the zero-variance tests are 1.1.0's own (the totals' sample variance,
  each half's bare Σd², against (4ε · max|x|)²) and the rows must reach both sides of each within a factor of 2; an
  `&[Vec<f32>]` row is a k × n matrix (a ragged one is a corpus defect, ADR 0002 row 6); ItemResponse's f32 and
  BigFiveProfile's f64 texts and documents are checked as cognition's structs', BigFiveDimension's rows by UnitEnumRows.
  emotion's fns are matched likewise, error.rs's validate_finite / validate_positive and math.rs's sqrt and
  `atan2(y, x)` shims too, the twelve canonical-affect magnitudes and appraise's four weights read there; Affect::angle
  is MPFR's atan2 of (arousal, valence), classify_emotion the first strict minimum of the six distances from f64::MAX,
  and its rows must reach both sides of every boundary of the canonical positions' Voronoi diagram (computed in exact
  arithmetic from the literals read: 10 adjacent pairs, 5 vertices), within 2^-50 in squared distance, and an f64 tie
  on each; Affect's and AppraisalDimensions' texts and documents are checked as cognition's structs', BasicEmotion's
  and RegulationStrategy's rows by UnitEnumRows; the `bhava: <call>; ` notes must name the fn the row calls.
  stress's fns are matched likewise, error.rs's validate_non_negative and finite_result and math.rs's exp and powi
  shims too, every float literal of their arithmetic read there (stress_intensity's five threat levels arm by arm,
  coping_effectiveness' nine fit literals), each fn's validator order parsed from its transcription; `math::powi(x, 2)`
  is x · x rounded once, checked on every row against MPFR's pow(x, 2), and `math::exp` MPFR's exp; the rows must
  reach both sides of every clamp that can move a value, both ends of coping_effectiveness' range check (±0.0
  included), both sides of the problem-/emotion-focused crossover (computed exactly from the literals read) and the
  tie on it, the floor's NaN, ±0.0 and ±inf cases, and the exp argument's underflow and overflow; the clamps that
  cannot move a value (coping_effectiveness', burnout_risk's) and resource_depletion's finite_result, which cannot
  fire, are asserted so on every row; SecondaryAppraisal's text and documents are checked as cognition's structs',
  PrimaryAppraisal's and CopingStrategy's rows by UnitEnumRows.
  motivation's fns are matched likewise, error.rs's validate_finite / validate_non_negative / validate_unit too, every
  float literal read there (the divisors, predict_motivation's five cut-offs arm by arm, the RAI weights, the range
  bounds, the flow thresholds, goal_gradient's ε); each fn's checks, validator calls and `contains` tests alike, are
  parsed in text order from its transcription; nothing calls finite_result, so overflow is Ok(±inf) or Ok(NaN). The
  rows must reach every refusal and every pair of checks whose order the text fixes, both ends of each range (±0.0
  included, progress one ulp below 1), every weak order of most_deprived's three needs with each NaN placement and the
  ±0.0 ties, the reachable means either side of each cut-off (computed: a mean of exactly 0.8 cannot occur in binary64),
  each flow threshold at and one ulp below it and NaN, the signed zeros and overflows of the sums, and the summation
  orders a mis-port could change; BasicNeeds' and TaskValue's texts and documents are checked as cognition's structs',
  NeedType's, MotivationType's and FlowChannel's rows by UnitEnumRows.
  social's fns are matched likewise, the private validate_impact_exponent too, error.rs's validators and finite_result
  and math.rs's exp and powf shims, every float literal read there (the range bounds, the exponent's bound,
  social_impact's `Ok(0.0)`, kelley_attribution's three thresholds, fundamental_attribution_error's `1.0`s, the
  comparison's consistency bounds and its three weights arm by arm, the validators' `0.0`s); each fn's checks, the
  helper's expanded in place, parsed in text order from its transcription and compared with a reading by eye;
  `math::exp` and `math::powf` MPFR's, `usize as f64` usize_as_f64 (the ADR 0002 row 8 notes exactly on the usizes at
  or past 2^63). The rows must reach every refusal and check-order pair, both ends of each range (±0.0 included) and
  of the exponent's (0, 1], num_sources 0 (Ok, the literal, after both validators) against num_targets 0 (refused),
  the usizes 2^53, 2^53 + 1, 2^63 − 1, 2^63 and 2^64 − 1 with a truncating conversion told apart, exp's exact 1,
  rounding to 1, underflow and the overflowing exponent, powf's exact and inexact values and its difference from
  exp(t · ln N), finite_result firing and not, kelley_attribution's 27 classes of the three fields (below, at or
  above 0.5, NaN) and each threshold at and one ulp below, the comparison's direction at equal abilities, every pair
  of signed zeros, one ulp either side and overflowing differences (InvalidParameter against the direction,
  ComputationError along it), and the associations a mis-port could change; CovariationInfo's text and documents are
  checked as cognition's structs', AttributionType's and ComparisonDirection's rows by UnitEnumRows, and the
  `bhava: attribution_type; ` notes must sit on kelley_attribution rows whose scores lie in [0, 1].
  development.rs is matched whole, token for token (the `use` line, both enums' derives and variants, each impl's
  typical_age_range `match self` and from_age's guard and `if age < t` chain, nothing else), its 36 float literals
  read there and each rounded once from its exact decimal; from_age's `age < 0.0 || !age.is_finite()` is IEEE 754's
  comparison on the bit patterns (−0.0 accepted, NaN refused by is_finite) and the trace names the test that fired;
  the ranges' documented shape (non-empty, half-open, contiguous, starting at the guard, each threshold its stage's
  end) is checked on the values and any mismatch reported. The rows must reach every result, every literal value at,
  one ulp below and one ulp above it (0.0's ±2^-1074; the last range's nominal end too), −0.0, a negative normal,
  −f64::MAX, ±inf and NaN with the test that refuses each, f64::MAX and an age past 2^53 in the open last stage,
  1.1.0's own test calls, and each variant's range row once; PiagetStage's and EriksonStage's JSON rows by
  UnitEnumRows.
- the example: docs/examples/basic.expected, the stdout of rust-old/examples/basic.rs, re-derived from the example's
  text by a scanner of its own (lex drops a string's text) and compared byte for byte. The file must be `fn main()`
  alone and each statement a `let` of one bodh call on literal arguments, with or without `.unwrap()`, or a
  `println!` of one format string with inline captures; anything else fails. A call's value is the one golden row of
  its fn whose inputs are its literals (a float literal's exact decimal rounded once, an integer an `i:`), never an
  Err; without `.unwrap()` the fn's rows must show an Option (some None, no Err). `{x:.P}` is the double's exact
  binary value rounded half to even in rationals (never Python's float formatting), `-` on the sign bit; `{x:?}` an
  Option's or a unit variant's derived Debug.

Every module's rows are also checked for format: header, row count, classes, and the class each fn must have."""
import decimal
import itertools
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mpfr_ref  # noqa: E402

MODULES = ["constants", "math", "error", "json", "psychophysics", "learning", "decision", "irt", "bridge",
           "cognition", "memory", "attention", "bayesian", "perception", "psychometrics", "emotion", "stress",
           "motivation", "social", "development"]
U64 = (1 << 64) - 1

# ── tokens ──


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def from_bits(w):
    return struct.unpack("<d", struct.pack("<Q", w & U64))[0]


def same(a, b):
    """Class A on floats: identical bits, or both NaN."""
    return (a != a and b != b) or bits(a) == bits(b)


def parse_token(t):
    if t.startswith("f:"):
        if len(t) != 18:
            raise ValueError(f"bad f64 token {t!r}")
        return from_bits(int(t[2:], 16))
    if t.startswith("i:"):
        return int(t[2:])
    if t.startswith("v:"):
        return ("v", int(t[2:]))
    if t[:2] in ("s:", "e:", "E:", "n:"):
        return t
    raise ValueError(f"bad token {t!r}")


def parse_list(field):
    return [] if field == "-" else [parse_token(t) for t in field.split(" ")]


def read_corpus(path, module, notes=None):
    """The rows (line, fn, class, inputs, outputs); `notes`, a dict, gets each line's note."""
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines[-1] != "":
        raise ValueError("no final newline")
    lines = lines[:-1]
    want_head = f"# bodh golden corpus, format 1: {module}"
    if lines[0] != want_head:
        raise ValueError(f"line 1 is not {want_head!r}")
    if not lines[4].startswith("# rows: "):
        raise ValueError("line 5 is not the row count")
    body = lines[5:]
    if int(lines[4][len("# rows: "):]) != len(body):
        raise ValueError("the row count does not match the rows")
    rows = []
    for k, line in enumerate(body, start=6):
        parts = line.split("\t")
        if len(parts) != 5:
            raise ValueError(f"line {k}: {len(parts)} fields")
        fn, cls, ins, outs, note = parts
        if cls not in ("A", "B", "C", "R"):
            raise ValueError(f"line {k}: class {cls!r}")
        if notes is not None:
            notes[k] = note
        rows.append((k, fn, cls, parse_list(ins), parse_list(outs)))
    return rows


# ── exact rounding ──

F64 = (53, -1022, 1023)
F32 = (24, -126, 127)


def round_rational(q, fmt):
    """q (a nonzero Fraction) rounded to the binary format (precision, emin, emax), to nearest, ties to even, with
    gradual underflow and overflow to ±∞. Returns a float (binary32 values are binary64-representable exactly)."""
    prec, emin, emax = fmt
    neg = q < 0
    a = -q if neg else q
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    quantum = max(e, emin) - (prec - 1)
    scaled = a / Fraction(2) ** quantum
    n = scaled.numerator // scaled.denominator
    rem = scaled - n
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n % 2 == 1):
        n += 1
    value = Fraction(n) * Fraction(2) ** quantum
    if value >= Fraction(2) ** (emax + 1):
        r = math.inf
    else:
        r = float(value)
    return -r if neg else r


def ieee_add(a, b, fmt):
    """a + b in the binary format, IEEE 754: NaN in, NaN out; ∞ − ∞ is NaN; an exact zero is −0 only when both
    operands are −0 (round to nearest)."""
    if a != a or b != b:
        return math.nan
    if math.isinf(a) or math.isinf(b):
        if math.isinf(a) and math.isinf(b) and (a > 0) != (b > 0):
            return math.nan
        return a if math.isinf(a) else b
    q = Fraction(a) + Fraction(b)
    if q == 0:
        both_neg = math.copysign(1.0, a) < 0 and math.copysign(1.0, b) < 0
        return -0.0 if both_neg else 0.0
    return round_rational(q, fmt)


def ieee_square(x):
    if x != x:
        return math.nan
    if math.isinf(x):
        return math.inf
    if x == 0.0:
        return 0.0
    return round_rational(Fraction(x) ** 2, F64)


def sqrt_is_correct(x, r):
    """Whether r is IEEE sqrt(x): the specials by rule, a finite positive result by bracketing."""
    if x != x or x < 0.0:
        return r != r
    if x == 0.0 or math.isinf(x):
        return bits(r) == bits(x)
    if not (r > 0.0 and math.isfinite(r)):
        return False
    lo, hi = from_bits(bits(r) - 1), from_bits(bits(r) + 1)
    below, above = (Fraction(r) + Fraction(lo)) / 2, (Fraction(r) + Fraction(hi)) / 2
    fx = Fraction(x)
    # Inside the rounding interval; a sqrt of a double is never exactly at a midpoint.
    return below * below < fx < above * above


# ── Rust's semantics, from their documented definitions, on bit patterns ──


def is_nan_b(w):
    return (w >> 52) & 0x7FF == 0x7FF and w & ((1 << 52) - 1) != 0


def is_finite_b(w):
    return (w >> 52) & 0x7FF != 0x7FF


def is_normal_b(w):
    ex = (w >> 52) & 0x7FF
    return ex not in (0, 0x7FF)


def rust_maxmin(want_max, x, y):
    """`f64::max` / `min` (maxNum / minNum): NaN yields the other operand; two equal operands (±0 and ∓0 included)
    yield the second, the rule the siblings measured and the port follows; else the larger (smaller)."""
    if x != x:
        return y
    if y != y:
        return x
    if x == y:
        return y
    if want_max:
        return y if Fraction(y) > Fraction(x) or math.isinf(y) and y > 0 or math.isinf(x) and x < 0 else x
    return y if Fraction(y) < Fraction(x) or math.isinf(y) and y < 0 or math.isinf(x) and x > 0 else x


def rust_maxmin_safe(want_max, x, y):
    if math.isinf(x) or math.isinf(y):
        if x != x:
            return y
        if y != y:
            return x
        if x == y:
            return y
        bigger = x if x > y else y
        smaller = y if x > y else x
        return bigger if want_max else smaller
    return rust_maxmin(want_max, x, y)


def rust_clamp(x, lo, hi):
    """`f64::clamp`: `assert!(min <= max); let mut x = self; if x < min { x = min; } if x > max { x = max; } x`."""
    assert lo <= hi
    if x < lo:
        x = lo
    if x > hi:
        x = hi
    return x


def rust_sum(xs):
    acc = -0.0
    for x in xs:
        acc = ieee_add(acc, x, F64)
    return acc


def usize_as_f64(n):
    n &= U64
    return 0.0 if n == 0 else round_rational(Fraction(n), F64)


def f32_value_ok(x):
    """x is exactly a binary32 value (an f32 widened)."""
    if x != x or math.isinf(x) or x == 0.0:
        return True
    return round_rational(Fraction(x), F32) == x


# ── constants: a token scanner with brace tracking ──

STD = {("f64", "EPSILON"): sys.float_info.epsilon, ("f64", "MIN_POSITIVE"): sys.float_info.min,
       ("f64", "MAX"): sys.float_info.max, ("f64", "INFINITY"): math.inf, ("f64", "NEG_INFINITY"): -math.inf,
       ("f64", "NAN"): math.nan, ("consts", "PI"): math.pi, ("consts", "E"): math.e,
       ("consts", "SQRT_2"): math.sqrt(2.0), ("consts", "FRAC_PI_2"): math.pi / 2,
       ("consts", "FRAC_PI_4"): math.pi / 4, ("consts", "LN_2"): math.log(2.0)}


def lex(text):
    """Rust tokens: identifiers, numbers (with `_` and exponents), and punctuation; comments, strings and chars
    skipped."""
    toks, k, n = [], 0, len(text)
    while k < n:
        c = text[k]
        if c.isspace():
            k += 1
        elif text.startswith("//", k):
            k = text.find("\n", k)
            k = n if k < 0 else k
        elif text.startswith("/*", k):
            k = text.index("*/", k) + 2
        elif c == '"':
            k += 1
            while text[k] != '"':
                k += 2 if text[k] == "\\" else 1
            k += 1
            toks.append(("str", ""))
        elif c == "'" and (text[k + 2:k + 3] == "'" or text[k + 1] == "\\"):
            k = text.index("'", k + 2) + 1
            toks.append(("str", ""))
        elif c.isalpha() or c == "_":
            j = k
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            toks.append(("id", text[k:j]))
            k = j
        elif c.isdigit():
            j = k
            while j < n and (text[j].isalnum() or text[j] in "_." or (text[j] in "+-" and text[j - 1] in "eE")):
                if text[j] == "." and not (j + 1 < n and text[j + 1].isdigit()):
                    break
                j += 1
            toks.append(("num", text[k:j]))
            k = j
        elif text.startswith("::", k):
            toks.append(("p", "::"))
            k += 2
        else:
            toks.append(("p", c))
            k += 1
    return toks


def num_value(t, as_float):
    t = t.replace("_", "")
    for suf in ("f64", "usize", "u64", "u32", "i64", "i32"):
        if t.endswith(suf):
            t = t[: -len(suf)]
            break
    return float(t) if as_float else int(t)


def scan_constants(module, text):
    if "\n#[cfg(test)]\nmod tests" in text:
        text = text[: text.index("\n#[cfg(test)]\nmod tests")]
    toks = lex(text)
    out, std_seen = {}, set()
    depth = 0
    fn_stack = []          # (fn name, depth at which its body opened)
    pending_fn = None
    k = 0
    while k < len(toks):
        kind, val = toks[k]
        if kind == "id" and val == "fn" and toks[k + 1][0] == "id":
            pending_fn = toks[k + 1][1]
        elif kind == "p" and val == "{":
            depth += 1
            if pending_fn is not None:
                fn_stack.append((pending_fn, depth))
                pending_fn = None
        elif kind == "p" and val == "}":
            if fn_stack and fn_stack[-1][1] == depth:
                fn_stack.pop()
            depth -= 1
        elif kind == "p" and val == ";":
            pending_fn = None   # a fn declaration without a body (trait item)
        elif kind == "id" and val == "const" and toks[k + 1][0] == "id" and toks[k + 2] == ("p", ":"):
            name = toks[k + 1][1]
            scope = fn_stack[-1][0] if fn_stack else None
            base = f"{module}::{scope}" if scope else module
            j = k + 3
            if toks[j] == ("p", "["):
                # [f64; N] = [ v, v, ... ];
                count = int(toks[j + 3][1])
                j += 5   # past `[ f64 ; N ]`
                assert toks[j] == ("p", "="), toks[j]
                j += 2   # past `= [`
                vals = []
                while toks[j] != ("p", "]"):
                    if toks[j][0] == "num":
                        vals.append(num_value(toks[j][1], True))
                    j += 1
                assert len(vals) == count, (base, name, len(vals), count)
                for idx, x in enumerate(vals):
                    out[f"{base}::{name}[{idx}]"] = x
            else:
                ty = toks[j][1]
                assert toks[j + 1] == ("p", "=") and toks[j + 2][0] == "num", (base, name, toks[j:j + 3])
                out[f"{base}::{name}"] = num_value(toks[j + 2][1], ty == "f64")
            k = j
        elif kind == "id" and k + 2 < len(toks) and toks[k + 1] == ("p", "::") and toks[k + 2][0] == "id":
            key = (val, toks[k + 2][1])
            if key in STD:
                std_seen.add(key)
        k += 1
    return out, std_seen


def independent_constants(root):
    out, std = {}, set()
    for p in sorted((root / "rust-old" / "src").glob("*.rs")):
        consts, seen = scan_constants(p.stem, p.read_text(encoding="utf-8"))
        out.update(consts)
        std |= seen
    for (head, name), val in STD.items():
        if (head, name) in std:
            out[f"f64::{name}" if head == "f64" else f"f64::consts::{name}"] = val
    return out


def check_constants(root, rows):
    fails = []
    ours = independent_constants(root)
    theirs = {}
    for k, fn, cls, ins, outs in rows:
        if fn != "const" or cls != "A" or len(ins) != 1 or len(outs) != 1 or not str(ins[0]).startswith("s:"):
            fails.append(f"line {k}: malformed constants row")
            continue
        from urllib.parse import unquote
        theirs[unquote(ins[0][2:])] = outs[0]
    for path in sorted(set(ours) ^ set(theirs)):
        fails.append(f"{path}: {'rust-old/src only' if path in ours else 'constants.tsv only'}")
    for path in sorted(set(ours) & set(theirs)):
        a, b = ours[path], theirs[path]
        ok = same(float(a), b) if isinstance(b, float) else (isinstance(a, int) and a == b)
        if not ok:
            fails.append(f"{path}: {a!r} in rust-old/src, {b!r} in constants.tsv")
    return len(ours), fails


# ── math ──

CLASS_OF = {"f64::exp": "C", "f64::exp_m1": "C", "f64::ln": "C", "f64::ln_1p": "C", "f64::log2": "C", "f64::powf": "C",
            "f64::tanh": "C", "f64::atan2": "C", "f64::powi": "C", "f64::powi2": "B", "f64::sqrt": "A",
            "f64::abs": "A", "f64::max": "A", "f64::min": "A", "f64::clamp": "A", "math::clamp01": "A",
            "f64::is_finite": "A", "f64::is_nan": "A", "f64::is_normal": "A", "f64::sum": "A", "usize::as_f64": "A",
            "usize::saturating_add": "A", "f32::add": "A", "f32::sub": "A"}
MPFR_UNARY = {"f64::exp": "exp", "f64::ln": "ln", "f64::ln_1p": "ln_1p", "f64::log2": "log2", "f64::tanh": "tanh"}
# f64::exp_m1 is −one_minus_exp(x), from a series or Python's decimal: MPFR's expm1 wrote the row.


def expected_math(fn, ins):
    """The value the row must hold, or a check function (for sqrt)."""
    if fn in MPFR_UNARY:
        return mpfr_ref.cr(MPFR_UNARY[fn], ins[0])
    if fn == "f64::exp_m1":
        return ins[0] if ins[0] == 0.0 else neg(one_minus_exp(ins[0]))
    if fn == "f64::powf":
        return mpfr_ref.cr2("powf", ins[0], ins[1])
    if fn == "f64::atan2":
        return mpfr_ref.cr2("atan2", ins[0], ins[1])
    if fn == "f64::powi":
        return mpfr_ref.cr2("powf", ins[0], float(ins[1]))
    if fn == "f64::powi2":
        return ieee_square(ins[0])
    if fn == "f64::abs":
        return from_bits(bits(ins[0]) & ~(1 << 63))
    if fn in ("f64::max", "f64::min"):
        return rust_maxmin_safe(fn == "f64::max", ins[0], ins[1])
    if fn == "f64::clamp":
        return rust_clamp(*ins)
    if fn == "math::clamp01":
        return rust_maxmin_safe(False, rust_maxmin_safe(True, ins[0], 0.0), 1.0)
    if fn == "f64::is_finite":
        return int(is_finite_b(bits(ins[0])))
    if fn == "f64::is_nan":
        return int(is_nan_b(bits(ins[0])))
    if fn == "f64::is_normal":
        return int(is_normal_b(bits(ins[0])))
    if fn == "f64::sum":
        n = ins[0][1]
        assert len(ins) == n + 1
        return rust_sum(ins[1:])
    if fn == "usize::as_f64":
        return usize_as_f64(ins[0])
    if fn == "usize::saturating_add":
        s = (ins[0] & U64) + (ins[1] & U64)
        s = min(s, U64)
        return s - (1 << 64) if s >= 1 << 63 else s
    if fn in ("f32::add", "f32::sub"):
        a, c = ins
        assert f32_value_ok(a) and f32_value_ok(c), "an f32 input that is no binary32 value"
        return ieee_add(a, c if fn == "f32::add" else -c, F32)
    raise KeyError(fn)


def check_math(rows):
    fails = []
    for k, fn, cls, ins, outs in rows:
        if fn not in CLASS_OF:
            fails.append(f"line {k}: unknown fn {fn}")
            continue
        if cls != CLASS_OF[fn]:
            fails.append(f"line {k}: {fn} is class {cls}, must be {CLASS_OF[fn]}")
        if len(outs) != 1:
            fails.append(f"line {k}: {fn} has {len(outs)} outputs")
            continue
        got = outs[0]
        if fn == "f64::sqrt":
            if not sqrt_is_correct(ins[0], got):
                fails.append(f"line {k}: sqrt({ins[0]!r}) = {got!r} is not correctly rounded")
            continue
        try:
            want = expected_math(fn, ins)
        except (AssertionError, KeyError, ValueError, IndexError) as exc:
            fails.append(f"line {k}: {fn}{tuple(ins)}: malformed row ({exc})")
            continue
        ok = same(want, got) if isinstance(want, float) else want == got
        if not ok:
            fails.append(f"line {k}: {fn}{tuple(ins)} = {got!r}, the model gives {want!r}")
    return fails


# ── error: BodhError's variants and the validators ──


def error_variants(root):
    """[(name, display prefix)] of BodhError, by a line-by-line state machine over src/error.rs (gen.py's emitter uses
    one regular expression over the enum block): a `#[error("…")]` line holds the next variant's format string, and
    the next line opening `Name(` is that variant."""
    lines = (root / "rust-old" / "src" / "error.rs").read_text(encoding="utf-8").split("\n")
    k = next(n for n, l in enumerate(lines) if l.strip() == "pub enum BodhError {")
    out, fmt = [], None
    for line in lines[k + 1:]:
        s = line.strip()
        if s == "}":
            break
        if s.startswith("#[error("):
            a = s.index('"') + 1
            j = a
            while s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            fmt = s[a:j]
        elif fmt is not None and "(" in s and s[0].isupper():
            name = s[: s.index("(")]
            assert fmt[-5:] == ": {0}", fmt
            out.append((name, fmt[:-5]))
            fmt = None
    return out


def check_error(root, rows):
    from urllib.parse import unquote
    fails = []
    vs = error_variants(root)
    names = dict(vs)
    want_class = {"error::variant", "error::display", "error::validate_finite", "error::validate_positive",
                  "error::validate_non_negative", "error::validate_unit", "error::finite_result"}
    seen_variant = {}
    for k, fn, cls, ins, outs in rows:
        if fn not in want_class or cls != "A":
            fails.append(f"line {k}: unexpected fn/class {fn} {cls}")
            continue
        if fn == "error::variant":
            seen_variant[ins[0]] = unquote(outs[0][2:])
            continue
        if fn == "error::display":
            name = unquote(ins[0][2:])
            if names.get(name) != unquote(outs[0][2:]):
                fails.append(f"line {k}: {name}'s Display is {names.get(name)!r} in rust-old, row says {outs[0]}")
            continue
        w = bits(ins[0])
        finite = (w >> 52) & 0x7FF != 0x7FF
        neg = w >> 63 == 1
        zero = w & 0x7FFFFFFFFFFFFFFF == 0
        if fn == "error::finite_result":
            want = [ins[0]] if finite else ["E:ComputationError"]
        else:
            ok = {"error::validate_finite": finite,
                  "error::validate_positive": finite and not neg and not zero,
                  "error::validate_non_negative": finite and (not neg or zero),
                  "error::validate_unit": finite and (not neg or zero) and Fraction(ins[0]) <= 1}[fn]
            want = [] if ok else ["E:InvalidParameter"]
        same_out = len(want) == len(outs) and all(
            (same(a, b) if isinstance(a, float) and isinstance(b, float) else a == b) for a, b in zip(want, outs))
        if not same_out:
            fails.append(f"line {k}: {fn}({ins[0]!r}) gives {outs}, the model {want}")
    if [seen_variant.get(n) for n in range(1, len(vs) + 1)] != [n for n, _ in vs] or len(seen_variant) != len(vs):
        fails.append(f"error::variant rows {seen_variant} differ from rust-old's order {[n for n, _ in vs]}")
    return fails


# ── json: serde_json's text, proved rather than recomputed ──

FIXED = {"f64": (-5, 15), "f32": (-6, 12)}


def reads_back(dec, x, kind):
    """Whether the decimal `dec` (a Decimal) rounds to x in the format: f64 by Python's correctly rounded parse, f32
    by this file's exact rounding of the decimal's rational value."""
    if kind == "f64":
        return bits(float(dec)) == bits(x)
    q = Fraction(dec)
    r = 0.0 if q == 0 else round_rational(q, F32)
    return bits(r) == bits(x)


def check_float_text(text, x, kind):
    """None if `text` is serde_json's (zmij 1.0.23's) text for x, else the reason. Proves, for a nonzero finite x:
    the text reads back to x; no decimal with one digit fewer does (if one did, the nearest such decimal below or above
    x would, and those are the two checked); among the decimals with its digit count, it is the closer of the two
    around x that read back, a tie to the even digit; and the layout is zmij's for its decimal exponent."""
    import decimal
    if x != x or math.isinf(x):
        return None if text == "null" else "a non-finite value must be null"
    neg = math.copysign(1.0, x) < 0
    if x == 0.0:
        return None if text == ("-0.0" if neg else "0.0") else "a zero is 0.0 or -0.0"
    if neg != text.startswith("-"):
        return "the sign"
    body = text[1:] if neg else text
    try:
        dec = decimal.Decimal(body)
    except decimal.InvalidOperation:
        return "not a number"
    sign_x = abs(x)
    if not reads_back(dec, sign_x, kind):
        return "does not read back"
    digits = dec.normalize().as_tuple().digits
    n = len(digits)
    exact = decimal.Decimal(sign_x)           # a binary float's exact value
    ctx = decimal.Context(prec=max(n - 1, 1), Emin=-9999, Emax=9999)
    if n > 1:
        for rnd in (decimal.ROUND_FLOOR, decimal.ROUND_CEILING):
            ctx.rounding = rnd
            if reads_back(ctx.plus(exact), sign_x, kind):
                return f"not the shortest: {ctx.plus(exact)} reads back with {n - 1} digits"
    ctx = decimal.Context(prec=n, Emin=-9999, Emax=9999)
    cands = []
    for rnd in (decimal.ROUND_FLOOR, decimal.ROUND_CEILING):
        ctx.rounding = rnd
        c = ctx.plus(exact)
        if reads_back(c, sign_x, kind):
            cands.append(c)
    if not cands:
        return "no n-digit neighbour reads back"
    best = min(cands, key=lambda c: (abs(c - exact), c.as_tuple().digits[-1] % 2))
    if best.normalize() != dec.normalize():
        return f"not the closest: {best} (ties to even)"
    ex = dec.adjusted()
    ds = "".join(str(d) for d in digits)
    lo, hi = FIXED[kind]
    if lo <= ex <= hi:
        want = format(dec.normalize(), "f")
        if "." not in want:
            want += ".0"
    else:
        want = ds[0] + ("." + ds[1:] if len(ds) > 1 else "") + "e" + ("+" if ex >= 0 else "-") + str(abs(ex))
    return None if body == want else f"the layout: {body!r}, zmij writes {want!r}"


# ── json reading: model 2 of serde_json's verdicts ──
# pramana 2.0.1's type-guided stream (its validate.py SerdeModel), with bodh's types: one pass that reads what the type
# asks for and skips the rest as serde_json's ignore_value does. Its numbers: an f64 by Python's correctly rounded
# float(), an f32 by this file's exact rounding of the decimal's rational value. gen.py's model 1
# (emit/serde_read.py) reads a tree in two passes and rounds its own way, so the two share no code.


class SerdeRefusal(Exception):
    pass


JSON_WS = b" \t\n\r"


class SerdeModel:
    """serde_json's from_slice for one document (`float_roundtrip`)."""

    def __init__(self, doc: bytes):
        self.b, self.i = doc, 0

    def peek(self):
        return self.b[self.i] if self.i < len(self.b) else None

    def ws(self):
        while self.i < len(self.b) and self.b[self.i] in JSON_WS:
            self.i += 1

    def expect(self, lit: bytes):
        if self.b[self.i:self.i + len(lit)] != lit:
            raise SerdeRefusal("expected " + lit.decode())
        self.i += len(lit)

    def end(self):
        self.ws()
        if self.i != len(self.b):
            raise SerdeRefusal("trailing characters")

    def number(self):
        """('u', int), ('i', int) or ('f', text) as serde_json's ParserNumber (a float kept as its text)."""
        text, neg, is_float = self.number_text()
        if not is_float:
            mag = int(text.lstrip("-"))
            if not neg and mag <= U64:
                return ("u", mag)
            if neg and mag == 0:
                return ("f", "-0.0")                 # parse_integer: -0 is the float -0.0
            if neg and mag <= 1 << 63:
                return ("i", -mag)
        return ("f", text)

    def number_text(self):
        """The strict number grammar alone (ignore_integer's too): (text, negative, has a fraction or exponent)."""
        st = self.i
        neg = self.peek() == 0x2D
        if neg:
            self.i += 1
        c = self.peek()
        if c == 0x30:
            self.i += 1
            if self.peek() is not None and 0x30 <= self.peek() <= 0x39:
                raise SerdeRefusal("leading zero")
        elif c is not None and 0x31 <= c <= 0x39:
            while self.peek() is not None and 0x30 <= self.peek() <= 0x39:
                self.i += 1
        else:
            raise SerdeRefusal("invalid number")
        is_float = False
        if self.peek() == 0x2E:
            is_float = True
            self.i += 1
            if not (self.peek() is not None and 0x30 <= self.peek() <= 0x39):
                raise SerdeRefusal("no digit after the point")
            while self.peek() is not None and 0x30 <= self.peek() <= 0x39:
                self.i += 1
        if self.peek() in (0x65, 0x45):
            is_float = True
            self.i += 1
            if self.peek() in (0x2B, 0x2D):
                self.i += 1
            if not (self.peek() is not None and 0x30 <= self.peek() <= 0x39):
                raise SerdeRefusal("no exponent digit")
            while self.peek() is not None and 0x30 <= self.peek() <= 0x39:
                self.i += 1
        return self.b[st:self.i].decode("ascii"), neg, is_float

    def string(self) -> bytes:
        """parse_str with validation: escapes decoded, surrogates paired, control bytes refused, UTF-8 checked."""
        if self.peek() != 0x22:
            raise SerdeRefusal("expected a string")
        self.i += 1
        out = bytearray()
        while True:
            c = self.peek()
            if c is None:
                raise SerdeRefusal("EOF in a string")
            self.i += 1
            if c == 0x22:
                break
            if c < 0x20:
                raise SerdeRefusal("control character in a string")
            if c != 0x5C:
                out.append(c)
                continue
            e = self.peek()
            if e is None:
                raise SerdeRefusal("EOF in an escape")
            self.i += 1
            simple = {0x22: 0x22, 0x5C: 0x5C, 0x2F: 0x2F, 0x62: 8, 0x66: 12, 0x6E: 10, 0x72: 13, 0x74: 9}
            if e in simple:
                out.append(simple[e])
                continue
            if e != 0x75:
                raise SerdeRefusal("invalid escape")
            cp = self.hex4()
            if 0xDC00 <= cp <= 0xDFFF:
                raise SerdeRefusal("lone trailing surrogate")
            if 0xD800 <= cp <= 0xDBFF:
                if self.b[self.i:self.i + 2] != b"\\u":
                    raise SerdeRefusal("lone leading surrogate")
                self.i += 2
                lo = self.hex4()
                if not 0xDC00 <= lo <= 0xDFFF:
                    raise SerdeRefusal("lone leading surrogate")
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
            out += chr(cp).encode("utf-8")
        try:
            out.decode("utf-8")
        except UnicodeDecodeError:
            raise SerdeRefusal("invalid UTF-8")
        return bytes(out)

    def ignore_str(self):
        """ignore_str, after the opening quote: control bytes and malformed escapes refuse; nothing else is checked."""
        while True:
            c = self.peek()
            if c is None:
                raise SerdeRefusal("EOF in a string")
            self.i += 1
            if c == 0x22:
                return
            if c < 0x20:
                raise SerdeRefusal("control character in a string")
            if c == 0x5C:
                e = self.peek()
                if e is None:
                    raise SerdeRefusal("EOF in an escape")
                self.i += 1
                if e == 0x75:
                    self.hex4()
                elif e not in b'"\\/bfnrt':
                    raise SerdeRefusal("invalid escape")

    def ignore_value(self):
        """ignore_value: any JSON value, checked for syntax only, nested without a depth limit."""
        self.ws()
        c = self.peek()
        if c == 0x6E:
            self.expect(b"null")
        elif c == 0x74:
            self.expect(b"true")
        elif c == 0x66:
            self.expect(b"false")
        elif c is not None and (c == 0x2D or 0x30 <= c <= 0x39):
            self.number_text()
        elif c == 0x22:
            self.i += 1
            self.ignore_str()
        elif c in (0x5B, 0x7B):
            close = 0x5D if c == 0x5B else 0x7D
            self.i += 1
            self.ws()
            if self.peek() == close:
                self.i += 1
                return
            while True:
                if c == 0x7B:
                    self.ws()
                    if self.peek() != 0x22:
                        raise SerdeRefusal("key must be a string")
                    self.i += 1
                    self.ignore_str()
                    self.ws()
                    if self.peek() != 0x3A:
                        raise SerdeRefusal("expected a colon")
                    self.i += 1
                self.ignore_value()
                self.ws()
                d = self.peek()
                if d == close:
                    self.i += 1
                    return
                if d != 0x2C:
                    raise SerdeRefusal("expected , or a close")
                self.i += 1
        else:
            raise SerdeRefusal("expected a value")

    def struct(self, fields):
        """serde derive's visit_map and visit_seq through deserialize_struct."""
        self.ws()
        c = self.peek()
        if c == 0x5B:
            self.i += 1
            parts = []
            for k, (_name, ty) in enumerate(fields):
                self.ws()
                c = self.peek()
                if c is None or c == 0x5D:
                    raise SerdeRefusal("invalid length")
                if k > 0:
                    if c != 0x2C:
                        raise SerdeRefusal("expected , or ]")
                    self.i += 1
                    self.ws()
                    if self.peek() == 0x5D:
                        raise SerdeRefusal("trailing comma")
                parts.append(self.value(ty))
            self.ws()
            if self.peek() != 0x5D:
                raise SerdeRefusal("trailing characters in the sequence")
            self.i += 1
            return [x for part in parts for x in part]
        if c != 0x7B:
            raise SerdeRefusal("invalid type")
        self.i += 1
        got, first = {}, True
        names = {name.encode(): (name, ty) for name, ty in fields}
        while True:
            self.ws()
            c = self.peek()
            if c is None:
                raise SerdeRefusal("EOF in an object")
            if c == 0x7D and first:
                self.i += 1
                break
            if not first:
                if c == 0x7D:
                    self.i += 1
                    break
                if c != 0x2C:
                    raise SerdeRefusal("expected , or }")
                self.i += 1
                self.ws()
                c = self.peek()
            if c != 0x22:
                raise SerdeRefusal("key must be a string (or a trailing comma)")
            first = False
            key = self.string()                      # a struct's keys are parsed, the unknown ones too
            self.ws()
            if self.peek() != 0x3A:
                raise SerdeRefusal("expected a colon")
            self.i += 1
            if key in names:
                if key in got:
                    raise SerdeRefusal("duplicate field")
                got[key] = self.value(names[key][1])
            else:
                self.ignore_value()
        for name, _ty in fields:
            if name.encode() not in got:
                raise SerdeRefusal("missing field")
        return [x for name, _ty in fields for x in got[name.encode()]]

    def enum(self, enum_name, variants, payload, out):
        """An externally tagged enum: unit variants (payload None) or newtype variants holding `payload`; `out` maps the
        variant's index to its tokens."""
        self.ws()
        c = self.peek()
        if c == 0x22:
            name = self.string()
            if payload is not None or name.decode("utf-8") not in variants:
                raise SerdeRefusal("unknown variant, or a unit variant for a newtype")
            return out(variants.index(name.decode("utf-8")))
        if c != 0x7B:
            raise SerdeRefusal("expected an enum")
        self.i += 1
        self.ws()
        if self.peek() != 0x22:
            raise SerdeRefusal("expected the variant")
        name = self.string()
        if name.decode("utf-8") not in variants:
            raise SerdeRefusal("unknown variant")
        self.ws()
        if self.peek() != 0x3A:
            raise SerdeRefusal("expected a colon")
        self.i += 1
        if payload is None:
            self.ws()
            self.expect(b"null")
        else:
            self.value(payload)
        self.ws()
        if self.peek() != 0x7D:
            raise SerdeRefusal("expected }")
        self.i += 1
        return out(variants.index(name.decode("utf-8")))

    def hex4(self) -> int:
        h = self.b[self.i:self.i + 4]
        if len(h) < 4 or any(chr(x) not in "0123456789abcdefABCDEF" for x in h):
            raise SerdeRefusal("invalid hex escape")
        self.i += 4
        return int(h, 16)

    def value(self, ty: str):
        """The golden tokens serde's Deserialize for `ty` reads at the cursor."""
        self.ws()
        c = self.peek()
        if ty in ("f64", "f32", "usize"):
            if c is None or not (c == 0x2D or 0x30 <= c <= 0x39):
                raise SerdeRefusal("invalid type")
            kind, v = self.number()
            if ty == "usize":
                if kind != "u":
                    raise SerdeRefusal("invalid type or value")
                return [v - (1 << 64) if v >= 1 << 63 else v]
            return [model2_float(kind, v, ty)]
        if ty == "Vec<f64>":
            if c != 0x5B:
                raise SerdeRefusal("invalid type")
            self.i += 1
            elems = []
            self.ws()
            if self.peek() == 0x5D:
                self.i += 1
                return [("v", 0)]
            while True:
                elems.append(self.value("f64"))
                self.ws()
                c = self.peek()
                if c == 0x2C:
                    self.i += 1
                    self.ws()
                    if self.peek() == 0x5D:
                        raise SerdeRefusal("trailing comma")
                    continue
                if c == 0x5D:
                    self.i += 1
                    break
                raise SerdeRefusal("expected , or ]")
            return [("v", len(elems))] + [x for e in elems for x in e]
        if ty == "String":
            return ["s:" + self.string().hex()]
        if ty == "Probe":
            return self.struct([("a", "f64"), ("b", "f32"), ("n", "usize"), ("v", "Vec<f64>")])
        if ty == "Level":
            names = ["Low", "Mid", "High"]
            return self.enum("Level", names, None, lambda k: ["e:Level." + names[k]])
        if ty == "BodhError":
            return self.enum("BodhError", ERROR_NAMES, "String", lambda k: [k + 1])
        if ty in UNIT_ENUMS:
            names = UNIT_ENUMS[ty]
            return self.enum(ty, names, None, lambda k: [f"e:{ty}." + names[k]])
        if ty in STRUCTS:
            return self.struct(STRUCTS[ty])
        raise ValueError(f"no model for {ty}")


ERROR_NAMES = []
UNIT_ENUMS = {}         # a fieldless enum → its variants, filled by each module's check from its own reading of the .rs
STRUCTS = {}            # a struct → its [(field, type)] in declaration order, likewise read from the .rs


def model2_float(kind, v, ty):
    """A ParserNumber read as an f64 (CPython's correctly rounded float() of the integer or of the float's text) or an
    f32 (the exact value rounded once, by round_rational); a refusal past the format's range."""
    if kind in ("u", "i"):
        if ty == "f64":
            return float(v)
        q = Fraction(v)
        if q == 0:
            return 0.0
    else:
        x = float(v)                             # ±∞ past f64's range, a signed zero below its half-subnormal
        if math.isinf(x):
            raise SerdeRefusal("number out of range")
        if ty == "f64" or x == 0.0:
            return x
        q = Fraction(v)
    r = round_rational(q, F32)
    if math.isinf(r):
        raise SerdeRefusal("number out of range")
    return r


def serde_read(ty, doc: bytes):
    """serde_json::from_slice::<ty>(doc) as golden tokens: the value's, or ["E:Deserialize"]."""
    m = SerdeModel(doc)
    try:
        toks = m.value(ty)
        m.end()
        return toks
    except SerdeRefusal:
        return ["E:Deserialize"]


class BayanRefusal(Exception):
    pass


def bayan_refusal(doc: bytes):
    """Why bayan 1.11.7, and so the port, refuses a whole document that serde_json reads: nesting past 128 levels, or a
    lone surrogate escape in any string; None when there is neither. Only meaningful on a document serde_json accepted,
    which is well formed. From pramana's model of bayan 1.11.1, which refused a repeated key too. bayan also refuses a
    string that is not UTF-8, which the port reads around."""
    b, n = doc, len(doc)
    pos = [0]

    def ws():
        while pos[0] < n and b[pos[0]] in JSON_WS:
            pos[0] += 1

    def hexval(at):
        return int(b[at:at + 4], 16)

    def string():
        pos[0] += 1
        while True:
            c = b[pos[0]]
            pos[0] += 1
            if c == 0x22:
                return
            if c != 0x5C:
                continue
            e = b[pos[0]]
            pos[0] += 1
            if e != 0x75:
                continue
            cp = hexval(pos[0])
            pos[0] += 4
            if 0xDC00 <= cp <= 0xDFFF:
                raise BayanRefusal("a lone low surrogate")
            if 0xD800 <= cp <= 0xDBFF:
                if b[pos[0]:pos[0] + 2] != b"\\u" or not 0xDC00 <= hexval(pos[0] + 2) <= 0xDFFF:
                    raise BayanRefusal("a lone high surrogate")
                pos[0] += 6

    def value(depth):
        ws()
        c = b[pos[0]]
        if c in (0x5B, 0x7B):
            if depth + 1 > 128:
                raise BayanRefusal("nesting past 128 levels")
            close = 0x5D if c == 0x5B else 0x7D
            pos[0] += 1
            ws()
            if b[pos[0]] == close:
                pos[0] += 1
                return
            while True:
                if c == 0x7B:
                    ws()
                    string()
                    ws()
                    pos[0] += 1                      # the colon
                value(depth + 1)
                ws()
                d = b[pos[0]]
                pos[0] += 1
                if d == close:
                    return
        elif c == 0x22:
            string()
        else:
            while pos[0] < n and b[pos[0]] not in b",]} \t\n\r":
                pos[0] += 1

    try:
        value(0)
    except BayanRefusal as r:
        return str(r)
    return None


def check_json_read(fn, k, ins, outs, note):
    """The failures of one json::read row: model 2's verdict and value, and the ADR 0002 row 16 note exactly where bayan
    refuses a document serde_json reads."""
    from urllib.parse import unquote_to_bytes
    ty = {"vec_f64": "Vec<f64>"}.get(fn[len("json::read::"):], fn[len("json::read::"):])
    doc = unquote_to_bytes(ins[0][2:])
    want = serde_read(ty, doc)
    ok = len(want) == len(outs) and all(
        same(a, b) if isinstance(a, float) and isinstance(b, float) else a == b for a, b in zip(want, outs))
    fails = []
    if not ok:
        fails.append(f"line {k}: {fn}({doc[:60]!r}) recorded {outs[:6]}, model 2 reads {want[:6]}")
    bayan = None if want == ["E:Deserialize"] else bayan_refusal(doc)
    marked = note.startswith("ADR 0002 row 16")
    if (bayan is not None) != marked:
        fails.append(f"line {k}: {fn}({doc[:60]!r}): bayan's refusal {bayan!r}, the note {note[:40]!r}")
    return fails, bayan is not None


def check_json(root, rows, notes):
    from urllib.parse import unquote
    fails = []
    names = [n for n, _ in error_variants(root)]
    ERROR_NAMES[:] = names
    repr_diff = 0
    reads = mapped = 0
    for k, fn, cls, ins, outs in rows:
        if cls != "A":
            fails.append(f"line {k}: class {cls}")
            continue
        if fn.startswith("json::read::"):
            more, m16 = check_json_read(fn, k, ins, outs, notes[k])
            fails += more
            reads += 1
            mapped += m16
            continue
        text = unquote(outs[0][2:]) if outs and isinstance(outs[0], str) and outs[0].startswith("s:") else None
        if fn in ("json::f64", "json::f32"):
            kind = fn[6:]
            x = ins[0]
            if kind == "f32" and not f32_value_ok(x):
                fails.append(f"line {k}: {x!r} is no f32")
                continue
            why = check_float_text(text, x, kind)
            if why:
                fails.append(f"line {k}: {fn}({x!r}) = {text!r}: {why}")
            elif kind == "f64" and x == x and not math.isinf(x) and x != 0.0:
                r = repr(abs(x)).split("e")[0].replace(".", "").strip("0")
                t = text.lstrip("-").split("e")[0].replace(".", "").strip("0")
                repr_diff += r != t
        elif fn == "json::u64":
            if text != str(ins[0] & U64):
                fails.append(f"line {k}: u64 {ins[0]} = {text!r}")
        elif fn == "json::vec_f64":
            xs = ins[1:]
            if not (text.startswith("[") and text.endswith("]")):
                fails.append(f"line {k}: not an array")
                continue
            parts = text[1:-1].split(",") if xs else []
            if text == "[]" and xs or len(parts) != len(xs):
                fails.append(f"line {k}: {len(parts)} elements for {len(xs)}")
                continue
            for x, part in zip(xs, parts):
                why = check_float_text(part, x, "f64")
                if why:
                    fails.append(f"line {k}: element {x!r} = {part!r}: {why}")
        elif fn == "json::err":
            code = ins[0]
            want = ['s:{"%s":""}' % names[code - 1]] if 1 <= code <= len(names) else ["E:InvalidParameter"]
            got = [o if not o.startswith("s:") else "s:" + unquote(o[2:]) for o in outs]
            if got != want:
                fails.append(f"line {k}: err({code}) = {got}, the model {want}")
        else:
            fails.append(f"line {k}: unknown fn {fn}")
    if repr_diff:
        fails.append(f"{repr_diff} f64 texts whose digits differ from Python's repr")
    return fails, reads, mapped


# ── science modules: each fn transcribed by hand from rust-old/src, in its operation order ──
# Every `+ − × ÷` is the exact rational result rounded once by round_rational (ieee_add for `+` and `−`), with IEEE
# 754's special values written out below on the bit patterns; `usize as f64` is usize_as_f64; ln / log2 / powf are
# MPFR's.
# A validator's `?` is a raised Refusal carrying the BodhError variant, so the first check that fails decides the row.

IP, CE = "E:InvalidParameter", "E:ComputationError"
SIGN = 1 << 63
MIN_POSITIVE_Q = Fraction(1, 1 << 1022)      # f64::MIN_POSITIVE: the least positive normal, 2^-1022


class Refusal(Exception):
    pass


def kind_b(x):
    """('nan' | 'inf' | 'zero' | 'finite', negative) from the bit pattern."""
    w = bits(x)
    neg = w >> 63 == 1
    if is_nan_b(w):
        return "nan", neg
    if not is_finite_b(w):
        return "inf", neg
    return ("zero" if (w & ~SIGN) == 0 else "finite"), neg


def signed(kind, neg):
    """The signed zero or infinity, built from its bits."""
    return from_bits((SIGN if neg else 0) | (0x7FF << 52 if kind == "inf" else 0))


NAN_Q = from_bits(0x7FF8 << 48)


def ieee_mul(a, b):
    """a × b in binary64: NaN in, NaN out; 0 × ∞ is NaN; otherwise the sign is the XOR of the operands' signs, ∞ and 0
    exact, a finite product rounded once (to ±0 on underflow, ±∞ on overflow)."""
    (ka, na), (kb, nb) = kind_b(a), kind_b(b)
    if "nan" in (ka, kb):
        return NAN_Q
    neg = na != nb
    if "inf" in (ka, kb):
        return NAN_Q if "zero" in (ka, kb) else signed("inf", neg)
    if "zero" in (ka, kb):
        return signed("zero", neg)
    return round_rational(Fraction(a) * Fraction(b), F64)


def ieee_div(a, b):
    """a ÷ b in binary64: NaN in, NaN out; ∞ ÷ ∞ and 0 ÷ 0 are NaN; ∞ ÷ y is ∞, x ÷ ∞ is 0, x ÷ 0 is ∞ for x ≠ 0,
    0 ÷ y is 0, each with the XOR of the signs; a finite quotient rounded once."""
    (ka, na), (kb, nb) = kind_b(a), kind_b(b)
    if "nan" in (ka, kb):
        return NAN_Q
    neg = na != nb
    if ka == "inf":
        return NAN_Q if kb == "inf" else signed("inf", neg)
    if kb == "inf":
        return signed("zero", neg)
    if kb == "zero":
        return NAN_Q if ka == "zero" else signed("inf", neg)
    if ka == "zero":
        return signed("zero", neg)
    return round_rational(Fraction(a) / Fraction(b), F64)


def ieee_sub(a, b):
    """a − b is a + (−b) in IEEE 754 (so x − x = +0, and −0 − +0 = −0)."""
    return ieee_add(a, from_bits(bits(b) ^ SIGN), F64)


# error.rs's validators and finite_result, in their check order: finiteness first, then the sign test.

def v_finite(x):
    if not is_finite_b(bits(x)):
        raise Refusal(IP)


def v_positive(x):
    v_finite(x)
    if not Fraction(x) > 0:
        raise Refusal(IP)


def v_non_negative(x):
    v_finite(x)
    if not Fraction(x) >= 0:                  # −0.0 passes: it equals 0
        raise Refusal(IP)


def finite_result(x):
    if not is_finite_b(bits(x)):
        raise Refusal(CE)
    return x


def ln(x):
    return mpfr_ref.cr("ln", x)


def log2(x):
    return mpfr_ref.cr("log2", x)


# From 2.1.1 (ADR 0005) the logarithm of Fitts' and Hick's laws and the exponential of Ebbinghaus' keep the quotient's
# remainder. This is that order again, apart from model 1: a number that src/mathx.cyr holds in two f64s is an exact
# rational here, split where the port splits it, and the error of a sum or a product is the rational difference and no
# sequence of f64 operations. `R` rounds a rational once, to binary64.

def R(q):
    return from_bits(0) if q == 0 else round_rational(Fraction(q), F64)


def round_53(q):
    """A rational to 53 bits, to nearest, ties to even, at any exponent: binary64 without its limits."""
    if q == 0:
        return Fraction(0)
    unit = Fraction(2) ** binade(abs(q))[1]
    return Fraction(round_rational(q / unit, F64)) * unit


def binade(x):
    """x > 0 as (its significand in [1, 2), its exponent), both exact."""
    q = Fraction(x)
    e = q.numerator.bit_length() - q.denominator.bit_length()
    if q < Fraction(2) ** e:
        e -= 1
    return q / Fraction(2) ** e, e


LN2_60 = Fraction("0.693147180559945309417232121458176568075500134360255254120680")   # OEIS A002162
TWO_OVER_LN2_Q = 2 / LN2_60
C_HI = R(TWO_OVER_LN2_Q)
C_LO = R(TWO_OVER_LN2_Q - Fraction(C_HI))
LN2_42 = Fraction(math.floor(LN2_60 * 2 ** 42), 2 ** 42)
LN2_REST = R(LN2_60 - LN2_42)
ROOT_2 = Fraction(R(Fraction("1.41421356237309504880168872420969807856967187537694")))


def log2_in_two(n, m, twos):
    """log2(2^twos · n / m) as the two f64s src/mathx.cyr's _bdh_log2_quotient returns."""
    (x, a), (y, b) = binade(n), binade(m)
    k = a - b + twos
    if x > Fraction(R(ROOT_2 * y)):
        y, k = 2 * y, k + 1
    elif y > Fraction(R(ROOT_2 * x)):
        x, k = 2 * x, k - 1
    d, h = x - y, Fraction(R(x + y))
    tail = x + y - h
    s = Fraction(R(d / h))
    p = Fraction(R(s * h))
    c = Fraction(R(d - p))                                                    # d − s · h, less s · tail, over h
    c = Fraction(R(c - (s * h - p)))
    c = Fraction(R(Fraction(R(c - Fraction(R(s * tail)))) / h))
    t = Fraction(R(s * s))
    u = Fraction(R(Fraction(1, 23)))
    for j in (21, 19, 17, 15, 13, 11, 9, 7, 5, 3):
        u = Fraction(R(Fraction(R(u * t)) + Fraction(R(Fraction(1, j)))))
    u = Fraction(R(u * t))
    g = Fraction(R(s * Fraction(C_HI)))
    more = Fraction(R(c + Fraction(R(s * u))))
    more = Fraction(R(Fraction(R(s * Fraction(C_LO))) + Fraction(R(Fraction(C_HI) * more))))
    lo = Fraction(R(s * Fraction(C_HI) - g + more))
    hi = Fraction(R(k + g))
    return R(hi), R(k + g - hi + lo)


def exp_minus_quotient(t, s, info):
    """e^(−t / s), t >= 0 and s > 0 finite, as src/mathx.cyr's _bdh_exp_neg_quotient gives it. The powers of 2 that keep
    its product in range change no rounding, since every quotient that reaches them is a normal number."""
    q = ieee_div(t, s)
    info["arg"] = neg(q)
    if not is_finite_b(bits(q)) or Fraction(q) > 746:
        return 0.0
    if Fraction(q) < Fraction(1, 1 << 54):
        return 1.0
    q, s, t = Fraction(q), Fraction(s), Fraction(t)
    missing = t - q * s
    if missing == 0:
        return exp(neg(R(q)))
    p = round_53(q * s)
    r = round_53(round_53(t - p - (q * s - p)) / s)
    info["remainder"] = True
    k = math.floor(Fraction(R(Fraction(R(q * Fraction(R(1 / LN2_60)))) + Fraction(1, 2))))
    a, b = q - k * LN2_42, Fraction(R(k * Fraction(LN2_REST)))
    y = Fraction(R(b - a))
    yl = Fraction(R(b - a - y - r))
    m = Fraction(one_minus_exp(R(y))) * -1
    u = Fraction(R(1 + m))
    e = Fraction(R(u + Fraction(R(1 + m - u + Fraction(R(yl * u))))))
    return R(e / Fraction(2) ** k)


# The gate on these three laws' values, by a third arithmetic, Python's decimal at 60 digits: below 1 ulp.

TRUE_CTX = decimal.Context(prec=60, Emin=-10 ** 9, Emax=10 ** 9)


def true_decimal(q):
    return TRUE_CTX.divide(decimal.Decimal(q.numerator), decimal.Decimal(q.denominator))


def true_log2(q):
    """log2 of a positive rational: its powers of 2 apart, and next to 1 by atanh's series, as decimal's ln at 60 digits
    keeps no more than 60 − 16 of what is left there."""
    x, e = binade(q)
    if x > Fraction(3, 2):
        x, e = x / 2, e + 1
    s = (x - 1) / (x + 1)
    if abs(s) < Fraction(1, 1 << 20):
        ln_x = 2 * s * (1 + s * s / 3 + s ** 4 / 5 + s ** 6 / 7)
    else:
        ln_x = Fraction(TRUE_CTX.ln(true_decimal(x)))
    return e + ln_x / LN2_60


def ulps_off(got, true):
    """How far an f64 lies from a rational, in ulps of the f64 nearest that."""
    if true == 0:
        return Fraction(0) if got == 0.0 else Fraction(1 << 60)
    near = round_rational(true, F64)
    if math.isinf(near) or math.isinf(got):
        return Fraction(0) if near == got else Fraction(1 << 60)
    e = binade(near)[1] if near != 0.0 else -1022
    return abs(Fraction(got) - true) / Fraction(2) ** (max(e, -1022) - 52)


# psychophysics.rs, one fn each. `info` collects what the coverage checks need (weber_fechner's branch and ratio, and the
# true value of a law that is held to 1 ulp).

def pp_weber_fechner(s, r, k, info):
    v_positive(s)
    v_positive(r)
    v_finite(k)
    ratio = ieee_div(s, r)
    if is_finite_b(bits(ratio)) and Fraction(ratio) >= MIN_POSITIVE_Q:
        log_ratio = ln(ratio)
        info["branch"] = "ln(ratio)"
    else:
        log_ratio = ieee_sub(ln(s), ln(r))
        info["branch"] = "ln(S) - ln(S0)"
    info["ratio"] = bits(ratio)
    return finite_result(ieee_mul(k, log_ratio))


def pp_weber_fraction(d, r, info):
    v_non_negative(d)
    v_positive(r)
    return ieee_div(d, r)


def pp_stevens_power_law(s, k, n, info):
    v_non_negative(s)
    v_finite(k)
    v_positive(n)
    return finite_result(ieee_mul(k, mpfr_ref.cr2("powf", s, n)))


def pp_fitts_law(d, w, info):
    v_positive(d)
    v_positive(w)
    hi, lo = log2_in_two(d, w, 1)                       # log2 of `2.0 * distance / width`, ADR 0005
    info["true"] = true_log2(2 * Fraction(d) / Fraction(w))
    return ieee_add(hi, lo, F64)


def pp_fitts_law_shannon(d, w, info):
    v_non_negative(d)
    v_positive(w)
    return log2(ieee_add(ieee_div(d, w), 1.0, F64))


def pp_fitts_law_full(d, w, a, b, info):
    ident = pp_fitts_law(d, w, info)
    info.pop("true")
    v_finite(a)
    v_finite(b)
    return ieee_add(a, ieee_mul(b, ident), F64)


def pp_fitts_law_shannon_full(d, w, a, b, info):
    ident = pp_fitts_law_shannon(d, w, info)
    v_finite(a)
    v_finite(b)
    return ieee_add(a, ieee_mul(b, ident), F64)


def pp_hicks_law(n, b, info):
    n &= U64                                            # the token's i64 bits, read back as the usize
    if n == 0:
        raise Refusal(IP)
    v_finite(b)
    hi, lo = log2_in_two(usize_as_f64(n), 1.0, 0)       # `b * log2(choices as f64)`, ADR 0005
    info["true"] = Fraction(b) * true_log2(Fraction(n))
    if Fraction(lo) == 0 or Fraction(b) == 0:
        return ieee_mul(b, hi)
    # The product's error is exact and beside it b · lo, rounded; the sum is rounded to 53 bits at any size, and then,
    # where that is subnormal or past the largest f64, once more.
    p = round_53(Fraction(b) * Fraction(hi))
    rest = round_53(Fraction(b) * Fraction(hi) - p + round_53(Fraction(b) * Fraction(lo)))
    return R(round_53(p + rest))


def pp_hicks_law_full(n, a, b, info):
    v_finite(a)                                         # before hicks_law's own checks
    info_component = pp_hicks_law(n, b, info)
    info.pop("true")                                    # that of the component, not of the sum
    return ieee_add(a, info_component, F64)


PP = "psychophysics::"
PSY_FNS = {  # fn: (class, input kinds, model, the error variants it can return)
    PP + "weber_fechner": ("C", "fff", pp_weber_fechner, {IP, CE}),
    PP + "weber_fraction": ("B", "ff", pp_weber_fraction, {IP}),
    PP + "stevens_power_law": ("C", "fff", pp_stevens_power_law, {IP, CE}),
    PP + "fitts_law": ("C", "ff", pp_fitts_law, {IP}),
    PP + "fitts_law_shannon": ("C", "ff", pp_fitts_law_shannon, {IP}),
    PP + "fitts_law_full": ("C", "ffff", pp_fitts_law_full, {IP}),
    PP + "fitts_law_shannon_full": ("C", "ffff", pp_fitts_law_shannon_full, {IP}),
    PP + "hicks_law": ("C", "if", pp_hicks_law, {IP}),
    PP + "hicks_law_full": ("C", "iff", pp_hicks_law_full, {IP}),
}
SE = PP + "StevensExponent::"
SE_FNS = {SE + "value": "A", SE + "to_json": "A", SE + "from_json": "A"}


def skip_attribute(toks, j):
    """toks[j] is `#`: the index past its `[ … ]`, and the identifiers inside it."""
    assert toks[j + 1] == ("p", "["), toks[j:j + 2]
    depth, j, ids = 0, j + 1, []
    while True:
        if toks[j] == ("p", "["):
            depth += 1
        elif toks[j] == ("p", "]"):
            depth -= 1
            if depth == 0:
                return j + 1, ids
        elif toks[j][0] == "id":
            ids.append(toks[j][1])
        j += 1


def closing_brace(toks, j):
    """toks[j] is `{`: the index of the `}` that closes it."""
    assert toks[j] == ("p", "{"), toks[j]
    depth = 0
    while True:
        depth += {("p", "{"): 1, ("p", "}"): -1}.get(toks[j], 0)
        if depth == 0:
            return j
        j += 1


def library_tokens(root, module):
    """rust-old/src/<module>.rs's library code (the text above `#[cfg(test)] mod tests`), lexed."""
    text = (root / "rust-old" / "src" / f"{module}.rs").read_text(encoding="utf-8")
    if "\n#[cfg(test)]\nmod tests" in text:
        text = text[: text.index("\n#[cfg(test)]\nmod tests")]
    return lex(text)


def attributes_before(toks, k):
    """toks[k] is an item's keyword (`enum`, `struct`, `fn`): walks back over `pub` and the outer attributes before it,
    returning each attribute's identifiers (nearest first)."""
    start = k - 1 if toks[k - 1] == ("id", "pub") else k
    attrs, j = [], start
    while j > 0 and toks[j - 1] == ("p", "]"):
        i = j - 1
        depth = 0
        while True:
            depth += {("p", "]"): 1, ("p", "["): -1}.get(toks[i], 0)
            if depth == 0:
                break
            i -= 1
        assert toks[i - 1] == ("p", "#"), toks[i - 1]
        _end, ids = skip_attribute(toks, i - 1)
        attrs.append(ids)
        j = i - 1
    return attrs


def check_serde_item(toks, k, what):
    """toks[k] is the `enum` or `struct` keyword of an item: asserts serde's derives are among the outer attributes
    before it and no #[serde(...)] attribute is."""
    attrs = attributes_before(toks, k)
    assert not any(ids and ids[0] == "serde" for ids in attrs), f"a #[serde(...)] attribute on {what}"
    derives = [x for ids in attrs if ids and ids[0] == "derive" for x in ids[1:]]
    assert "Serialize" in derives and "Deserialize" in derives, derives


def unit_enum_from_source(root, module, enum, table_fn):
    """A fieldless enum's variants in declaration order, and its f64 table, read from rust-old/src/<module>.rs's library
    code with the token scanner `lex`: the enum's body (unit variants only, no serde attribute that would rename them),
    then the arms `Self::V => <literal>` of the `match self` that is the whole body of `fn <table_fn>(self) -> f64` in
    an `impl <enum>` block (braces tracked, so the fn is the impl's own). A literal is parsed by num_value (Python's
    float() of its text: correctly rounded). Returns (variants, {variant: value}); with table_fn None (an enum with no
    table, as bridge's EffectSize), the table is {}."""
    toks = library_tokens(root, module)
    at = [k for k in range(len(toks) - 1) if toks[k] == ("id", "enum") and toks[k + 1] == ("id", enum)]
    assert len(at) == 1, f"one `enum {enum}`"
    k = at[0]
    # The attributes before `pub enum`: serde's derives present, no #[serde(...)].
    check_serde_item(toks, k, f"enum {enum}")
    # The body.
    assert toks[k + 2] == ("p", "{")
    j, variants = k + 3, []
    while toks[j] != ("p", "}"):
        if toks[j] == ("p", "#"):
            j, ids = skip_attribute(toks, j)
            assert not (ids and ids[0] == "serde"), "a #[serde(...)] attribute on a variant"
            continue
        assert toks[j][0] == "id" and toks[j + 1] in (("p", ","), ("p", "}")), f"not a unit variant: {toks[j:j + 2]}"
        variants.append(toks[j][1])
        j += 2 if toks[j + 1] == ("p", ",") else 1
    assert len(set(variants)) == len(variants), f"two variants of one name in {enum}"
    if table_fn is None:
        return variants, {}
    # impl <enum> { … fn <table_fn>(self) -> f64 { match self { … } } … }, in exactly one of the enum's impl blocks.
    hits = []
    for i in range(len(toks) - 2):
        if toks[i] == ("id", "impl") and toks[i + 1] == ("id", enum) and toks[i + 2] == ("p", "{"):
            end = closing_brace(toks, i + 2)
            hits += [f for f in range(i + 3, end) if toks[f] == ("id", "fn") and toks[f + 1] == ("id", table_fn)]
    assert len(hits) == 1, f"one `fn {table_fn}` in `impl {enum}`, found {len(hits)}"
    f = hits[0]
    sig = [("p", "("), ("id", "self"), ("p", ")"), ("p", "-"), ("p", ">"), ("id", "f64"), ("p", "{")]
    assert toks[f + 2:f + 9] == sig, f"`fn {table_fn}(self) -> f64 {{`: {toks[f + 2:f + 9]}"
    body = f + 8
    assert toks[body + 1:body + 4] == [("id", "match"), ("id", "self"), ("p", "{")], "the body is one `match self`"
    assert closing_brace(toks, body + 3) + 1 == closing_brace(toks, body), "nothing after the `match self`"
    j, table = body + 4, {}
    while toks[j] != ("p", "}"):
        assert toks[j:j + 2] == [("id", "Self"), ("p", "::")] and toks[j + 2][0] == "id", toks[j:j + 3]
        assert toks[j + 3:j + 5] == [("p", "="), ("p", ">")], toks[j + 3:j + 5]
        name, j = toks[j + 2][1], j + 5
        neg = toks[j] == ("p", "-")
        j += neg
        assert toks[j][0] == "num", toks[j]
        val = num_value(toks[j][1], True)
        assert name not in table, f"two arms for {name}"
        table[name] = -val if neg else val
        j += 1
        if toks[j] == ("p", ","):
            j += 1
    assert sorted(table) == sorted(variants), (variants, sorted(table))
    return variants, table


def same_tokens(want, got):
    return len(want) == len(got) and all(
        same(a, b) if isinstance(a, float) and isinstance(b, float) else a == b for a, b in zip(want, got))


class UnitEnumRows:
    """The rows of one fieldless enum's three fns, `<prefix><enum>::<table fn>`, `::to_json` and `::from_json`: the
    table against the arms read from rust-old/src, the text serde_json's serialize_unit_variant writes (the name as a
    JSON string), and each document's verdict from SerdeModel, with the ADR 0002 row 16 note exactly where bayan refuses
    a document serde_json reads. Registers the variants for SerdeModel. With table_fn None (no table), only the two JSON
    fns."""

    def __init__(self, prefix, enum, variants, table, table_fn):
        self.enum, self.variants, self.table = enum, list(variants), table
        base = f"{prefix}{enum}::"
        self.kind = {base + "to_json": "to_json", base + "from_json": "from_json"}
        self.per_variant = {"to_json": []}
        if table_fn is not None:
            self.kind[base + table_fn] = "table"
            self.per_variant["table"] = []
        self.accepted, self.refused, self.reads, self.mapped = set(), 0, 0, 0
        UNIT_ENUMS[enum] = self.variants

    def check(self, k, fn, ins, outs, note):
        """The failures of one row (its class and output count are checked by the caller)."""
        from urllib.parse import unquote_to_bytes
        kind, fails = self.kind[fn], []
        if kind == "from_json":
            if len(ins) != 1 or not isinstance(ins[0], str) or not ins[0].startswith("s:"):
                return [f"line {k}: from_json takes one s: document, the row gives {ins}"]
            doc = unquote_to_bytes(ins[0][2:])
            want = serde_read(self.enum, doc)
            self.reads += 1
            if want != outs:
                fails.append(f"line {k}: from_json({doc[:60]!r}) recorded {outs}, model 2 reads {want}")
            if want == ["E:Deserialize"]:
                self.refused += 1
                bayan = None
            else:
                self.accepted.add(want[0])
                bayan = bayan_refusal(doc)
            if (bayan is not None) != note.startswith("ADR 0002 row 16"):
                fails.append(f"line {k}: from_json({doc[:60]!r}): bayan's refusal {bayan!r}, the note {note[:40]!r}")
            self.mapped += bayan is not None
            return fails
        if note.startswith("ADR 0002 row 16"):
            fails.append(f"line {k}: an ADR 0002 row 16 note on {fn}")
        pre = f"e:{self.enum}."
        if len(ins) != 1 or not isinstance(ins[0], str) or not ins[0].startswith(pre) \
                or ins[0][len(pre):] not in self.variants:
            return fails + [f"line {k}: {fn} takes a {self.enum} variant of rust-old/src, the row gives {ins}"]
        name = ins[0][len(pre):]
        self.per_variant[kind].append(name)
        if kind == "table":
            if not same_tokens([self.table[name]], outs):
                fails.append(f"line {k}: {name}: {outs[0]!r}, rust-old/src's arm gives {self.table[name]!r}")
        else:
            text = outs[0][2:] if isinstance(outs[0], str) and outs[0].startswith("s:") else None
            want = b'"' + name.encode("utf-8") + b'"'          # serialize_unit_variant: the name as a JSON string
            if text is None or unquote_to_bytes(text) != want:
                fails.append(f"line {k}: {name}'s JSON is {outs[0]!r}, serde_json writes {want!r}")
        return fails

    def coverage(self):
        """The table and to_json: one row per variant; from_json: every variant accepted, and a refusal."""
        fails = []
        for kind, names in self.per_variant.items():
            if sorted(names) != sorted(self.variants) or len(names) != len(set(names)):
                fails.append(f"coverage: {self.enum}'s {kind} rows cover {names}, not each of {self.variants} once")
        want_accepted = {f"e:{self.enum}." + v for v in self.variants}
        if self.accepted != want_accepted:
            fails.append(f"coverage: {self.enum}::from_json accepts no row for {sorted(want_accepted - self.accepted)}")
        if self.refused == 0:
            fails.append(f"coverage: no {self.enum}::from_json refusal")
        return fails


def check_psychophysics(root, rows, notes):
    """Every psychophysics row re-derived, the ADR 0002 notes placed exactly, and the grid's coverage. Returns (fails,
    variant count, documents read, bayan's refusals among them, rows under ADR 0002 row 8)."""
    fails = []
    variants, table = unit_enum_from_source(root, "psychophysics", "StevensExponent", "value")
    se = UnitEnumRows(PP, "StevensExponent", variants, table, "value")
    vnames = [n for n, _ in error_variants(root)]
    for code in (IP, CE):
        if code[2:] not in vnames:
            fails.append(f"{code[2:]} is no BodhError variant in rust-old/src/error.rs")
    seen = {}                         # fn → the set of its outcomes ("ok" or an E: token)
    wf_branches, wf_ratios = set(), set()
    adr8 = 0
    held = {}                         # fn → its rows held to 1 ulp (ADR 0005, 2.1.1)
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if fn in PSY_FNS:
            want_cls, sig, model, _errs = PSY_FNS[fn]
        elif fn in SE_FNS:
            want_cls = SE_FNS[fn]
        else:
            fails.append(f"line {k}: {fn} is not a psychophysics fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        if len(outs) != 1:
            fails.append(f"line {k}: {fn} has {len(outs)} outputs")
            continue
        # ADR 0002 row 8: exactly the hicks rows whose usize is at or past 2^63.
        big = fn in (PP + "hicks_law", PP + "hicks_law_full") and len(ins) > 0 and isinstance(ins[0], int) \
            and ins[0] & U64 >= 1 << 63
        if big != note.startswith("ADR 0002 row 8"):
            fails.append(f"line {k}: {fn}{tuple(ins)}: usize ≥ 2^63 is {big}, the note {note[:40]!r}")
        adr8 += big
        if fn in PSY_FNS:
            kinds = "".join("f" if isinstance(x, float) else "i" if isinstance(x, int) else "?" for x in ins)
            if kinds != sig or any(isinstance(x, int) and not -(1 << 63) <= x < 1 << 63 for x in ins):
                fails.append(f"line {k}: {fn} takes {sig}, the row gives {ins}")
                continue
            info = {}
            try:
                want = model(*ins, info)
                outcome = "ok"
            except Refusal as r:
                want = outcome = str(r)
            if not same_tokens([want], outs):
                fails.append(f"line {k}: {fn}{tuple(ins)} = {outs[0]!r}, the model gives {want!r}")
            seen.setdefault(fn, set()).add(outcome)
            if fn == PP + "weber_fechner" and outcome == "ok":
                wf_branches.add(info["branch"])
                wf_ratios.add(info["ratio"])
            if outcome == "ok" and "true" in info:
                held[fn] = held.get(fn, 0) + 1
                if not ulps_off(outs[0], info["true"]) < 1:
                    fails.append(f"line {k}: {fn}{tuple(ins)} = {outs[0]!r} is not below 1 ulp from the exact value")
            if note.startswith("ADR 0002 row 16"):
                fails.append(f"line {k}: an ADR 0002 row 16 note on {fn}")
            continue
        # StevensExponent's rows.
        seen.setdefault(fn, set()).add("row")
        fails += se.check(k, fn, ins, outs, note)
    # Coverage: every fn, each outcome it can have, weber_fechner's two branches and its boundary ratios.
    for fn in list(PSY_FNS) + list(SE_FNS):
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn, (_c, _s, _m, errs) in PSY_FNS.items():
        missing = ({"ok"} | errs) - seen.get(fn, set())
        extra = seen.get(fn, set()) - ({"ok"} | errs)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    if wf_branches != {"ln(ratio)", "ln(S) - ln(S0)"}:
        fails.append(f"coverage: weber_fechner's Ok rows take only the branch(es) {sorted(wf_branches)}")
    for w, what in ((1 << 52, "f64::MIN_POSITIVE"), ((1 << 52) - 1, "the largest subnormal")):
        if w not in wf_ratios:
            fails.append(f"coverage: no weber_fechner Ok row whose ratio is {what}")
    if set(held) != {PP + "fitts_law", PP + "hicks_law"}:
        fails.append(f"coverage: only {sorted(held)} have rows held to 1 ulp")
    fails += se.coverage()
    return fails, len(variants), se.reads, se.mapped, adr8


# learning.rs, one fn each, in the same manner. `trial as f64` from a u32 is exact (round_rational of the integer);
# `i32::try_from(repetition - 1).unwrap_or(i32::MAX)` saturates; 1.1.0's `math::powi(x, n)` is the correctly rounded
# pow(x, n) (port plan D5, ADR 0002 row 11), MPFR's like exp and powf.

U32 = 1 << 32
I32_MAX = (1 << 31) - 1


def neg(x):
    """Rust's unary `-x`: the sign bit flipped, NaN and zeros included."""
    return from_bits(bits(x) ^ SIGN)


def v_unit(x):
    """validate_unit: finiteness first, then `(0.0..=1.0).contains(&x)`, i.e. `0.0 <= x && x <= 1.0` (−0.0 passes)."""
    v_finite(x)
    if not (Fraction(0) <= Fraction(x) and Fraction(x) <= 1):
        raise Refusal(IP)


def exp(x):
    return mpfr_ref.cr("exp", x)


EXPM1_CTX = decimal.Context(prec=100, Emin=-10 ** 9, Emax=10 ** 9)


def one_minus_exp(x):
    """1 − e^x, one rounding (NaN for NaN, +0.0 for ±0 as 1 − 1 is), without MPFR: for |x| ≤ 2^-20 the series
    −Σ_{k=1..8} x^k / k! (the tail below 2^-180 |x|), else Python's decimal exp at 100 digits, whose subtraction loses
    7 at most."""
    if x != x:
        return x
    if x == 0.0:
        return 0.0
    if x == math.inf or x > 720.0:
        return -math.inf
    if x == -math.inf or x < -800.0:
        return 1.0                                   # 1 − e^x with e^x < 2^-1000
    if Fraction(f_abs(x)) <= Fraction(1, 1 << 20):
        q, term, s = Fraction(x), Fraction(1), Fraction(0)
        for k in range(1, 9):
            term = term * q / k
            s += term
    else:
        s = Fraction(EXPM1_CTX.subtract(EXPM1_CTX.exp(decimal.Decimal(x)), decimal.Decimal(1)))
    return round_rational(-s, F64)


def powf(x, y):
    return mpfr_ref.cr2("powf", x, y)


def powi(x, n):
    """math::powi(x, n: i32), modelled as the correctly rounded pow(x, n) (D5)."""
    assert -(1 << 31) <= n <= I32_MAX
    return mpfr_ref.cr2("powf", x, float(n))


def lrn_ebbinghaus_forgetting(time, stability, info):
    v_non_negative(time)
    v_positive(stability)
    info["true"] = Fraction(time) / Fraction(stability)  # the exponent, negated
    return exp_minus_quotient(time, stability, info)    # `exp(-time / stability)`, ADR 0005


def lrn_ebbinghaus_forgetting_full(strength, time, stability, info):
    v_finite(strength)
    retention = lrn_ebbinghaus_forgetting(time, stability, info)
    return ieee_mul(strength, retention)


def lrn_spaced_repetition_interval(repetition, ease, info):
    v_positive(ease)
    if repetition == 0:
        raise Refusal(IP)
    base = 1.0
    r1 = repetition - 1                                 # u32 subtraction; repetition >= 1 here
    exponent = r1 if r1 <= I32_MAX else I32_MAX         # i32::try_from(..).unwrap_or(i32::MAX)
    info["exponent"] = exponent
    return finite_result(ieee_mul(base, powi(ease, exponent)))


def lrn_power_law_of_practice(trial, initial_time, learning_rate, info):
    if trial == 0:
        raise Refusal(IP)
    v_positive(initial_time)
    v_positive(learning_rate)
    trial_f = round_rational(Fraction(trial), F64)      # `trial as f64`, trial >= 1
    return ieee_mul(initial_time, powf(trial_f, neg(learning_rate)))


def lrn_rescorla_wagner(alpha, beta, lam, total_v, info):
    v_unit(alpha)
    v_unit(beta)
    v_finite(lam)
    v_finite(total_v)
    # `alpha * beta * (lambda - total_v)`: `*` is left-associative, so (alpha * beta) * (lambda - total_v).
    return finite_result(ieee_mul(ieee_mul(alpha, beta), ieee_sub(lam, total_v)))


LR = "learning::"
LEARN_FNS = {  # fn: (class, input kinds, model, the error variants it can return)
    LR + "ebbinghaus_forgetting": ("C", "ff", lrn_ebbinghaus_forgetting, {IP}),
    LR + "ebbinghaus_forgetting_full": ("C", "fff", lrn_ebbinghaus_forgetting_full, {IP}),
    LR + "spaced_repetition_interval": ("C", "if", lrn_spaced_repetition_interval, {IP, CE}),
    LR + "power_law_of_practice": ("C", "iff", lrn_power_law_of_practice, {IP}),
    LR + "rescorla_wagner": ("B", "ffff", lrn_rescorla_wagner, {IP, CE}),
}
RS = LR + "ReinforcementSchedule::"
RS_FNS = {RS + "extinction_resistance": "A", RS + "to_json": "A", RS + "from_json": "A"}


def ulps_from_one(x):
    """How many binary64 values lie between 1.0 and x (x > 0, finite), counted on the bit patterns."""
    return abs(bits(x) - bits(1.0))


def check_learning(root, rows, notes):
    """Every learning row re-derived, the ADR 0002 row 16 notes placed exactly, and the grid's coverage. Returns (fails,
    variant count, documents read, bayan's refusals among them)."""
    fails = []
    variants, table = unit_enum_from_source(root, "learning", "ReinforcementSchedule", "extinction_resistance")
    rs = UnitEnumRows(LR, "ReinforcementSchedule", variants, table, "extinction_resistance")
    vnames = [n for n, _ in error_variants(root)]
    for code in (IP, CE):
        if code[2:] not in vnames:
            fails.append(f"{code[2:]} is no BodhError variant in rust-old/src/error.rs")
    seen = {}                         # fn → the set of its outcomes ("ok" or an E: token)
    eb_subnormal = eb_zero = False    # ebbinghaus_forgetting: a subnormal result; 0 from a finite exponent
    eb_rest = False                   # and a time that is no exact multiple of the stability
    spacing = {}                      # (ease's bits, repetition) → the Ok result's bits, near the i32 limit
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if fn in LEARN_FNS:
            want_cls, sig, model, _errs = LEARN_FNS[fn]
        elif fn in RS_FNS:
            want_cls = RS_FNS[fn]
        else:
            fails.append(f"line {k}: {fn} is not a learning fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        if len(outs) != 1:
            fails.append(f"line {k}: {fn} has {len(outs)} outputs")
            continue
        seen.setdefault(fn, set())
        if fn in RS_FNS:
            seen[fn].add("row")
            fails += rs.check(k, fn, ins, outs, note)
            continue
        if note.startswith("ADR 0002"):
            fails.append(f"line {k}: an ADR 0002 note on {fn}: {note[:40]!r}")
        kinds = "".join("f" if isinstance(x, float) else "i" if isinstance(x, int) else "?" for x in ins)
        if kinds != sig or any(isinstance(x, int) and not 0 <= x < U32 for x in ins):
            fails.append(f"line {k}: {fn} takes {sig} (a u32 for i), the row gives {ins}")
            continue
        info = {}
        try:
            want = model(*ins, info)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        if not same_tokens([want], outs):
            fails.append(f"line {k}: {fn}{tuple(ins)} = {outs[0]!r}, the model gives {want!r}")
        seen[fn].add(outcome)
        if outcome != "ok":
            continue
        if fn == LR + "ebbinghaus_forgetting":
            w = bits(want)
            eb_subnormal |= 0 < w < 1 << 52
            eb_zero |= w == 0 and is_finite_b(bits(info["arg"]))
            eb_rest |= "remainder" in info
            true = Fraction(0) if info["true"] > 800 else Fraction(TRUE_CTX.exp(-true_decimal(info["true"])))
            if not (outs[0] == 0.0 if true == 0 else ulps_off(outs[0], true) < 1):
                fails.append(f"line {k}: {fn}{tuple(ins)} = {outs[0]!r} is not below 1 ulp from the exact value")
        elif fn == LR + "spaced_repetition_interval" and ins[0] in (I32_MAX, I32_MAX + 1, I32_MAX + 2):
            spacing[(bits(ins[1]), ins[0])] = bits(want)
    # Coverage: every fn, each outcome it can have, and the edges named in the docstring above.
    for fn in list(LEARN_FNS) + list(RS_FNS):
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn, (_c, _s, _m, errs) in LEARN_FNS.items():
        missing = ({"ok"} | errs) - seen.get(fn, set())
        extra = seen.get(fn, set()) - ({"ok"} | errs)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    if not eb_subnormal:
        fails.append("coverage: no ebbinghaus_forgetting Ok row with a subnormal result")
    if not eb_rest:
        fails.append("coverage: no ebbinghaus_forgetting Ok row whose quotient has a remainder")
    if not eb_zero:
        fails.append("coverage: no ebbinghaus_forgetting Ok row that rounds to 0 from a finite exponent")
    # 2^31 − 1, 2^31 and 2^31 + 1 at one ease a few ulps from 1 (not 1 itself): the exponents 2^31 − 2 and 2^31 − 1
    # must give different results, so the rows can tell the saturating conversion from a wrap or an off-by-one.
    near = {e for (e, _r) in spacing if 0 < ulps_from_one(from_bits(e)) <= 8}
    if not any(all((e, r) in spacing for r in (I32_MAX, I32_MAX + 1, I32_MAX + 2))
               and spacing[(e, I32_MAX)] != spacing[(e, I32_MAX + 1)] for e in near):
        fails.append("coverage: no ease within 8 ulps of 1 with Ok spaced_repetition_interval rows at repetitions "
                     "2^31 - 1, 2^31 and 2^31 + 1 whose results differ")
    fails += rs.coverage()
    return fails, len(variants), rs.reads, rs.mapped


# decision.rs, one fn each, in the same manner. Every comparison is IEEE 754's, made on the bit patterns (order_key):
# false when a side is NaN, −0.0 equal to +0.0, so `x >= 0.0` holds at x = −0.0. `-x` is neg (sign bit flipped);
# `.abs()` clears the sign bit; `f64::max` is rust_maxmin_safe. The consts (PROBABILITY_WEIGHTING_MIN_GAMMA, the
# TK92 medians) and `f64::EPSILON` come from independent_constants; expected_utility's `1.0 + 1e-9` is read from the
# source by dc_sum_limit and evaluated in binary64.

DC = "decision::"
DEC = {}                # filled by check_decision: "min_gamma", "eps", "limit", the TK92 medians


def order_key(x):
    """An integer ordering the non-NaN binary64 values as IEEE 754 compares them: the magnitude's bits (monotone in a
    non-negative float's value), negated under the sign bit, so −0.0 and +0.0 both map to 0."""
    w = bits(x)
    assert not is_nan_b(w)
    mag = w & ~SIGN
    return -mag if w >> 63 else mag


def f_cmp(a, op, b):
    """IEEE 754's ordered comparison `a op b` (Rust's `<`, `<=`, `>`, `>=`, `==` on f64): false if either is NaN."""
    if is_nan_b(bits(a)) or is_nan_b(bits(b)):
        return False
    ka, kb = order_key(a), order_key(b)
    return {"<": ka < kb, "<=": ka <= kb, ">": ka > kb, ">=": ka >= kb, "==": ka == kb}[op]


def f_abs(x):
    return from_bits(bits(x) & ~SIGN)


def dc_sum_limit(root):
    """expected_utility's bound `total_p > 1.0 + 1e-9`, read from rust-old/src/decision.rs's library code with lex: the
    two literals, each rounded once from its exact decimal value, then added in binary64."""
    text = (root / "rust-old" / "src" / "decision.rs").read_text(encoding="utf-8")
    text = text[: text.index("\n#[cfg(test)]\nmod tests")]
    toks = lex(text)
    hits = [k for k in range(len(toks) - 5) if toks[k] == ("id", "total_p") and toks[k + 1] == ("p", ">")]
    assert len(hits) == 1, f"one `total_p >` in decision.rs, found {len(hits)}"
    a, plus, b, brace = toks[hits[0] + 2:hits[0] + 6]
    assert a[0] == "num" and plus == ("p", "+") and b[0] == "num" and brace == ("p", "{"), (a, plus, b, brace)
    lit = lambda t: round_rational(Fraction(t.replace("_", "")), F64)       # noqa: E731
    return ieee_add(lit(a[1]), lit(b[1]), F64), f"{a[1]} + {b[1]}"


def dc_prospect_theory_value(outcome, reference, alpha, beta, lam, info):
    v_finite(outcome)
    v_finite(reference)
    v_positive(alpha)
    v_positive(beta)
    v_positive(lam)
    x = ieee_sub(outcome, reference)                    # finite operands: ±∞ only by overflow, never NaN
    info["x"] = bits(x)
    if f_cmp(x, ">=", 0.0):
        info["branch"] = "gain"
        v = powf(x, alpha)
    else:
        info["branch"] = "loss"
        v = ieee_mul(neg(lam), powf(neg(x), beta))      # `-lambda * powf(-x, beta)`: unary minus binds first
    return finite_result(v)


def dc_expected_utility(pairs, info):
    eu = 0.0
    total_p = 0.0
    for prob, utility in pairs:                         # left to right; a pair's checks before its sums
        v_unit(prob)
        v_finite(utility)
        total_p = ieee_add(total_p, prob, F64)
        eu = ieee_add(eu, ieee_mul(prob, utility), F64)
    info["total_p"] = bits(total_p)
    if f_cmp(total_p, ">", DEC["limit"]):              # before finite_result: a refused sum wins over an overflow
        info["sum_refused"] = True
        raise Refusal(IP)
    return finite_result(eu)


def dc_anchoring_bias(anchor, true_value, af, info):
    v_finite(anchor)
    v_finite(true_value)
    v_finite(af)
    if not (f_cmp(0.0, "<=", af) and f_cmp(af, "<=", 1.0)):      # `!(0.0..=1.0).contains(&adjustment_factor)`
        raise Refusal(IP)
    # `anchor + adjustment_factor * (true_value - anchor)`, no finite_result: an overflow is returned as it falls.
    return ieee_add(anchor, ieee_mul(af, ieee_sub(true_value, anchor)), F64)


def dc_satisfice(options, aspiration, info):
    for idx, utility in enumerate(options):             # `.position(|&u| u >= aspiration_level)`
        if f_cmp(utility, ">=", aspiration):
            info["found"] = (utility, aspiration)
            return idx
    return "n:"


def dc_regret(chosen, best, info):
    v_finite(chosen)
    v_finite(best)
    d = ieee_sub(best, chosen)
    info["d"] = bits(d)
    return rust_maxmin_safe(True, d, 0.0)              # `(best - chosen).max(0.0)`, no finite_result


def dc_probability_weighting(p, gamma, info):
    v_unit(p)
    v_positive(gamma)
    if f_cmp(gamma, "<", DEC["min_gamma"]):
        info["gamma_refused"] = True
        raise Refusal(IP)
    if f_cmp(p, "==", 0.0):
        info["branch"] = "p == 0"
        return 0.0
    if f_cmp(f_abs(ieee_sub(p, 1.0)), "<", DEC["eps"]):
        info["branch"] = "|p - 1| < EPSILON"
        return 1.0
    info["branch"] = "formula"
    pg = powf(p, gamma)
    qg = powf(ieee_sub(1.0, p), gamma)
    # `pg / math::powf(pg + qg, 1.0 / gamma)`, no finite_result.
    return ieee_div(pg, powf(ieee_add(pg, qg, F64), ieee_div(1.0, gamma)))


DEC_FNS = {  # fn: (class, model, the error variants it can return)
    DC + "prospect_theory_value": ("C", dc_prospect_theory_value, {IP, CE}),
    DC + "expected_utility": ("B", dc_expected_utility, {IP, CE}),
    DC + "anchoring_bias": ("B", dc_anchoring_bias, {IP}),
    DC + "satisfice": ("A", dc_satisfice, set()),
    DC + "regret": ("B", dc_regret, {IP}),
    DC + "probability_weighting": ("C", dc_probability_weighting, {IP}),
}
DEC_ARITY = {"prospect_theory_value": 5, "anchoring_bias": 3, "regret": 2, "probability_weighting": 2}


def dc_args(fn, ins):
    """The row's inputs as the model's arguments, or None when they are not the fn's shape: a fixed count of f64s;
    expected_utility `v:n` then n (prob, utility) pairs as 2n f64s; satisfice `v:n`, n f64s, then the aspiration."""
    name = fn[len(DC):]
    if not all(isinstance(x, float) for x in ins[1:]):
        return None
    if name in DEC_ARITY:
        return list(ins) if len(ins) == DEC_ARITY[name] and isinstance(ins[0], float) else None
    if not ins or not (isinstance(ins[0], tuple) and ins[0][0] == "v") or ins[0][1] < 0:
        return None
    n, rest = ins[0][1], ins[1:]
    if name == "expected_utility":
        return [[(rest[2 * j], rest[2 * j + 1]) for j in range(n)]] if len(rest) == 2 * n else None
    return [rest[:n], rest[n]] if len(rest) == n + 1 else None


def dc_same(want, got):
    """Class A on one token: the same kind (f64, integer, n:, E:), then identical bits or both NaN, or equal."""
    if type(want) is not type(got):
        return False
    return same(want, got) if isinstance(want, float) else want == got


def check_decision(root, rows, notes):
    """Every decision row re-derived, and the grid's coverage of each fn's outcomes and branch points. Returns (fails,
    the source values read: a description)."""
    fails = []
    consts = independent_constants(root)
    for name in ("PROBABILITY_WEIGHTING_MIN_GAMMA", "TK92_ALPHA", "TK92_LAMBDA", "TK92_GAMMA_GAINS",
                 "TK92_GAMMA_LOSSES"):
        DEC[name] = consts[DC + name]
    DEC["min_gamma"] = DEC["PROBABILITY_WEIGHTING_MIN_GAMMA"]
    DEC["eps"] = consts["f64::EPSILON"]
    DEC["limit"], limit_text = dc_sum_limit(root)
    assert bits(DEC["eps"]) == bits(round_rational(Fraction(1, 1 << 52), F64)), "f64::EPSILON is 2^-52"
    vnames = [n for n, _ in error_variants(root)]
    for code in (IP, CE):
        if code[2:] not in vnames:
            fails.append(f"{code[2:]} is no BodhError variant in rust-old/src/error.rs")
    seen = {}                         # fn → the set of its outcomes ("ok", an E: token; satisfice "found" / "none")
    pt_branch, pt_x, pt_tk = set(), set(), set()
    eu_empty = eu_at_limit = eu_past_limit = False
    sat = set()
    rg_d = set()
    pw_branch, pw_gamma_ok, pw_gamma_refused, pw_p, pw_tk = set(), False, False, set(), set()
    limit_w = bits(DEC["limit"])
    min_gamma_w = bits(DEC["min_gamma"])
    tk = (bits(DEC["TK92_ALPHA"]), bits(DEC["TK92_ALPHA"]), bits(DEC["TK92_LAMBDA"]))
    for k, fn, cls, ins, outs in rows:
        if fn not in DEC_FNS:
            fails.append(f"line {k}: {fn} is not a decision fn")
            continue
        want_cls, model, _errs = DEC_FNS[fn]
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        if len(outs) != 1:
            fails.append(f"line {k}: {fn} has {len(outs)} outputs")
            continue
        if notes[k].startswith("ADR 0002"):
            fails.append(f"line {k}: an ADR 0002 note on {fn}: {notes[k][:40]!r}")
        args = dc_args(fn, ins)
        if args is None:
            fails.append(f"line {k}: {fn}: the inputs {ins} are not its shape")
            continue
        info = {}
        try:
            want = model(*args, info)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        if not dc_same(want, outs[0]):
            fails.append(f"line {k}: {fn}{tuple(ins)} = {outs[0]!r}, the model gives {want!r}")
        name = fn[len(DC):]
        if name == "satisfice":
            outcome = "none" if want == "n:" else "found"
            options, aspiration = args
            if want == "n:":
                sat.add("None")
            else:
                sat.add("index 0" if want == 0 else "a later index")
                u, a = info["found"]
                if bits(u) == bits(a):
                    sat.add("a tie")
                elif f_cmp(u, "==", a):
                    sat.add("a tie of opposite zeros")
            if is_nan_b(bits(aspiration)):
                sat.add("a NaN aspiration")
            if any(is_nan_b(bits(u)) for u in options):
                sat.add("a NaN option")
                if want != "n:" and any(is_nan_b(bits(u)) for u in options[:want]):
                    sat.add("a NaN option passed over")
        seen.setdefault(fn, set()).add(outcome)
        if name == "prospect_theory_value" and "x" in info:
            pt_x.add(info["x"])
            pt_branch.add((info["branch"], outcome))
            if outcome == "ok" and tuple(bits(v) for v in args[2:]) == tk:
                pt_tk.add(info["branch"])
        elif name == "expected_utility":
            if not args[0] and outcome == "ok":
                eu_empty = True
            if info.get("total_p") == limit_w and outcome == "ok":
                eu_at_limit = True
            if info.get("total_p") == limit_w + 1 and info.get("sum_refused"):
                eu_past_limit = True
        elif name == "regret" and "d" in info:
            d = from_bits(info["d"])
            rg_d.add("−0.0" if info["d"] == SIGN else "+0.0" if info["d"] == 0 else
                     "+∞" if math.isinf(d) and d > 0 else "−∞" if math.isinf(d) else
                     "positive" if f_cmp(d, ">", 0.0) else "negative")
        elif name == "probability_weighting":
            p, gamma = args
            if "branch" in info:
                pw_branch.add(info["branch"])
                pw_p.add((bits(p), info["branch"]))
                pw_gamma_ok |= bits(gamma) == min_gamma_w and info["branch"] == "formula"
                if outcome == "ok" and info["branch"] == "formula":
                    pw_tk.add(bits(gamma))
            pw_gamma_refused |= bits(gamma) == min_gamma_w - 1 and info.get("gamma_refused", False)
    # Coverage: every fn, each outcome it can have, and the branch points of the docstring above.
    for fn, (_c, _m, errs) in DEC_FNS.items():
        can = {"found", "none"} if fn == DC + "satisfice" else {"ok"} | errs
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
            continue
        if can - seen[fn]:
            fails.append(f"coverage: {fn} has no row for {sorted(can - seen[fn])}")
        if seen[fn] - can:
            fails.append(f"coverage: {fn} returns {sorted(seen[fn] - can)}, which rust-old/src's code cannot")
    for want in (("gain", "ok"), ("loss", "ok"), ("gain", CE), ("loss", CE)):
        if want not in pt_branch:
            fails.append(f"coverage: no prospect_theory_value row on the {want[0]} branch giving {want[1]}")
    for w, what in ((0, "+0.0"), (SIGN, "−0.0")):
        if w not in pt_x:
            fails.append(f"coverage: no prospect_theory_value row with outcome − reference exactly {what}")
    if pt_tk != {"gain", "loss"}:
        fails.append(f"coverage: prospect_theory_value's Ok rows at the TK92 medians take only {sorted(pt_tk)}")
    if not eu_empty:
        fails.append("coverage: no expected_utility row with an empty list")
    if not eu_at_limit:
        fails.append(f"coverage: no accepted expected_utility row whose probabilities sum to exactly {limit_text}")
    if not eu_past_limit:
        fails.append(f"coverage: no expected_utility row refused with a sum one ulp above {limit_text}")
    for what in ("None", "index 0", "a later index", "a tie", "a tie of opposite zeros", "a NaN aspiration",
                 "a NaN option", "a NaN option passed over"):
        if what not in sat:
            fails.append(f"coverage: no satisfice row with {what}")
    for what in ("+0.0", "−0.0", "positive", "negative", "+∞", "−∞"):
        if what not in rg_d:
            fails.append(f"coverage: no regret row whose best − chosen is {what}")
    if pw_branch != {"p == 0", "|p - 1| < EPSILON", "formula"}:
        fails.append(f"coverage: probability_weighting's rows past the checks take only {sorted(pw_branch)}")
    if not pw_gamma_ok:
        fails.append("coverage: no probability_weighting row computed at gamma = PROBABILITY_WEIGHTING_MIN_GAMMA")
    if not pw_gamma_refused:
        fails.append("coverage: no probability_weighting row refused at the f64 just below "
                     "PROBABILITY_WEIGHTING_MIN_GAMMA")
    near_one = {(bits(1.0) - 1, "|p - 1| < EPSILON"): "1 − 2^-53 inside", (bits(1.0) - 2, "formula"): "1 − 2^-52 outside"}
    for key, what in near_one.items():
        if key not in pw_p:
            fails.append(f"coverage: no probability_weighting row at p = {what} the EPSILON test")
    for name in ("TK92_GAMMA_GAINS", "TK92_GAMMA_LOSSES"):
        if bits(DEC[name]) not in pw_tk:
            fails.append(f"coverage: no probability_weighting Ok row at gamma = {name}")
    return fails, f"PROBABILITY_WEIGHTING_MIN_GAMMA, the TK92 medians, f64::EPSILON and `{limit_text}`"


# irt.rs, one fn each, in the same manner: comparisons by f_cmp on the bit patterns, `-x` by neg, every `+ − × ÷`
# exact and rounded once. The private `logistic(x)` is `1.0 / (1.0 + math::exp(-x))`, exp MPFR's. math::sqrt is
# libm's IEEE square root: a candidate from the integer square root of the exact value, proved by sqrt_is_correct's
# bracketing. irt_from_source reads, with lex, the pub fns (so none goes unmodelled), item_information_3pl's
# `if p < <literal>` (rounded once from its exact decimal value) and ItemParameters' fields; the struct's text is proved
# field by field (frame and names from the source, each number by check_float_text), its documents read by
# SerdeModel.struct.

IR = "irt::"
IRT = {}                # filled by check_irt: "floor" (item_information_3pl's literal), "fields" (ItemParameters')


def irt_logistic(x, info):
    """`fn logistic(x: f64) -> f64 { 1.0 / (1.0 + math::exp(-x)) }`; `info["logistic"]` gets (e^-x, 1 + e^-x, result)."""
    e = exp(neg(x))
    s = ieee_add(1.0, e, F64)
    r = ieee_div(1.0, s)
    info.setdefault("logistic", []).append((e, s, r))
    return r


def irt_rasch(ability, difficulty, info):
    v_finite(ability)
    v_finite(difficulty)
    return irt_logistic(ieee_sub(ability, difficulty), info)


def irt_two_pl(ability, difficulty, a, info):
    v_finite(ability)
    v_finite(difficulty)
    v_positive(a)
    return irt_logistic(ieee_mul(a, ieee_sub(ability, difficulty)), info)


def irt_three_pl(ability, difficulty, a, c, info):
    v_finite(ability)
    v_finite(difficulty)
    v_positive(a)
    v_finite(c)
    info["guessing"] = c
    if not (f_cmp(0.0, "<=", c) and f_cmp(c, "<", 1.0)):       # `!(0.0..1.0).contains(&guessing)`: half-open
        info["range_refused"] = True
        raise Refusal(IP)
    p_star = irt_logistic(ieee_mul(a, ieee_sub(ability, difficulty)), info)
    return ieee_add(c, ieee_mul(ieee_sub(1.0, c), p_star), F64)    # `guessing + (1.0 - guessing) * p_star`


def irt_info_2pl(ability, difficulty, a, info):
    p = irt_two_pl(ability, difficulty, a, info)
    # `discrimination * discrimination * p * (1.0 - p)`, left-associative: ((a · a) · p) · (1 − p)
    return finite_result(ieee_mul(ieee_mul(ieee_mul(a, a), p), ieee_sub(1.0, p)))


def irt_info_3pl(ability, difficulty, a, c, info):
    p = irt_three_pl(ability, difficulty, a, c, info)
    info["p"] = p
    if f_cmp(p, "<", IRT["floor"]):                            # `if p < 1e-15 { return Ok(0.0); }`, before any work
        info["branch"] = "shortcut"
        return 0.0
    info["branch"] = "computed"
    ratio = ieee_div(ieee_sub(p, c), ieee_mul(ieee_sub(1.0, c), p))   # `(p - guessing) / ((1.0 - guessing) * p)`
    # `discrimination * discrimination * ratio * ratio * p * (1.0 - p)`, left to right
    v = ieee_mul(ieee_mul(ieee_mul(ieee_mul(ieee_mul(a, a), ratio), ratio), p), ieee_sub(1.0, p))
    return finite_result(v)


def irt_test_info_2pl(ability, items, info):
    v_finite(ability)
    total = 0.0                                                 # `let mut total = 0.0;`: +0.0
    for idx, (difficulty, a) in enumerate(items):
        info["at"] = idx
        total = ieee_add(total, irt_info_2pl(ability, difficulty, a, {}), F64)   # the `?` fires before the `+=`
    return total                                                # no finite_result on the total


def irt_sqrt(x):
    """IEEE sqrt of a positive finite x. x · 2^1074 is an integer n, so √x = √(n · 4^k) / 2^(537 + k); with k making
    n · 4^k at least 2^128, s = isqrt(n · 4^k) has 65+ bits, every rounding midpoint at that scale is an integer, and
    s + ½ (or s, when exact) rounds as √ does. The candidate is then proved by sqrt_is_correct's bracketing."""
    q = Fraction(x) * (1 << 1074)
    assert q.denominator == 1 and q > 0
    n = q.numerator
    k = max(0, (129 - n.bit_length() + 1) // 2)
    big = n << (2 * k)
    s = math.isqrt(big)
    scale = 537 + k
    exact = Fraction(s, 1 << scale) if s * s == big else Fraction(2 * s + 1, 1 << (scale + 1))
    r = round_rational(exact, F64)
    if not sqrt_is_correct(x, r):
        raise AssertionError(f"sqrt({x!r}): the candidate {r!r} fails the bracketing proof")
    return r


def irt_ability_se(t, info):
    v_finite(t)
    if f_cmp(t, "<=", 0.0):                                     # −0.0 <= 0.0 holds
        info["zero_or_less"] = t
        raise Refusal(CE)
    return ieee_div(1.0, irt_sqrt(t))                           # `1.0 / math::sqrt(test_info)`


IRT_FNS = {  # fn: (class, the row's input arity, model, the errors it must show a row for, the errors it can return)
    IR + "rasch_probability": ("C", 2, irt_rasch, {IP}, {IP}),
    IR + "two_pl_probability": ("C", 3, irt_two_pl, {IP}, {IP}),
    IR + "three_pl_probability": ("C", 4, irt_three_pl, {IP}, {IP}),
    IR + "item_information_2pl": ("C", 3, irt_info_2pl, {IP, CE}, {IP, CE}),
    IR + "item_information_3pl": ("C", 4, irt_info_3pl, {IP, CE}, {IP, CE}),
    IR + "test_information_2pl": ("C", None, irt_test_info_2pl, {IP, CE}, {IP, CE}),
    IR + "ability_standard_error": ("B", 1, irt_ability_se, {IP, CE}, {IP, CE}),
    # A row holds the struct's fields in declaration order, then the ability.
    IR + "ItemParameters::probability": ("C", 4, lambda d, a, c, ab, info: irt_three_pl(ab, d, a, c, info), {IP}, {IP}),
    IR + "ItemParameters::information": ("C", 4, lambda d, a, c, ab, info: irt_info_3pl(ab, d, a, c, info), {IP},
                                         {IP, CE}),
}
IRT_JSON = {IR + "ItemParameters::to_json": "A", IR + "ItemParameters::from_json": "A"}


def pub_fns(toks):
    """A module's pub fns, from its library tokens: {name: the token index of its `fn`}, an `impl` block's methods as
    `Type::name`."""
    impls = [(toks[i + 1][1], i + 2, closing_brace(toks, i + 2)) for i in range(len(toks) - 2)
             if toks[i] == ("id", "impl") and toks[i + 1][0] == "id" and toks[i + 2] == ("p", "{")]
    pub = {}
    for k in range(len(toks) - 2):
        if toks[k] == ("id", "pub") and toks[k + 1] == ("id", "fn"):
            owner = [name for name, a, b in impls if a < k < b]
            name = f"{owner[0]}::{toks[k + 2][1]}" if owner else toks[k + 2][1]
            assert name not in pub, f"two pub fns named {name}"
            pub[name] = k + 1
    return pub


def struct_fields(toks, name):
    """`struct <name> { … }`'s fields [(name, type)] in declaration order, from a module's library tokens: serde's
    derives present, no #[serde(...)] on the struct or a field, each type one identifier or one identifier with one
    identifier argument (`Vec<f64>`, returned as that text)."""
    at = [k for k in range(len(toks) - 1) if toks[k] == ("id", "struct") and toks[k + 1] == ("id", name)]
    assert len(at) == 1, f"one `struct {name}`"
    k = at[0]
    check_serde_item(toks, k, f"struct {name}")
    assert toks[k + 2] == ("p", "{"), toks[k + 2]
    j, fields = k + 3, []
    while toks[j] != ("p", "}"):
        if toks[j] == ("p", "#"):
            j, ids = skip_attribute(toks, j)
            assert not (ids and ids[0] == "serde"), "a #[serde(...)] attribute on a field"
            continue
        j += toks[j] == ("id", "pub")
        assert toks[j][0] == "id" and toks[j + 1] == ("p", ":") and toks[j + 2][0] == "id", toks[j:j + 3]
        ty, e = toks[j + 2][1], j + 3
        if toks[e] == ("p", "<"):                                   # one generic argument: `Vec<f64>`
            assert toks[e + 1][0] == "id" and toks[e + 2] == ("p", ">"), f"a field type {toks[j + 2:e + 3]}"
            ty, e = f"{ty}<{toks[e + 1][1]}>", e + 3
        assert toks[e] in (("p", ","), ("p", "}")), f"a field type that is not one identifier: {toks[j:e + 1]}"
        fields.append((toks[j][1], ty))
        j = e + 1 if toks[e] == ("p", ",") else e
    return fields


def irt_from_source(root):
    """From rust-old/src/irt.rs's library code, with lex: the pub fns (`impl` methods as `Type::name`); ItemParameters'
    fields [(name, type)] in declaration order (serde's derives, no #[serde]); and the literal of the one
    `if p < <literal> { return Ok(0.0); }` in item_information_3pl, as (its value rounded once, its text)."""
    toks = library_tokens(root, "irt")
    pub = pub_fns(toks)
    fields = struct_fields(toks, "ItemParameters")
    fn = [i for i in range(len(toks) - 1) if toks[i] == ("id", "fn") and toks[i + 1] == ("id", "item_information_3pl")]
    assert len(fn) == 1, "one `fn item_information_3pl`"
    body = next(i for i in range(fn[0], len(toks)) if toks[i] == ("p", "{"))
    end = closing_brace(toks, body)
    hits = [i for i in range(body, end) if toks[i:i + 3] == [("id", "if"), ("id", "p"), ("p", "<")]]
    assert len(hits) == 1, f"one `if p <` in item_information_3pl, found {len(hits)}"
    h = hits[0]
    lit = toks[h + 3]
    want = [("p", "{"), ("id", "return"), ("id", "Ok"), ("p", "("), ("num", "0.0"), ("p", ")"), ("p", ";"), ("p", "}")]
    assert lit[0] == "num" and toks[h + 4:h + 12] == want, toks[h + 3:h + 12]
    text = lit[1].replace("_", "")
    text = text[:-3] if text.endswith("f64") else text
    return pub, fields, round_rational(Fraction(text), F64), lit[1]


def irt_args(fn, ins):
    """The row's inputs as the model's arguments, or None when they are not the fn's shape: a fixed count of f64s;
    test_information_2pl the ability, `v:n`, then n (difficulty, discrimination) pairs as 2n f64s."""
    arity = IRT_FNS[fn][1]
    if arity is not None:
        return list(ins) if len(ins) == arity and all(isinstance(x, float) for x in ins) else None
    if len(ins) < 2 or not isinstance(ins[0], float) or not (isinstance(ins[1], tuple) and ins[1][0] == "v"):
        return None
    n, rest = ins[1][1], ins[2:]
    if n < 0 or len(rest) != 2 * n or not all(isinstance(x, float) for x in rest):
        return None
    return [ins[0], [(rest[2 * j], rest[2 * j + 1]) for j in range(n)]]


def struct_field_values(fields, ins):
    """The row's inputs split into one value per field, or None when they are not the fields' shape: an f64 or f32 one
    float token, a usize one integer token (an i64), a Vec<f64> its `v:n` then n float tokens (as a list)."""
    kinds = {"f64": float, "f32": float, "usize": int}
    vals, c = [], 0
    for _n, ty in fields:
        if c >= len(ins):
            return None
        x = ins[c]
        if ty == "Vec<f64>":
            if not (isinstance(x, tuple) and x[0] == "v" and x[1] >= 0):
                return None
            elems = ins[c + 1:c + 1 + x[1]]
            if len(elems) != x[1] or not all(isinstance(e, float) for e in elems):
                return None
            vals.append(list(elems))
            c += 1 + x[1]
            continue
        if ty not in kinds or type(x) is not kinds[ty] or ty == "usize" and not -(1 << 63) <= x < 1 << 63:
            return None
        vals.append(x)
        c += 1
    return vals if c == len(ins) else None


def struct_json_fails(k, fields, ins, outs):
    """serde_json's `{"<field>":<value>,…}` for a struct of f64, f32, usize and Vec<f64> fields: the frame and the
    names in declaration order from rust-old/src; an f64 or f32 value's text proved by check_float_text in its own format
    (an f32's input must be a binary32 value); a usize's text its u64's decimal (the token's i64 bits read back); a
    Vec<f64> serde_json's `[e,…]` (`[]` when empty), each element proved as an f64 (a non-finite one `null`)."""
    from urllib.parse import unquote_to_bytes
    vals = struct_field_values(fields, ins)
    if vals is None:
        return [f"line {k}: to_json takes the fields {fields}, the row gives {ins}"]
    if len(outs) != 1 or not isinstance(outs[0], str) or not outs[0].startswith("s:"):
        return [f"line {k}: to_json's output is one s: text, the row gives {outs}"]
    try:
        text = unquote_to_bytes(outs[0][2:]).decode("utf-8")
    except UnicodeDecodeError:
        return [f"line {k}: to_json's text is not UTF-8"]

    def scalar(pos, stops):
        end = pos
        while end < len(text) and text[end] not in stops:
            end += 1
        return text[pos:end], end

    pos = 0
    for idx, ((name, ty), x) in enumerate(zip(fields, vals)):
        head = ("{" if idx == 0 else ",") + '"' + name + '":'      # identifiers: serde_json escapes nothing in them
        if not text.startswith(head, pos):
            return [f"line {k}: {text!r}: expected {head!r} at {pos}"]
        pos += len(head)
        if ty == "Vec<f64>":
            if not text.startswith("[", pos):
                return [f"line {k}: {name}: expected '[' at {pos} in {text!r}"]
            pos += 1
            for j, e in enumerate(x):
                if j > 0:
                    if not text.startswith(",", pos):
                        return [f"line {k}: {name}: expected ',' before element {j} at {pos} in {text!r}"]
                    pos += 1
                part, pos = scalar(pos, ",]")
                why = check_float_text(part, e, "f64")
                if why:
                    return [f"line {k}: {name}[{j}] {e!r} written {part!r}: {why}"]
            if not text.startswith("]", pos):
                return [f"line {k}: {name}: the array does not close after {len(x)} elements in {text!r}"]
            pos += 1
            continue
        part, end = scalar(pos, ",}")
        if ty == "usize":
            why = None if part == str(x & U64) else f"serde_json writes the u64 {x & U64}"
        elif ty == "f32" and not f32_value_ok(x):
            why = "the input is no binary32 value"
        else:
            why = check_float_text(part, x, ty)
        if why:
            return [f"line {k}: {name} {x!r} written {part!r}: {why}"]
        pos = end
    return [] if text[pos:] == "}" else [f"line {k}: {text!r}: the object does not close after the last field"]


def irt_to_json_fails(k, ins, outs):
    """serde_json's `{"<field>":<value>,…}` for ItemParameters (struct_json_fails with its f64 fields)."""
    return struct_json_fails(k, IRT["fields"], ins, outs)


def check_irt(root, rows, notes):
    """Every irt row re-derived, the ADR 0002 row 16 notes placed exactly, and the grid's coverage. Returns (fails,
    documents read, bayan's refusals among them, the source values read: a description)."""
    from urllib.parse import unquote_to_bytes
    fails = []
    pub, fields, floor, floor_text = irt_from_source(root)
    IRT["floor"], IRT["fields"] = floor, fields
    STRUCTS["ItemParameters"] = fields
    if any(ty != "f64" for _n, ty in fields):
        fails.append(f"ItemParameters' fields {fields}: the model reads and writes f64 fields only")
    modelled = {fn[len(IR):] for fn in IRT_FNS}
    if set(pub) != modelled:
        fails.append(f"irt.rs's pub fns {sorted(pub)} differ from the modelled {sorted(modelled)}")
    vnames = [n for n, _ in error_variants(root)]
    for code in (IP, CE):
        if code[2:] not in vnames:
            fails.append(f"{code[2:]} is no BodhError variant in rust-old/src/error.rs")
    seen = {}                         # fn → the set of its outcomes ("ok" or an E: token)
    sat = set()                       # (fn, "exp overflow" | "1 + e rounds to 1"): the logistic's saturations
    i3 = {}                           # item_information_3pl: (p's bits, branch) → the outcome
    g_ok, g_range_refused = set(), set()
    ti = set()
    se_zero = set()
    nonfinite_json = 0
    reads = mapped = 0
    fj = set()
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if fn in IRT_FNS:
            want_cls = IRT_FNS[fn][0]
        elif fn in IRT_JSON:
            want_cls = IRT_JSON[fn]
        else:
            fails.append(f"line {k}: {fn} is not an irt fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        seen.setdefault(fn, set())
        if fn == IR + "ItemParameters::from_json":
            if len(ins) != 1 or not isinstance(ins[0], str) or not ins[0].startswith("s:"):
                fails.append(f"line {k}: from_json takes one s: document, the row gives {ins}")
                continue
            doc = unquote_to_bytes(ins[0][2:])
            want = serde_read("ItemParameters", doc)
            reads += 1
            if not same_tokens(want, outs):
                fails.append(f"line {k}: from_json({doc[:60]!r}) recorded {outs}, model 2 reads {want}")
            if want == ["E:Deserialize"]:
                seen[fn].add("refused")
                bayan = None
            else:
                seen[fn].add("accepted")
                if doc.lstrip(JSON_WS)[:1] == b"[":
                    fj.add("sequence")
                bayan = bayan_refusal(doc)
            if (bayan is not None) != note.startswith("ADR 0002 row 16"):
                fails.append(f"line {k}: from_json({doc[:60]!r}): bayan's refusal {bayan!r}, the note {note[:40]!r}")
            mapped += bayan is not None
            continue
        if note.startswith("ADR 0002"):
            fails.append(f"line {k}: an ADR 0002 note on {fn}: {note[:40]!r}")
        if fn == IR + "ItemParameters::to_json":
            seen[fn].add("ok")
            fails += irt_to_json_fails(k, ins, outs)
            nonfinite_json += any(isinstance(x, float) and not is_finite_b(bits(x)) for x in ins)
            continue
        args = irt_args(fn, ins)
        if args is None:
            fails.append(f"line {k}: {fn}: the inputs {ins} are not its shape")
            continue
        if len(outs) != 1:
            fails.append(f"line {k}: {fn} has {len(outs)} outputs")
            continue
        info = {}
        try:
            want = IRT_FNS[fn][2](*args, info)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        except AssertionError as exc:
            fails.append(f"line {k}: {fn}{tuple(ins)}: {exc}")
            continue
        if not dc_same(want, outs[0]):
            fails.append(f"line {k}: {fn}{tuple(ins)} = {outs[0]!r}, the model gives {want!r}")
        seen[fn].add(outcome)
        for e, s, r in info.get("logistic", []):
            if math.isinf(e) and e > 0 and bits(r) == 0:
                sat.add((fn, "exp overflow"))
            if is_finite_b(bits(e)) and f_cmp(e, ">", 0.0) and bits(s) == bits(1.0) and bits(r) == bits(1.0):
                sat.add((fn, "1 + e rounds to 1"))
        name = fn[len(IR):]
        if name in ("three_pl_probability", "ItemParameters::probability") and "guessing" in info:
            if outcome == "ok":
                g_ok.add((name, bits(info["guessing"])))
            elif info.get("range_refused"):
                g_range_refused.add((name, bits(info["guessing"])))
        if name in ("item_information_3pl", "ItemParameters::information") and "branch" in info:
            i3.setdefault((name, bits(info["p"]), info["branch"]), set()).add(
                outcome if outcome != "ok" else ("+0.0" if bits(want) == 0 else "value"))
        if name == "test_information_2pl":
            if not args[1] and outcome == "ok" and bits(want) == 0:
                ti.add("an empty list giving +0.0")
            if outcome != "ok" and info.get("at", 0) >= 1:
                ti.add(f"a refusal ({outcome}) at a later item")
            if outcome == "ok" and math.isinf(want) and want > 0:
                ti.add("a sum overflowing to +inf")
        if name == "ability_standard_error" and "zero_or_less" in info:
            se_zero.add(bits(info["zero_or_less"]))
    # Coverage: every fn, each outcome it must and can have, and the edges named in the brief above.
    for fn in list(IRT_FNS) + list(IRT_JSON):
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn, (_c, _n, _m, must, can) in IRT_FNS.items():
        missing = ({"ok"} | must) - seen.get(fn, set())
        extra = seen.get(fn, set()) - ({"ok"} | can)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    for fn in ("rasch_probability", "two_pl_probability", "three_pl_probability"):
        for what in ("exp overflow", "1 + e rounds to 1"):
            if (IR + fn, what) not in sat:
                fails.append(f"coverage: no {fn} row whose logistic saturates by {what}")
    # The `p < 1e-15` shortcut: p within 8 ulps below the literal gives Ok(+0.0) untouched, and p exactly at it (which
    # `<` lets through, `<=` would not) is computed.
    fw = bits(floor)
    below = [fw - w for (n, w, b), o in i3.items() if n == "item_information_3pl" and b == "shortcut"
             and 1 <= fw - w <= 8 and o == {"+0.0"}]
    if not below:
        fails.append(f"coverage: no item_information_3pl row with p within 8 ulps below {floor_text} giving Ok(+0.0) "
                     f"by the shortcut")
    if "value" not in i3.get(("item_information_3pl", fw, "computed"), set()):
        fails.append(f"coverage: no item_information_3pl row computed with p exactly {floor_text}")
    for w, what in ((0, "+0.0"), (SIGN, "-0.0"), (bits(1.0) - 1, "the largest f64 below 1")):
        if ("three_pl_probability", w) not in g_ok:
            fails.append(f"coverage: three_pl_probability accepts no row with guessing = {what}")
    if ("three_pl_probability", bits(1.0)) not in g_range_refused:
        fails.append("coverage: three_pl_probability refuses no row at guessing = 1 by the range check")
    for what in ("an empty list giving +0.0", "a sum overflowing to +inf"):
        if what not in ti:
            fails.append(f"coverage: no test_information_2pl row with {what}")
    if not any(w.startswith("a refusal") for w in ti):
        fails.append("coverage: no test_information_2pl row refused at an item after the first")
    for w, what in ((0, "+0.0"), (SIGN, "-0.0")):
        if w not in se_zero:
            fails.append(f"coverage: no ability_standard_error row refused at test_info = {what}")
    if not nonfinite_json:
        fails.append("coverage: no ItemParameters::to_json row with a non-finite field (written null)")
    for what in ("accepted", "refused"):
        if what not in seen.get(IR + "ItemParameters::from_json", set()):
            fails.append(f"coverage: ItemParameters::from_json has no {what} row")
    if "sequence" not in fj:
        fails.append("coverage: ItemParameters::from_json accepts no sequence form [d, a, c]")
    read = (f"ItemParameters' {len(fields)} fields, the pub fns and item_information_3pl's `{floor_text}` read "
            f"independently; p {min(below) if below else '-'} ulps below the `{floor_text}` and exactly at it")
    return fails, reads, mapped, read


# bridge.rs, one fn each, in the same manner: comparisons by f_cmp on the bit patterns, `-x` by neg, `.abs()` by f_abs,
# every `+ − × ÷` exact and rounded once. A usize is the row's i64 token read back as its u64 bits; `n as f64` is
# usize_as_f64; `n1.saturating_add(n2)` is the integer sum capped at 2^64 − 1. math::sqrt is irt_sqrt (the integer
# square root's candidate, proved by bracketing); exp, ln_1p and tanh are MPFR's. `.clamp(0.0, 1.0)` is f64::clamp on
# f_cmp (rust_clamp_b: NaN passes through), math::clamp01 is `x.max(0.0).min(1.0)` by rust_maxmin_safe (NaN to 0).
# bridge_from_source reads, with lex: the pub fns (correlation_to_determination, #[deprecated] in 1.1.0, deliberately
# not carried), EffectSize's variants in declaration order, correlation_effect_size's `r.abs() > <lit>` and its
# `abs_r < <lit>` chain with each arm's category, and f_statistic_to_eta_squared's `denom < <lit>`; each literal is its
# exact decimal value rounded once. The `denom < 1e-15` branch is unreachable: past the early returns f is positive
# and finite and df_within ≥ 1, so num > 0 and denom = num + df_within rounds to at least 1 (or to +∞).

BR = "bridge::"
BRIDGE = {}             # filled by check_bridge: "bound", "chain" [(threshold, its text, variant)], "last", "floor"


def lit_f64(text):
    """A Rust float literal's value: its exact decimal rounded once to binary64."""
    t = text.replace("_", "")
    t = t[:-3] if t.endswith("f64") else t
    q = Fraction(t)
    return 0.0 if q == 0 else round_rational(q, F64)


def rust_clamp_b(x, lo, hi):
    """`f64::clamp`: `assert!(min <= max)`, then `if x < min { x = min; } if x > max { x = max; }`, the comparisons
    IEEE 754's (f_cmp), so a NaN passes through and −0.0 stays −0.0 against a 0.0 bound."""
    assert f_cmp(lo, "<=", hi)
    if f_cmp(x, "<", lo):
        x = lo
    if f_cmp(x, ">", hi):
        x = hi
    return x


def br_d_prime(t, n, info):
    n &= U64
    if n == 0:
        info["branch"] = "n == 0"
        return 0.0
    info["branch"] = "formula"
    return ieee_div(t, irt_sqrt(usize_as_f64(n)))       # `t / math::sqrt(n as f64)`, n as f64 ≥ 1


def br_cohens_d(t, n1, n2, info):
    n1, n2 = n1 & U64, n2 & U64
    if n1 == 0 or n2 == 0 or min(n1 + n2, U64) < 3:    # `n1.saturating_add(n2) < 3`
        info["branch"] = "early"
        return 0.0
    info["branch"] = "formula"
    # `1.0 / n1 as f64 + 1.0 / n2 as f64`: `as` binds tighter than `/`, so (1.0 / (n1 as f64)) + (1.0 / (n2 as f64))
    s = ieee_add(ieee_div(1.0, usize_as_f64(n1)), ieee_div(1.0, usize_as_f64(n2)), F64)
    return ieee_mul(t, irt_sqrt(s))                     # s ≥ 2^-63 > 0: a positive finite sqrt


def br_reliability(p, info):
    return rust_clamp_b(p, 0.0, 1.0)


def br_correlation(r, info):
    v_finite(r)
    if f_cmp(f_abs(r), ">", BRIDGE["bound"]):
        info["range_refused"] = True
        raise Refusal(IP)
    abs_r = f_abs(r)
    category = BRIDGE["last"]
    for threshold, _text, variant in BRIDGE["chain"]:   # `if abs_r < 0.1 { … } else if abs_r < 0.3 { … } …`
        if f_cmp(abs_r, "<", threshold):
            category = variant
            break
    return [ieee_mul(r, r), "e:EffectSize." + category]


def br_loglog(intercept, slope, info):
    return [exp(intercept), neg(slope)]                 # `(math::exp(intercept), -slope)`


def br_smoothing(alpha, info):
    if is_nan_b(bits(alpha)):
        info["branch"] = "NaN"
        return STD[("f64", "NAN")]
    if f_cmp(alpha, "<=", 0.0):
        info["branch"] = "<= 0"
        return STD[("f64", "MAX")]
    if f_cmp(alpha, ">=", 1.0):
        info["branch"] = ">= 1"
        return 0.0
    info["branch"] = "formula"
    # `-1.0 / math::ln_1p(-alpha)`: the literal negated, then divided (unary minus binds tighter than `/`)
    return ieee_div(neg(1.0), mpfr_ref.cr("ln_1p", neg(alpha)))


def br_posterior(p, info):
    if f_cmp(p, ">=", 1.0):
        info["branch"] = ">= 1"
        return STD[("f64", "MAX")]
    if f_cmp(p, "<=", 0.0):
        info["branch"] = "<= 0"
        return 0.0
    info["branch"] = "formula"                          # a NaN falls through both tests to here
    return ieee_div(p, ieee_sub(1.0, p))


def br_odds_ratio(beta, info):
    return exp(beta)


def br_arousal(variance, reference, info):
    w = bits(reference)
    if f_cmp(reference, "<=", 0.0) or not is_finite_b(w):
        info["early"] = "a non-positive reference" if f_cmp(reference, "<=", 0.0) else "a non-finite reference"
        return 0.0
    q = ieee_div(variance, reference)
    return rust_maxmin_safe(False, rust_maxmin_safe(True, q, 0.0), 1.0)    # math::clamp01


def br_valence(z, info):
    return mpfr_ref.cr("tanh", z)


def br_eta(f, df_between, df_within, info):
    df_between, df_within = df_between & U64, df_within & U64
    w = bits(f)
    reasons = [df_within == 0, df_between == 0, is_nan_b(w), f_cmp(f, "<=", 0.0)]
    if any(reasons):
        info["early"] = ("df_within == 0", "df_between == 0", "f is NaN", "f <= 0.0")[reasons.index(True)]
        return 0.0
    if not is_finite_b(w) and not is_nan_b(w):          # f.is_infinite(): here +∞
        info["branch"] = "+inf"
        return 1.0
    num = ieee_mul(f, usize_as_f64(df_between))
    denom = ieee_add(num, usize_as_f64(df_within), F64)
    info["num"] = num
    if f_cmp(denom, "<", BRIDGE["floor"]):
        info["branch"] = "denom floor"
        return 0.0
    info["branch"] = "formula"
    return rust_clamp_b(ieee_div(num, denom), 0.0, 1.0)


BRIDGE_FNS = {  # fn: (class, input kinds, model); only correlation_effect_size returns a Result (InvalidParameter)
    BR + "t_statistic_to_d_prime": ("B", "fi", br_d_prime),
    BR + "t_statistic_to_cohens_d": ("B", "fii", br_cohens_d),
    BR + "variance_explained_to_reliability": ("A", "f", br_reliability),
    BR + "correlation_effect_size": ("B", "f", br_correlation),
    BR + "loglog_regression_to_learning_rate": ("C", "ff", br_loglog),
    BR + "smoothing_alpha_to_stability": ("C", "f", br_smoothing),
    BR + "posterior_to_odds": ("B", "f", br_posterior),
    BR + "logistic_coeff_to_odds_ratio": ("C", "f", br_odds_ratio),
    BR + "variance_to_arousal": ("B", "ff", br_arousal),
    BR + "z_score_to_valence": ("C", "f", br_valence),
    BR + "f_statistic_to_eta_squared": ("B", "fii", br_eta),
}
BR_ERRS = {BR + "correlation_effect_size": {IP}}
BR_ES = BR + "EffectSize::"
BR_JSON = {BR_ES + "to_json": "A", BR_ES + "from_json": "A"}
BR_NOT_CARRIED = "correlation_to_determination"


def bridge_from_source(root):
    """From rust-old/src/bridge.rs's library code, with lex: the pub fns ({name: its `fn` token}) and whether
    correlation_to_determination is #[deprecated]; correlation_effect_size's bound (`if r.abs() > <lit> { return
    Err(BodhError::InvalidParameter(…)) }`), its chain `let category = if abs_r < <lit> { EffectSize::V } else if …
    else { EffectSize::V };` as [(value, text, variant)] and the last arm's variant; and f_statistic_to_eta_squared's
    `if denom < <lit> { return 0.0; }`. Each literal is lit_f64 of its text."""
    toks = library_tokens(root, "bridge")
    pub = pub_fns(toks)

    def body(name):
        b = next(i for i in range(pub[name], len(toks)) if toks[i] == ("p", "{"))
        return b, closing_brace(toks, b)

    def find(name, pat):
        b, e = body(name)
        hits = [i for i in range(b, e) if toks[i:i + len(pat)] == pat]
        assert len(hits) == 1, f"one {' '.join(v for _k, v in pat)} in {name}, found {len(hits)}"
        return hits[0] + len(pat)

    deprecated = BR_NOT_CARRIED in pub and any(
        ids and ids[0] == "deprecated" for ids in attributes_before(toks, pub[BR_NOT_CARRIED]))
    ce = "correlation_effect_size"
    j = find(ce, [("id", "if"), ("id", "r"), ("p", "."), ("id", "abs"), ("p", "("), ("p", ")"), ("p", ">")])
    err = [("p", "{"), ("id", "return"), ("id", "Err"), ("p", "("), ("id", "BodhError"), ("p", "::"),
           ("id", "InvalidParameter")]
    assert toks[j][0] == "num" and toks[j + 1:j + 8] == err, toks[j:j + 8]
    bound = (lit_f64(toks[j][1]), toks[j][1])
    find(ce, [("id", "let"), ("id", "abs_r"), ("p", "="), ("id", "r"), ("p", "."), ("id", "abs"), ("p", "("),
              ("p", ")"), ("p", ";")])
    find(ce, [("id", "Ok"), ("p", "("), ("p", "("), ("id", "r"), ("p", "*"), ("id", "r"), ("p", ","),
              ("id", "category"), ("p", ")"), ("p", ")")])
    j = find(ce, [("id", "let"), ("id", "category"), ("p", "=")])
    arm = lambda i: toks[i:i + 3] == [("p", "{"), ("id", "EffectSize"), ("p", "::")] \
        and toks[i + 3][0] == "id" and toks[i + 4] == ("p", "}")             # noqa: E731
    chain = []
    while True:
        assert toks[j:j + 3] == [("id", "if"), ("id", "abs_r"), ("p", "<")] and toks[j + 3][0] == "num", toks[j:j + 4]
        assert arm(j + 4) and toks[j + 9] == ("id", "else"), toks[j + 4:j + 10]
        chain.append((lit_f64(toks[j + 3][1]), toks[j + 3][1], toks[j + 7][1]))
        j += 10
        if toks[j] != ("id", "if"):
            break
    assert arm(j) and toks[j + 5] == ("p", ";"), toks[j:j + 6]
    last = toks[j + 3][1]
    j = find("f_statistic_to_eta_squared", [("id", "if"), ("id", "denom"), ("p", "<")])
    ret0 = [("p", "{"), ("id", "return"), ("num", "0.0"), ("p", ";"), ("p", "}")]
    assert toks[j][0] == "num" and toks[j + 1:j + 6] == ret0, toks[j:j + 6]
    floor = (lit_f64(toks[j][1]), toks[j][1])
    return pub, deprecated, bound, chain, last, floor


def check_bridge(root, rows, notes):
    """Every bridge row re-derived, the ADR 0002 row 16 notes placed exactly, and the grid's coverage. Returns (fails,
    the source values read and the edges reached: a description)."""
    fails = []
    pub, deprecated, bound, chain, last, floor = bridge_from_source(root)
    variants, _ = unit_enum_from_source(root, "bridge", "EffectSize", None)
    es = UnitEnumRows(BR, "EffectSize", variants, {}, None)
    BRIDGE.update(bound=bound[0], chain=chain, last=last, floor=floor[0])
    modelled = {fn[len(BR):] for fn in BRIDGE_FNS}
    if set(pub) != modelled | {BR_NOT_CARRIED}:
        fails.append(f"bridge.rs's pub fns {sorted(pub)} differ from the modelled {sorted(modelled)} and "
                     f"{BR_NOT_CARRIED}")
    if not deprecated:
        fails.append(f"{BR_NOT_CARRIED} is not #[deprecated] in rust-old/src/bridge.rs, so it would have to be carried")
    if [v for _x, _t, v in chain] + [last] != variants:
        fails.append(f"correlation_effect_size's categories {[v for _x, _t, v in chain] + [last]} are not EffectSize's "
                     f"variants {variants} in order")
    if any(not f_cmp(a[0], "<", b[0]) for a, b in zip(chain, chain[1:])):
        fails.append(f"correlation_effect_size's thresholds {[t for _x, t, _v in chain]} do not increase")
    if IP[2:] not in [n for n, _ in error_variants(root)]:
        fails.append(f"{IP[2:]} is no BodhError variant in rust-old/src/error.rs")
    seen = {}                         # fn → the set of its outcomes ("ok", an E: token; "row" for the JSON fns)
    counts = {}                       # (fn, argument index) → the u64 counts its rows take
    cd = set()                        # t_statistic_to_cohens_d's (t's bits, n1, n2)
    ce_bits, ce_refused = set(), set()
    branches = {}                     # fn → the branches its rows take
    eta_overflow, eta_floor = [], 0
    edge_bits = {}                    # smoothing_alpha_to_stability, posterior_to_odds: the inputs' bits
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if BR_NOT_CARRIED in fn:
            fails.append(f"line {k}: {fn}: {BR_NOT_CARRIED} is deprecated in 1.1.0 and not carried")
            continue
        if fn in BRIDGE_FNS:
            want_cls = BRIDGE_FNS[fn][0]
        elif fn in BR_JSON:
            want_cls = BR_JSON[fn]
        else:
            fails.append(f"line {k}: {fn} is not a bridge fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        seen.setdefault(fn, set())
        if fn in BR_JSON:
            seen[fn].add("row")
            if len(outs) != 1:
                fails.append(f"line {k}: {fn} has {len(outs)} outputs")
                continue
            fails += es.check(k, fn, ins, outs, note)
            continue
        if note.startswith("ADR 0002"):
            fails.append(f"line {k}: an ADR 0002 note on {fn}: {note[:40]!r}")
        _c, sig, model = BRIDGE_FNS[fn]
        kinds = "".join("f" if isinstance(x, float) else "i" if isinstance(x, int) else "?" for x in ins)
        if kinds != sig or any(isinstance(x, int) and not -(1 << 63) <= x < 1 << 63 for x in ins):
            fails.append(f"line {k}: {fn} takes {sig} (a usize for i), the row gives {ins}")
            continue
        info = {}
        try:
            want = model(*ins, info)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        want = want if isinstance(want, list) else [want]
        if not same_tokens(want, outs) or any(type(a) is not type(b) for a, b in zip(want, outs)):
            fails.append(f"line {k}: {fn}{tuple(ins)} = {outs}, the model gives {want}")
        seen[fn].add(outcome)
        name = fn[len(BR):]
        for idx, x in enumerate(ins):
            if isinstance(x, int):
                counts.setdefault((name, idx), set()).add(x & U64)
        if "branch" in info:
            branches.setdefault(name, set()).add(info["branch"])
        if "early" in info:
            branches.setdefault(name, set()).add("early: " + info["early"])
        if name == "t_statistic_to_cohens_d":
            cd.add((bits(ins[0]), ins[1] & U64, ins[2] & U64))
        elif name == "correlation_effect_size":
            ce_bits.add(bits(ins[0]))
            if outcome != "ok":
                ce_refused.add("NaN" if is_nan_b(bits(ins[0])) else "±∞" if not is_finite_b(bits(ins[0]))
                               else "|r| > bound" if info.get("range_refused") else "?")
        elif name in ("smoothing_alpha_to_stability", "posterior_to_odds"):
            edge_bits.setdefault(name, set()).add(bits(ins[0]))
            if name == "posterior_to_odds" and is_nan_b(bits(ins[0])):
                branches[name].add("a NaN")
        elif name == "f_statistic_to_eta_squared" and info.get("branch") in ("formula", "denom floor"):
            num = info["num"]
            if math.isinf(num) and num > 0:
                eta_overflow.append(want[0])
            eta_floor += info["branch"] == "denom floor"
    # Coverage: every fn, each outcome it can have, and the edges named in the brief.
    for fn in list(BRIDGE_FNS) + list(BR_JSON):
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn in BRIDGE_FNS:
        can = {"ok"} | BR_ERRS.get(fn, set())
        if can - seen.get(fn, set()):
            fails.append(f"coverage: {fn} has no row for {sorted(can - seen.get(fn, set()))}")
        if seen.get(fn, set()) - can:
            fails.append(f"coverage: {fn} returns {sorted(seen[fn] - can)}, which rust-old/src's code cannot")
    big = 1 << 63
    for name, idx in (("t_statistic_to_d_prime", 1), ("f_statistic_to_eta_squared", 1),
                      ("f_statistic_to_eta_squared", 2)):
        got = counts.get((name, idx), set())
        for what, ok in (("0", 0 in got), ("at or past 2^63", any(n >= big for n in got)), ("2^64 - 1", U64 in got)):
            if not ok:
                fails.append(f"coverage: no {name} row with argument {idx + 1} (a usize) {what}")
    if (bits(1.0), U64, 1) not in cd:
        fails.append("coverage: no t_statistic_to_cohens_d(1.0, usize::MAX, 1) row (1.1.0's saturating_add test)")
    if not any(n1 == 1 and n2 == 1 for _t, n1, n2 in cd):
        fails.append("coverage: no t_statistic_to_cohens_d row with n1 = n2 = 1 (n1 + n2 < 3)")
    edges = [(x, t) for x, t, _v in chain] + [bound]
    for x, text in edges:
        for w in (bits(x) - 1, bits(x), bits(x) + 1):
            for s, sign in ((0, "+"), (SIGN, "-")):
                if w | s not in ce_bits:
                    d = {bits(x) - 1: "one ulp below ", bits(x): "", bits(x) + 1: "one ulp above "}[w]
                    fails.append(f"coverage: no correlation_effect_size row at r = {sign}({d}{text})")
    for what in ("NaN", "|r| > bound"):
        if what not in ce_refused:
            fails.append(f"coverage: correlation_effect_size refuses no row for {what}")
    want_branches = {
        "smoothing_alpha_to_stability": {"NaN", "<= 0", ">= 1", "formula"},
        "posterior_to_odds": {">= 1", "<= 0", "formula", "a NaN"},
        "variance_to_arousal": {"early: a non-positive reference", "early: a non-finite reference"},
        "f_statistic_to_eta_squared": {"early: df_within == 0", "early: df_between == 0", "early: f is NaN",
                                       "early: f <= 0.0", "+inf", "formula"},
        "t_statistic_to_d_prime": {"n == 0", "formula"},
        "t_statistic_to_cohens_d": {"early", "formula"},
    }
    for name, want in want_branches.items():
        if want - branches.get(name, set()):
            fails.append(f"coverage: {name} has no row for {sorted(want - branches.get(name, set()))}")
    # The branch points at 0 and 1 (port plan §2 item 2): ±0, the least subnormal either side, 1 and an ulp around it.
    one = bits(1.0)
    for name in ("smoothing_alpha_to_stability", "posterior_to_odds"):
        for w, what in ((0, "+0.0"), (SIGN, "-0.0"), (1, "+5e-324"), (SIGN | 1, "-5e-324"), (one - 1, "1 - 2^-53"),
                        (one, "1.0"), (one + 1, "1 + 2^-52")):
            if w not in edge_bits.get(name, set()):
                fails.append(f"coverage: no {name} row at {what}")
    if not eta_overflow:
        fails.append("coverage: no f_statistic_to_eta_squared row whose f · df_between overflows to +inf")
    overflow_result = sorted({"NaN" if x != x else repr(x) for x in eta_overflow})
    fails += es.coverage()
    read = (f"EffectSize's {len(variants)} variants, correlation_effect_size's `> {bound[1]}` and "
            f"`< {' / '.join(t for _x, t, _v in chain)}`, eta squared's `< {floor[1]}` read independently; "
            f"{es.reads} documents re-read by model 2, {es.mapped} of them bayan's whole-document refusals; "
            f"f · df_between overflowing in {len(eta_overflow)} rows gives {', '.join(overflow_result) or '-'}; "
            f"`denom < {floor[1]}` taken by {eta_floor} rows")
    return fails, read


# cognition.rs, one fn each, in the same manner: comparisons by f_cmp on the bit patterns, `-x` by neg, every `+ − × ÷`
# exact and rounded once, exp MPFR's. A usize is the row's i64 token read back as its u64 bits: `n as f64` is
# usize_as_f64, `saturating_add` the integer sum capped at 2^64 − 1. WorkingMemory's f32 load travels as the f64 it
# widens to, which is `f64::from(f32)` exactly; `math::clamp01` is `x.max(0.0).min(1.0)` by rust_maxmin_safe (NaN to
# 0), `.clamp(0.0, 1.0)` rust_clamp_b (NaN passes, −0.0 stays). attention_bottleneck's stable descending `sort_by` is
# modelled by counting, not sorting: an index's place is the number of saliences strictly greater, plus the number of
# equal ones (−0.0 equal to +0.0) at lower indices. cognition_from_source reads, with lex: the pub fns, the two structs'
# fields (serde's derives, no #[serde]) and each `impl Default` literal, rounded once to its field's type; to_json is
# proved field by field (struct_json_fails: an f32 by f32's shortest digits), from_json read by SerdeModel.struct.

CG = "cognition::"
COG = {}                # filled by check_cognition: "fields" {struct: [(name, type)]}, "defaults" {struct: [values]}


def math_clamp01(x):
    """math::clamp01: `x.max(0.0).min(1.0)`, so a NaN becomes 0.0."""
    return rust_maxmin_safe(False, rust_maxmin_safe(True, x, 0.0), 1.0)


def u64_token(u):
    """A u64 as the golden i64 token with the same bits."""
    return u - (1 << 64) if u >= 1 << 63 else u


def lit_typed(text, ty, negated):
    """A Rust literal's value in its field's type: a usize the integer, an f64 or f32 its exact decimal rounded once to
    that format (an f32 literal straight to binary32, never through f64); a leading `-` is Rust's unary minus."""
    t = text.replace("_", "")
    for suf in ("usize", "f64", "f32"):
        if t.endswith(suf):
            assert suf == ty, f"a {suf} literal for a {ty} field"
            t = t[: -len(suf)]
    if ty == "usize":
        assert t.isdigit() and not negated, f"not a usize literal: {text}"
        return int(t)
    q = Fraction(t)
    x = 0.0 if q == 0 else round_rational(q, F32 if ty == "f32" else F64)
    return neg(x) if negated else x


def default_from_source(toks, name, fields):
    """The field values of `impl Default for <name> { fn default() -> Self { Self { <field>: <literal>, … } } }`, in
    the struct's declaration order, each literal by lit_typed; every field named once, nothing else in the impl."""
    head = [("id", "impl"), ("id", "Default"), ("id", "for"), ("id", name), ("p", "{")]
    hits = [i for i in range(len(toks) - 5) if toks[i:i + 5] == head]
    assert len(hits) == 1, f"one `impl Default for {name}`"
    i = hits[0] + 4
    end = closing_brace(toks, i)
    sig = [("id", "fn"), ("id", "default"), ("p", "("), ("p", ")"), ("p", "-"), ("p", ">"), ("id", "Self"), ("p", "{"),
           ("id", "Self"), ("p", "{")]
    assert toks[i + 1:i + 11] == sig, toks[i + 1:i + 11]
    j, vals = i + 11, {}
    while toks[j] != ("p", "}"):
        assert toks[j][0] == "id" and toks[j + 1] == ("p", ":"), toks[j:j + 2]
        fname, j = toks[j][1], j + 2
        negated = toks[j] == ("p", "-")
        j += negated
        assert toks[j][0] == "num", f"{name}::default's {fname} is not a literal: {toks[j]}"
        assert fname not in vals, f"{fname} twice in {name}::default"
        vals[fname] = (toks[j][1], negated)
        j += 1
        if toks[j] == ("p", ","):
            j += 1
    assert toks[j:j + 3] == [("p", "}")] * 3 and j + 2 == end, f"more than `Self {{ … }}` in {name}::default"
    assert sorted(vals) == sorted(f for f, _ in fields), (sorted(vals), fields)
    return [lit_typed(vals[f][0], ty, vals[f][1]) for f, ty in fields]


def cognition_from_source(root):
    """From rust-old/src/cognition.rs's library code, with lex: the pub fns; the structs (every `struct` and no `enum`)
    with their fields; and each struct's Default values."""
    toks = library_tokens(root, "cognition")
    pub = pub_fns(toks)
    names = [toks[k + 1][1] for k in range(len(toks) - 1) if toks[k] == ("id", "struct")]
    enums = [toks[k + 1][1] for k in range(len(toks) - 1) if toks[k] == ("id", "enum")]
    fields = {n: struct_fields(toks, n) for n in names}
    defaults = {n: default_from_source(toks, n, fields[n]) for n in names}
    return pub, fields, defaults, enums


def cg_total_capacity(a, b, _load, info):
    """`phonological_loop_capacity.saturating_add(visuospatial_capacity)` on the u64s (the load is not read)."""
    s = (a & U64) + (b & U64)
    info["saturated"] = s > U64
    return s if s <= U64 else U64


def cg_available_capacity(a, b, load, info):
    total = usize_as_f64(cg_total_capacity(a, b, load, info))   # `self.total_capacity() as f64`
    clamped = math_clamp01(load)                                # `math::clamp01(f64::from(load))`, the widening exact
    info["load"] = load
    return ieee_mul(total, ieee_sub(1.0, clamped))              # `total * (1.0 - load)`


def cg_speed_ratio(s1, s2, info):
    if f_cmp(s1, "==", 0.0):                                    # −0.0 == 0.0 holds
        info["branch"] = "system1 == 0"
        return STD[("f64", "INFINITY")]
    info["branch"] = "divide"
    return ieee_div(s2, s1)


def cg_cognitive_load(pairs, capacity, info):
    v_positive(capacity)                                        # before any pair
    total = 0.0                                                 # `let mut total = 0.0;`: +0.0
    for intrinsic, extraneous in pairs:
        v_non_negative(intrinsic)
        v_non_negative(extraneous)
        total = ieee_add(total, ieee_add(intrinsic, extraneous, F64), F64)     # the pair's sum first, then `+=`
    info["total"] = total
    return finite_result(ieee_div(total, capacity))


def cg_attention_bottleneck(saliences, capacity, info):
    for s in saliences:                                         # `salience[i] must be finite`, first failure wins
        if not is_finite_b(bits(s)):
            raise Refusal(IP)
    n = len(saliences)
    keys = [order_key(s) for s in saliences]
    placed = [None] * n
    for i in range(n):
        # Its place in a stable sort by `b.1.partial_cmp(&a.1)` (descending): the saliences strictly greater, then
        # the equal ones (bit patterns may differ: ±0) at lower indices.
        at = sum(1 for kj in keys if kj > keys[i]) + sum(1 for kj in keys[:i] if kj == keys[i])
        assert placed[at] is None, "two indices counted to one place"
        placed[at] = i
    keep = min(capacity & U64, n)                               # `truncate(capacity)`
    info["order"], info["keep"] = placed, keep
    return [("v", keep)] + placed[:keep]


def cg_nback_accuracy(n, capacity, decay, info):
    n &= U64
    if n == 0:
        raise Refusal(IP)
    v_positive(capacity)
    v_non_negative(decay)
    nf = usize_as_f64(n)
    q = ieee_div(capacity, nf)                                  # `capacity / n as f64`: `as` binds first
    info["q"] = q
    factor = rust_maxmin_safe(False, q, 1.0)                    # `.min(1.0)`
    penalty = exp(ieee_mul(neg(decay), ieee_sub(nf, 1.0)))     # `-decay * (n as f64 - 1.0)`: unary minus first
    return rust_clamp_b(ieee_mul(factor, penalty), 0.0, 1.0)


def cg_complex_span_capacity(storage, demand, efficiency, info):
    v_positive(storage)
    v_finite(demand)
    v_finite(efficiency)
    d = rust_clamp_b(demand, 0.0, 1.0)
    e = rust_clamp_b(efficiency, 0.0, 1.0)
    return ieee_mul(ieee_mul(storage, ieee_sub(1.0, d)), e)    # `storage * (1.0 - demand) * eff`, left to right


def cg_updating_cost(base_rt, switch_cost, n_updates, interference, similarity, info):
    v_positive(base_rt)
    v_non_negative(switch_cost)
    v_non_negative(interference)
    v_finite(similarity)
    sim = rust_clamp_b(similarity, 0.0, 1.0)
    # `base_rt + switch_cost * n_updates as f64 + interference * sim`: (base + (switch · n)) + (interference · sim)
    rt = ieee_add(ieee_add(base_rt, ieee_mul(switch_cost, usize_as_f64(n_updates & U64)), F64),
                  ieee_mul(interference, sim), F64)
    return finite_result(rt)


COG_FNS = {  # fn: (class, input shape, model, the error variants it can return)
    CG + "WorkingMemory::total_capacity": ("A", "WorkingMemory", cg_total_capacity, set()),
    CG + "WorkingMemory::available_capacity": ("B", "WorkingMemory", cg_available_capacity, set()),
    CG + "DualProcess::speed_ratio": ("B", "DualProcess", cg_speed_ratio, set()),
    CG + "cognitive_load": ("B", "pairs", cg_cognitive_load, {IP, CE}),
    CG + "attention_bottleneck": ("A", "list", cg_attention_bottleneck, {IP}),
    CG + "nback_accuracy": ("C", "iff", cg_nback_accuracy, {IP}),
    CG + "complex_span_capacity": ("B", "fff", cg_complex_span_capacity, {IP}),
    CG + "updating_cost": ("B", "ffiff", cg_updating_cost, {IP, CE}),
}
COG_STRUCTS = ("WorkingMemory", "DualProcess")
COG_JSON = {CG + f"{s}::{m}": "A" for s in COG_STRUCTS for m in ("default", "to_json", "from_json")}
COG_USIZE_ARG = {CG + "attention_bottleneck": -1, CG + "nback_accuracy": 0, CG + "updating_cost": 2}   # row 8's


def cg_args(fn, ins):
    """The row's inputs as the model's arguments, or None when they are not the fn's shape: a struct method takes the
    struct's fields in declaration order (a usize an i64 token, an f32 a binary32 value); cognitive_load `v:n`, n pairs
    as 2n f64s, then the capacity; attention_bottleneck `v:n`, n f64s, then the capacity (a usize); else the kinds
    given."""
    shape = COG_FNS[fn][1]
    is_f = lambda x: isinstance(x, float)                                       # noqa: E731
    is_i = lambda x: type(x) is int and -(1 << 63) <= x < 1 << 63              # noqa: E731
    if shape in COG_STRUCTS:
        fields = COG["fields"][shape]
        ok = len(ins) == len(fields) and all(
            is_i(x) if ty == "usize" else is_f(x) and (ty == "f64" or f32_value_ok(x)) for (_n, ty), x in zip(fields, ins))
        return list(ins) if ok else None
    if shape in ("pairs", "list"):
        if not ins or not (isinstance(ins[0], tuple) and ins[0][0] == "v") or ins[0][1] < 0:
            return None
        n, rest = ins[0][1], ins[1:]
        if shape == "pairs":
            if len(rest) != 2 * n + 1 or not all(is_f(x) for x in rest):
                return None
            return [[(rest[2 * j], rest[2 * j + 1]) for j in range(n)], rest[-1]]
        if len(rest) != n + 1 or not all(is_f(x) for x in rest[:n]) or not is_i(rest[n]):
            return None
        return [rest[:n], rest[n]]
    if len(ins) != len(shape) or not all(is_f(x) if c == "f" else is_i(x) for c, x in zip(shape, ins)):
        return None
    return list(ins)


def cg_same(want, got):
    """Token lists equal by kind and value: f64 bits (any NaN for any NaN), integers, `v:` lengths, `E:` variants."""
    return len(want) == len(got) and all(dc_same(a, b) for a, b in zip(want, got))


# bhava 2.1.0's pass-through calls (port plan §2 item 8): a `bhava: <call>; ` note sits on the bodh fn bhava's call
# reaches, with the inputs as bhava gives them (it applies no arithmetic before these four). The emotion and social
# shapes are checked in their modules (EM_BHAVA; kelley_attribution).
PASS_BHAVA = {
    "base_level_activation": "memory::base_level_activation",   # ages in seconds, decay 0.5
    "retrieval_probability": "memory::retrieval_probability",   # noise 0.4, activation and threshold finite
    "cognitive_load": "cognition::cognitive_load",
    "trait_reliability": "psychometrics::cronbachs_alpha",      # f32 scores
}


def is_f32(x):
    """x is a binary32 value widened (NaN included)."""
    if x != x:
        return True
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0] == x
    except OverflowError:
        return False


def bhava_pass(k, fn, ins, note, counts):
    """The fails of a `bhava: <call>; <description>` note on fn's row; counts[call] goes up by one."""
    if "; " not in note:
        return [f"line {k}: the bhava note {note[:50]!r} has no description of its call"]
    call, rest = note[len("bhava: "):].split("; ", 1)
    if PASS_BHAVA.get(call) != fn:
        return [f"line {k}: the note's bhava call {call!r} does not reach {fn}"]
    if not rest.startswith(fn + "("):
        return [f"line {k}: the bhava note's description {rest[:40]!r} is not of the {fn} call"]
    counts[call] = counts.get(call, 0) + 1
    floats = [x for x in ins if isinstance(x, float)]
    if call == "base_level_activation" and (not floats or bits(floats[-1]) != bits(0.5)
                                             or any(not (is_finite_b(bits(t)) and t > 0.0) for t in floats[:-1])):
        return [f"line {k}: a bhava base_level_activation row whose ages are not positive and finite, or decay not "
                f"0.5: {ins}"]
    if call == "retrieval_probability" and (len(floats) != 3 or bits(floats[2]) != bits(0.4)
                                             or not all(is_finite_b(bits(x)) for x in floats[:2])):
        return [f"line {k}: a bhava retrieval_probability row with a non-finite input or noise not 0.4: {ins}"]
    if call == "trait_reliability" and not all(is_f32(x) for x in floats):
        return [f"line {k}: a bhava trait_reliability row with a score that is no f32: {ins}"]
    return []


def bhava_coverage(module, counts):
    """(the coverage fails, a description) of the pass-through calls whose fn is in module."""
    calls = [c for c, fn in PASS_BHAVA.items() if fn.startswith(module + "::")]
    fails = [f"coverage: no `bhava: {c}` row" for c in calls if not counts.get(c)]
    return fails, ", ".join(f"{counts.get(c, 0)} bhava {c}" for c in calls)


def check_cognition(root, rows, notes):
    """Every cognition row re-derived, the ADR 0002 row 8 and row 16 notes placed exactly, and the grid's coverage.
    Returns (fails, the source values read and the edges reached: a description)."""
    from urllib.parse import unquote_to_bytes
    fails = []
    pub, fields, defaults, enums = cognition_from_source(root)
    COG["fields"], COG["defaults"] = fields, defaults
    if sorted(fields) != sorted(COG_STRUCTS) or enums:
        fails.append(f"cognition.rs's structs {sorted(fields)} and enums {enums} differ from the modelled "
                     f"{list(COG_STRUCTS)} and none")
        return fails, "-"
    for s, fl in fields.items():
        STRUCTS[s] = fl
        if any(ty not in ("f64", "f32", "usize") for _n, ty in fl):
            fails.append(f"{s}'s fields {fl}: the model reads and writes f64, f32 and usize fields only")
    modelled = {fn[len(CG):] for fn in COG_FNS}
    if set(pub) != modelled:
        fails.append(f"cognition.rs's pub fns {sorted(pub)} differ from the modelled {sorted(modelled)}")
    vnames = [n for n, _ in error_variants(root)]
    for code in (IP, CE):
        if code[2:] not in vnames:
            fails.append(f"{code[2:]} is no BodhError variant in rust-old/src/error.rs")
    seen = {}                         # fn → its outcomes ("ok", an E: token; "accepted" / "refused" for from_json)
    adr8 = reads = mapped = 0
    big8 = set()                      # the fns with a row whose usize is at or past 2^63
    wm = set()                        # WorkingMemory: "saturated", the load edges
    ab = set()                        # attention_bottleneck's edges
    nb_q = set()                      # nback_accuracy's capacity / n, bits, in Ok rows
    edges = set()                     # other edges: (fn, what)
    nonfinite_json, sequence_json = set(), set()
    bhava = {}
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if note.startswith("bhava: "):
            fails += bhava_pass(k, fn, ins, note, bhava)
        if fn in COG_FNS:
            want_cls = COG_FNS[fn][0]
        elif fn in COG_JSON:
            want_cls = COG_JSON[fn]
        else:
            fails.append(f"line {k}: {fn} is not a cognition fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        seen.setdefault(fn, set())
        struct, _, method = fn[len(CG):].rpartition("::")
        if method == "from_json":
            if len(ins) != 1 or not isinstance(ins[0], str) or not ins[0].startswith("s:"):
                fails.append(f"line {k}: from_json takes one s: document, the row gives {ins}")
                continue
            doc = unquote_to_bytes(ins[0][2:])
            want = serde_read(struct, doc)
            reads += 1
            if not cg_same(want, outs):
                fails.append(f"line {k}: {fn}({doc[:60]!r}) recorded {outs}, model 2 reads {want}")
            if want == ["E:Deserialize"]:
                seen[fn].add("refused")
                bayan = None
            else:
                seen[fn].add("accepted")
                if doc.lstrip(JSON_WS)[:1] == b"[":
                    sequence_json.add(struct)
                bayan = bayan_refusal(doc)
            if (bayan is not None) != note.startswith("ADR 0002 row 16"):
                fails.append(f"line {k}: {fn}({doc[:60]!r}): bayan's refusal {bayan!r}, the note {note[:40]!r}")
            mapped += bayan is not None
            continue
        # ADR 0002 row 8: exactly the rows of the three fallible fns whose usize argument is at or past 2^63.
        at = COG_USIZE_ARG.get(fn)
        big = at is not None and len(ins) > (at if at >= 0 else 0) and type(ins[at]) is int and ins[at] & U64 >= 1 << 63
        if big != note.startswith("ADR 0002 row 8") or note.startswith("ADR 0002 row 16"):
            fails.append(f"line {k}: {fn}{tuple(ins)}: usize ≥ 2^63 is {big}, the note {note[:40]!r}")
        adr8 += big
        if big:
            big8.add(fn)
        if method == "default":
            seen[fn].add("ok")
            if ins:
                fails.append(f"line {k}: {fn} takes no input, the row gives {ins}")
            elif not cg_same(defaults[struct], outs):
                fails.append(f"line {k}: {fn}() = {outs}, rust-old/src's impl Default gives {defaults[struct]}")
            continue
        if method == "to_json":
            seen[fn].add("ok")
            fails += struct_json_fails(k, fields[struct], ins, outs)
            if any(isinstance(x, float) and not is_finite_b(bits(x)) for x in ins):
                nonfinite_json.add(struct)
            continue
        args = cg_args(fn, ins)
        if args is None:
            fails.append(f"line {k}: {fn}: the inputs {ins} are not its shape")
            continue
        info = {}
        try:
            want = COG_FNS[fn][2](*args, info)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        except AssertionError as exc:
            fails.append(f"line {k}: {fn}{tuple(ins)}: {exc}")
            continue
        if fn == CG + "WorkingMemory::total_capacity":
            want = u64_token(want)
        want = want if isinstance(want, list) else [want]
        if not cg_same(want, outs):
            fails.append(f"line {k}: {fn}{tuple(ins)} = {outs}, the model gives {want}")
        seen[fn].add(outcome)
        name = fn[len(CG):]
        if name.startswith("WorkingMemory::"):
            if info.get("saturated"):
                wm.add(f"{method}: a sum past 2^64 - 1")
            if "load" in info:
                x = info["load"]
                wm.add("a NaN load" if x != x else "a load below 0" if f_cmp(x, "<", 0.0)
                       else "a load above 1" if f_cmp(x, ">", 1.0) else "a load in [0, 1]")
        elif name == "DualProcess::speed_ratio":
            edges.add((name, info["branch"] + (" (-0.0)" if bits(args[0]) == SIGN else "")))
        elif name == "attention_bottleneck" and outcome == "ok":
            sal, cap = args
            order, keep = info["order"], info["keep"]
            if not sal:
                ab.add("an empty list")
            if cap == 0 and sal:
                ab.add("capacity 0 with a non-empty list")
            if cap & U64 >= len(sal) and sal:
                ab.add("capacity ≥ n")
            if 0 < keep < len(sal):
                ab.add("a cut")
            for p in range(len(order) - 1):
                i, j = order[p], order[p + 1]
                if order_key(sal[i]) == order_key(sal[j]):
                    where = "kept" if p + 1 < keep else "across the cut" if p + 1 == keep else "dropped"
                    if bits(sal[i]) == bits(sal[j]):
                        ab.add(f"an equal tie {where}")
                    else:
                        ab.add(f"{'−0.0 before +0.0' if bits(sal[i]) == SIGN else '+0.0 before −0.0'} {where}")
        elif name == "attention_bottleneck":
            ab.add("a non-finite salience refused")
        elif name == "nback_accuracy" and outcome == "ok":
            nb_q.add(bits(info["q"]))
        elif name == "complex_span_capacity" and outcome == "ok" and bits(want[0]) == SIGN:
            edges.add((name, "a −0.0 result"))
        elif name == "cognitive_load" and outcome == "ok" and not args[0]:
            edges.add((name, "an empty list"))
    # Coverage: every fn, each outcome it can have, and the edges named in the brief.
    for fn in list(COG_FNS) + list(COG_JSON):
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn, (_c, _s, _m, errs) in COG_FNS.items():
        missing = ({"ok"} | errs) - seen.get(fn, set())
        extra = seen.get(fn, set()) - ({"ok"} | errs)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    for what in ("total_capacity: a sum past 2^64 - 1", "available_capacity: a sum past 2^64 - 1", "a NaN load",
                 "a load below 0", "a load above 1", "a load in [0, 1]"):
        if what not in wm:
            fails.append(f"coverage: no WorkingMemory row with {what}")
    for what in ("an empty list", "capacity 0 with a non-empty list", "capacity ≥ n", "a cut", "an equal tie kept",
                 "an equal tie across the cut", "−0.0 before +0.0 kept", "+0.0 before −0.0 kept",
                 "a non-finite salience refused"):
        if what not in ab:
            fails.append(f"coverage: no attention_bottleneck row with {what}")
    one = bits(1.0)
    for w, what in ((one - 1, "1 - 2^-53"), (one, "exactly 1"), (one + 1, "1 + 2^-52")):
        if w not in nb_q:
            fails.append(f"coverage: no nback_accuracy Ok row with capacity / n {what}")
    for fn in COG_USIZE_ARG:
        if fn not in big8:
            fails.append(f"coverage: no {fn} row with a usize at or past 2^63")
    for what in (("DualProcess::speed_ratio", "system1 == 0"), ("DualProcess::speed_ratio", "system1 == 0 (-0.0)"),
                 ("DualProcess::speed_ratio", "divide"), ("complex_span_capacity", "a −0.0 result"),
                 ("cognitive_load", "an empty list")):
        if what not in edges:
            fails.append(f"coverage: no {what[0]} row with {what[1]}")
    for s in COG_STRUCTS:
        if s not in nonfinite_json:
            fails.append(f"coverage: no {s}::to_json row with a non-finite field (written null)")
        for what in ("accepted", "refused"):
            if what not in seen.get(CG + f"{s}::from_json", set()):
                fails.append(f"coverage: {s}::from_json has no {what} row")
        if s not in sequence_json:
            fails.append(f"coverage: {s}::from_json accepts no sequence form")
    shown = "; ".join(f"{s} {', '.join(f'{n}: {t}' for n, t in fields[s])} default "
                      f"({', '.join(repr(v) for v in defaults[s])})" for s in COG_STRUCTS)
    bfails, bread = bhava_coverage("cognition", bhava)
    fails += bfails
    read = (f"the pub fns, {shown} read independently; {reads} documents re-read by model 2, {mapped} of them bayan's "
            f"whole-document refusals; {adr8} usize rows past 2^63 noted as ADR 0002 row 8; {bread}")
    return fails, read


# memory.rs, one fn each, in the same manner: comparisons by f_cmp on the bit patterns, `-x` by neg, every `+ − × ÷`
# exact and rounded once, exp / ln / powf MPFR's. `f64::max` is rust_maxmin_safe (equal operands give the second),
# `.clamp(0.0, 1.0)` rust_clamp_b (NaN passes, −0.0 stays). base_level_activation sums `powf(t, -decay)` from the
# literal +0.0 and takes `ln(sum)` only when `sum.is_finite() && sum >= f64::MIN_POSITIVE`; otherwise the private
# base_level_log_space: m by `.fold(f64::NEG_INFINITY, f64::max)` (the accumulator first, the element second), the
# scaled terms `exp(-decay * ln(t) - m)` summed by Iterator::sum (rust_sum: from −0.0), `m + ln(scaled)` through
# finite_result. memory_from_source reads, with lex: the pub fns, the structs and enums, ChunkHistory's field (a
# Vec<f64>), ProcessingLevel's variants and `encoding_strength` table (unit_enum_from_source), the guard's std constant
# and the log-space fold's seed and fn, and partial_matching's `(<lit>..=<lit>).contains(&similarity)` bounds. A bool
# is the row's `i:0` / `i:1`. ChunkHistory's text is proved by struct_json_fails, its documents read by
# SerdeModel.struct.

MM = "memory::"
MEM = {}                # filled by check_memory: "table", "min_positive", "sim_lo", "sim_hi", "fields"


def fn_body(toks, name):
    """The token span (its `{`, its `}`) of the one `fn <name>` in a module's library tokens."""
    at = [i for i in range(len(toks) - 1) if toks[i] == ("id", "fn") and toks[i + 1] == ("id", name)]
    assert len(at) == 1, f"one `fn {name}`, found {len(at)}"
    b = next(i for i in range(at[0], len(toks)) if toks[i] == ("p", "{"))
    return b, closing_brace(toks, b)


def find_once(toks, span, pat, what):
    """The index just past the one occurrence of the token sequence `pat` inside `span`."""
    b, e = span
    hits = [i for i in range(b, e) if toks[i:i + len(pat)] == pat]
    assert len(hits) == 1, f"one `{' '.join(v for _k, v in pat)}` in {what}, found {len(hits)}"
    return hits[0] + len(pat)


def memory_from_source(root):
    """From rust-old/src/memory.rs's library code, with lex: the pub fns; the structs and enums by name;
    ChunkHistory's fields; ProcessingLevel's variants and table; base_level_activation's guard
    `if sum.is_finite() && sum >= f64::<NAME> { return Ok(math::ln(sum)); }` and its fallback call; the log space's
    `.fold(f64::<SEED>, f64::<FN>)` and `.sum()`; partial_matching's `(-<lit>..=<lit>).contains(&similarity)`."""
    toks = library_tokens(root, "memory")
    pub = pub_fns(toks)
    structs = [toks[k + 1][1] for k in range(len(toks) - 1) if toks[k] == ("id", "struct")]
    enums = [toks[k + 1][1] for k in range(len(toks) - 1) if toks[k] == ("id", "enum")]
    fields = struct_fields(toks, "ChunkHistory")
    variants, table = unit_enum_from_source(root, "memory", "ProcessingLevel", "encoding_strength")
    bla = fn_body(toks, "base_level_activation")
    sum_id = ("id", "sum")
    j = find_once(toks, bla, [("id", "if"), sum_id, ("p", "."), ("id", "is_finite"), ("p", "("), ("p", ")"),
                              ("p", "&"), ("p", "&"), sum_id, ("p", ">"), ("p", "="), ("id", "f64"), ("p", "::")],
                  "base_level_activation")
    guard = toks[j][1]
    want = [("p", "{"), ("id", "return"), ("id", "Ok"), ("p", "("), ("id", "math"), ("p", "::"), ("id", "ln"),
            ("p", "("), sum_id, ("p", ")"), ("p", ")"), ("p", ";"), ("p", "}"), ("id", "base_level_log_space"),
            ("p", "(")]
    assert toks[j][0] == "id" and toks[j + 1:j + 16] == want, toks[j:j + 16]
    find_once(toks, bla, [("id", "let"), ("id", "mut"), sum_id, ("p", "="), ("num", "0.0"), ("p", ";")],
              "base_level_activation")
    lls = fn_body(toks, "base_level_log_space")
    j = find_once(toks, lls, [("p", "."), ("id", "fold"), ("p", "("), ("id", "f64"), ("p", "::")],
                  "base_level_log_space")
    assert toks[j + 1:j + 4] == [("p", ","), ("id", "f64"), ("p", "::")] and toks[j + 5] == ("p", ")"), toks[j:j + 6]
    fold = (toks[j][1], toks[j + 4][1])
    find_once(toks, lls, [("p", "."), ("id", "sum"), ("p", "("), ("p", ")")], "base_level_log_space")
    pm = fn_body(toks, "partial_matching")
    j = find_once(toks, pm, [("p", "!"), ("p", "("), ("p", "-")], "partial_matching")
    tail = [("p", "."), ("p", "."), ("p", "="), toks[j + 4], ("p", ")"), ("p", "."), ("id", "contains"), ("p", "("),
            ("p", "&"), ("id", "similarity"), ("p", ")")]
    assert toks[j][0] == "num" and toks[j + 4][0] == "num" and toks[j + 1:j + 12] == tail, toks[j:j + 12]
    bounds = (neg(lit_f64(toks[j][1])), lit_f64(toks[j + 4][1]), f"-{toks[j][1]}..={toks[j + 4][1]}")
    return pub, structs, enums, fields, variants, table, guard, fold, bounds


def mm_base_level_activation(ages, decay, info):
    if not ages:                                        # `presentation_ages.is_empty()`, before decay
        info["empty"] = True
        raise Refusal(IP)
    v_positive(decay)
    total = 0.0                                         # `let mut sum = 0.0;`: +0.0
    for t in ages:                                      # an age's check before its term
        if not is_finite_b(bits(t)) or f_cmp(t, "<=", 0.0):
            raise Refusal(IP)
        total = ieee_add(total, powf(t, neg(decay)), F64)          # `sum += math::powf(t, -decay)`
    info["sum"] = total
    if is_finite_b(bits(total)) and f_cmp(total, ">=", MEM["min_positive"]):
        info["path"] = "direct"
        return ln(total)
    info["path"] = "log space"
    return mm_base_level_log_space(ages, decay, info)


def mm_base_level_log_space(ages, decay, info):
    m = STD[("f64", "NEG_INFINITY")]
    for t in ages:                                      # `.fold(f64::NEG_INFINITY, f64::max)`: f64::max(acc, l)
        m = rust_maxmin_safe(True, m, ieee_mul(neg(decay), ln(t)))   # `-decay * math::ln(t)`: (−decay) · ln t
    info["m"] = m
    # `math::exp(-decay * math::ln(t) - m)`, summed by Iterator::sum (from −0.0)
    scaled = rust_sum([exp(ieee_sub(ieee_mul(neg(decay), ln(t)), m)) for t in ages])
    return finite_result(ieee_add(m, ln(scaled), F64))


def mm_spreading_activation(base_level, pairs, info):
    v_finite(base_level)
    spread = 0.0                                        # `let mut spread = 0.0;`
    for weight, strength in pairs:
        if not is_finite_b(bits(weight)):
            raise Refusal(IP)
        if not is_finite_b(bits(strength)):
            raise Refusal(IP)
        spread = ieee_add(spread, ieee_mul(weight, strength), F64)
    info["spread"] = spread
    return finite_result(ieee_add(base_level, spread, F64))


def mm_retrieval_probability(activation, threshold, noise, info):
    v_finite(activation)
    v_finite(threshold)
    v_positive(noise)
    exponent = ieee_div(ieee_sub(threshold, activation), noise)
    return ieee_div(1.0, ieee_add(1.0, exp(exponent), F64))       # no finite_result


def mm_retrieval_latency(activation, factor, exponent, info):
    v_finite(activation)
    v_positive(factor)
    v_positive(exponent)
    # `latency_factor * math::exp(-latency_exponent * activation)`: unary minus first
    return finite_result(ieee_mul(factor, exp(ieee_mul(neg(exponent), activation))))


def mm_partial_matching(pairs, info):
    total = 0.0                                         # `let mut total = 0.0;`
    for penalty, similarity in pairs:
        if not is_finite_b(bits(penalty)) or f_cmp(penalty, "<", 0.0):
            info.setdefault("penalty_refused", []).append(penalty)
            raise Refusal(IP)
        # `!similarity.is_finite() || !(-1.0..=0.0).contains(&similarity)`: lo <= s && s <= hi
        if not is_finite_b(bits(similarity)) or not (f_cmp(MEM["sim_lo"], "<=", similarity)
                                                      and f_cmp(similarity, "<=", MEM["sim_hi"])):
            info.setdefault("sim_refused", []).append(similarity)
            raise Refusal(IP)
        info.setdefault("sim_accepted", []).append(similarity)
        info.setdefault("penalty_accepted", []).append(penalty)
        total = ieee_add(total, ieee_mul(penalty, similarity), F64)
    return total                                        # no finite_result: a sum may reach −∞


def mm_encoding_strength(level, elaboration, distinctiveness, info):
    v_finite(elaboration)
    v_finite(distinctiveness)
    elab = rust_maxmin_safe(True, elaboration, 0.0)    # `elaboration.max(0.0)`
    dist = rust_clamp_b(distinctiveness, 0.0, 1.0)
    # `level.encoding_strength() * (1.0 + elab) * dist`, left to right
    return ieee_mul(ieee_mul(MEM["table"][level], ieee_add(1.0, elab, F64)), dist)


def mm_generation_effect(base_retention, generated, weight, info):
    v_finite(base_retention)
    v_finite(weight)
    boost = weight if generated else 0.0
    return rust_clamp_b(ieee_mul(base_retention, ieee_add(1.0, boost, F64)), 0.0, 1.0)


def mm_testing_effect(old_strength, retrieval_bonus, success, difficulty, info):
    v_finite(old_strength)
    v_finite(retrieval_bonus)
    v_finite(difficulty)
    diff = rust_clamp_b(difficulty, 0.0, 1.0)
    bonus = ieee_mul(retrieval_bonus, diff) if success else 0.0
    return ieee_add(old_strength, bonus, F64)           # no finite_result


def mm_encoding_specificity(base_probability, context_match, specificity, info):
    v_finite(base_probability)
    v_finite(context_match)
    v_positive(specificity)
    cm = rust_clamp_b(context_match, 0.0, 1.0)
    return rust_clamp_b(ieee_mul(base_probability, powf(cm, specificity)), 0.0, 1.0)


MEM_FNS = {  # fn: (class, input shape, model, the error variants it can return)
    MM + "base_level_activation": ("C", "ages", mm_base_level_activation, {IP, CE}),
    MM + "spreading_activation": ("B", "f+pairs", mm_spreading_activation, {IP, CE}),
    MM + "retrieval_probability": ("C", "fff", mm_retrieval_probability, {IP}),
    MM + "retrieval_latency": ("C", "fff", mm_retrieval_latency, {IP, CE}),
    MM + "partial_matching": ("B", "pairs", mm_partial_matching, {IP}),
    MM + "encoding_strength": ("B", "eff", mm_encoding_strength, {IP}),
    MM + "generation_effect": ("B", "fbf", mm_generation_effect, {IP}),
    MM + "testing_effect": ("B", "ffbf", mm_testing_effect, {IP}),
    MM + "encoding_specificity": ("C", "fff", mm_encoding_specificity, {IP}),
}
MM_PL = MM + "ProcessingLevel::"
MM_CH = MM + "ChunkHistory::"
MM_JSON = {MM_PL + "encoding_strength": "A", MM_PL + "to_json": "A", MM_PL + "from_json": "A",
           MM_CH + "to_json": "A", MM_CH + "from_json": "A"}


def mm_args(fn, ins):
    """The row's inputs as the model's arguments, or None when they are not the fn's shape: base_level_activation
    `v:n`, the n ages, then the decay; spreading_activation the base level, `v:n`, then n (weight, strength) pairs as
    2n f64s; partial_matching `v:n` then n (penalty, similarity) pairs; encoding_strength a ProcessingLevel then two
    f64s; a bool `i:0` or `i:1`; else the f64s given."""
    shape = MEM_FNS[fn][1]
    is_f = lambda x: isinstance(x, float)                                       # noqa: E731
    is_v = lambda x: isinstance(x, tuple) and x[0] == "v" and x[1] >= 0         # noqa: E731
    if shape == "ages":
        if not ins or not is_v(ins[0]) or len(ins) != ins[0][1] + 2 or not all(is_f(x) for x in ins[1:]):
            return None
        return [list(ins[1:-1]), ins[-1]]
    if shape in ("pairs", "f+pairs"):
        head = 1 if shape == "f+pairs" else 0
        if len(ins) < head + 1 or (head and not is_f(ins[0])) or not is_v(ins[head]):
            return None
        n, rest = ins[head][1], ins[head + 1:]
        if len(rest) != 2 * n or not all(is_f(x) for x in rest):
            return None
        pairs = [(rest[2 * j], rest[2 * j + 1]) for j in range(n)]
        return [ins[0], pairs] if head else [pairs]
    if len(ins) != len(shape):
        return None
    args = []
    pre = "e:ProcessingLevel."
    for c, x in zip(shape, ins):
        if c == "f" and is_f(x):
            args.append(x)
        elif c == "b" and type(x) is int and x in (0, 1):
            args.append(x == 1)
        elif c == "e" and isinstance(x, str) and x.startswith(pre) and x[len(pre):] in MEM["table"]:
            args.append(x[len(pre):])
        else:
            return None
    return args


def check_memory(root, rows, notes):
    """Every memory row re-derived, the ADR 0002 row 16 notes placed exactly, and the grid's coverage. Returns (fails,
    the source values read and the edges reached: a description)."""
    from urllib.parse import unquote_to_bytes
    fails = []
    pub, structs, enums, fields, variants, table, guard, fold, bounds = memory_from_source(root)
    if structs != ["ChunkHistory"] or enums != ["ProcessingLevel"]:
        fails.append(f"memory.rs's structs {structs} and enums {enums} differ from the modelled ChunkHistory and "
                     f"ProcessingLevel")
        return fails, "-"
    if fields != [("presentation_ages", "Vec<f64>")]:
        fails.append(f"ChunkHistory's fields {fields}: the model reads and writes one Vec<f64> presentation_ages")
        return fails, "-"
    if guard not in STD_F64_NAMES or fold != ("NEG_INFINITY", "max"):
        fails.append(f"base_level_activation's guard f64::{guard} or the fold f64::{fold[0]}, f64::{fold[1]} is not "
                     f"the modelled MIN_POSITIVE and (NEG_INFINITY, max)")
        return fails, "-"
    MEM.update(table=table, min_positive=STD[("f64", guard)], sim_lo=bounds[0], sim_hi=bounds[1], fields=fields)
    if guard != "MIN_POSITIVE" or bits(MEM["min_positive"]) != 1 << 52:
        fails.append(f"base_level_activation's guard f64::{guard} is not f64::MIN_POSITIVE = 2^-1022")
    STRUCTS["ChunkHistory"] = fields
    pl = UnitEnumRows(MM, "ProcessingLevel", variants, table, "encoding_strength")
    modelled = {fn[len(MM):] for fn in MEM_FNS} | {MM_PL[len(MM):] + "encoding_strength"}
    if set(pub) != modelled:
        fails.append(f"memory.rs's pub fns {sorted(pub)} differ from the modelled {sorted(modelled)}")
    vnames = [n for n, _ in error_variants(root)]
    for code in (IP, CE):
        if code[2:] not in vnames:
            fails.append(f"{code[2:]} is no BodhError variant in rust-old/src/error.rs")
    seen = {}                         # fn → its outcomes ("ok", an E: token; "accepted" / "refused" for from_json)
    bla = set()                       # base_level_activation: (path, what the sum is, outcome)
    sim_ok, sim_refused, pen_ok, pen_refused = set(), set(), set(), set()
    edges = set()                     # (fn, what)
    ch_to, ch_from = set(), set()     # ChunkHistory's JSON edges
    reads = mapped = 0
    min_w = bits(MEM["min_positive"])
    bhava = {}
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if note.startswith("bhava: "):
            fails += bhava_pass(k, fn, ins, note, bhava)
        if fn in MEM_FNS:
            want_cls = MEM_FNS[fn][0]
        elif fn in MM_JSON:
            want_cls = MM_JSON[fn]
        else:
            fails.append(f"line {k}: {fn} is not a memory fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        seen.setdefault(fn, set())
        if fn.startswith(MM_PL):
            seen[fn].add("row")
            if len(outs) != 1:
                fails.append(f"line {k}: {fn} has {len(outs)} outputs")
                continue
            fails += pl.check(k, fn, ins, outs, note)
            continue
        if fn == MM_CH + "from_json":
            if len(ins) != 1 or not isinstance(ins[0], str) or not ins[0].startswith("s:"):
                fails.append(f"line {k}: from_json takes one s: document, the row gives {ins}")
                continue
            doc = unquote_to_bytes(ins[0][2:])
            want = serde_read("ChunkHistory", doc)
            reads += 1
            if not cg_same(want, outs):
                fails.append(f"line {k}: {fn}({doc[:60]!r}) recorded {outs[:6]}, model 2 reads {want[:6]}")
            if want == ["E:Deserialize"]:
                seen[fn].add("refused")
                bayan = None
            else:
                seen[fn].add("accepted")
                if doc.lstrip(JSON_WS)[:1] == b"[":
                    ch_from.add("the sequence form")
                if want[0] == ("v", 0):
                    ch_from.add("an empty array")
                if any(isinstance(x, float) and bits(x) == SIGN for x in want):
                    ch_from.add("a -0.0 element")
                bayan = bayan_refusal(doc)
            if (bayan is not None) != note.startswith("ADR 0002 row 16"):
                fails.append(f"line {k}: {fn}({doc[:60]!r}): bayan's refusal {bayan!r}, the note {note[:40]!r}")
            mapped += bayan is not None
            continue
        if note.startswith("ADR 0002 row 16"):
            fails.append(f"line {k}: an ADR 0002 row 16 note on {fn}")
        if fn == MM_CH + "to_json":
            seen[fn].add("ok")
            fails += struct_json_fails(k, fields, ins, outs)
            vals = struct_field_values(fields, ins)
            if vals is not None:
                ages = vals[0]
                if not ages:
                    ch_to.add("an empty list")
                if any(not is_finite_b(bits(x)) for x in ages):
                    ch_to.add("a non-finite element (null)")
                if any(bits(x) == SIGN for x in ages):
                    ch_to.add("a -0.0 element")
            continue
        args = mm_args(fn, ins)
        if args is None:
            fails.append(f"line {k}: {fn}: the inputs {ins} are not its shape")
            continue
        if len(outs) != 1:
            fails.append(f"line {k}: {fn} has {len(outs)} outputs")
            continue
        info = {}
        try:
            want = MEM_FNS[fn][2](*args, info)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        if not dc_same(want, outs[0]):
            fails.append(f"line {k}: {fn}{tuple(ins)} = {outs[0]!r}, the model gives {want!r}")
        seen[fn].add(outcome)
        name = fn[len(MM):]
        if name == "base_level_activation":
            if info.get("empty"):
                bla.add(("empty", "-", outcome))
            if "path" in info:
                w = bits(info["sum"])
                what = ("MIN_POSITIVE" if w == min_w else "one ulp above MIN_POSITIVE" if w == min_w + 1
                        else "the largest subnormal" if w == min_w - 1 else "+0.0" if w == 0
                        else "subnormal" if 0 < w < min_w else "+inf" if w == bits(math.inf) else "normal")
                bla.add((info["path"], what, outcome))
                if info["path"] == "log space" and outcome == CE:
                    m = info["m"]
                    bla.add(("log space", "m = +inf" if m == math.inf else "m = -inf" if m == -math.inf
                             else "m finite", CE))
        elif name == "partial_matching":
            sim_ok |= {bits(x) for x in info.get("sim_accepted", [])}
            sim_refused |= {bits(x) for x in info.get("sim_refused", [])}
            pen_ok |= {bits(x) for x in info.get("penalty_accepted", [])}
            pen_refused |= {bits(x) for x in info.get("penalty_refused", [])}
            if outcome == "ok" and not args[0]:
                edges.add((name, "an empty list giving +0.0" if bits(want) == 0 else "an empty list"))
            if outcome == "ok" and math.isinf(want):
                edges.add((name, "a sum reaching -inf"))
        elif name in ("generation_effect", "testing_effect") and outcome == "ok":
            flag = args[1] if name == "generation_effect" else args[2]
            edges.add((name, f"Ok with the bool {'true' if flag else 'false'}"))
        elif name == "spreading_activation" and outcome == "ok" and not args[1]:
            edges.add((name, "an empty list"))
        if outcome == "ok" and isinstance(want, float) and bits(want) == SIGN:
            edges.add((name, "a -0.0 result"))
    # Coverage: every fn, each outcome it can have, and the edges named in the brief.
    for fn in list(MEM_FNS) + list(MM_JSON):
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn, (_c, _s, _m, errs) in MEM_FNS.items():
        missing = ({"ok"} | errs) - seen.get(fn, set())
        extra = seen.get(fn, set()) - ({"ok"} | errs)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    want_bla = [("empty", "-", IP), ("direct", "MIN_POSITIVE", "ok"), ("direct", "one ulp above MIN_POSITIVE", "ok"),
                ("direct", "normal", "ok"), ("log space", "the largest subnormal", "ok"),
                ("log space", "+inf", "ok"), ("log space", "m = +inf", CE), ("log space", "m = -inf", CE)]
    for key in want_bla:
        if key not in bla:
            fails.append(f"coverage: no base_level_activation row on the {key[0]} path with the sum {key[1]} "
                         f"giving {key[2]}")
    if not any(p == "log space" and w in ("+0.0", "subnormal", "the largest subnormal") and o == "ok"
               for p, w, o in bla):
        fails.append("coverage: no base_level_activation Ok row in log space with a sum below MIN_POSITIVE")
    lo_w, hi_w = bits(MEM["sim_lo"]), bits(MEM["sim_hi"])
    for w, what in ((lo_w, f"exactly {bounds[2].split('..=')[0]}"), (hi_w, "exactly +0.0"), (SIGN, "-0.0"),
                    (lo_w - 1, "one ulp inside the low end"), (SIGN | 1, "-5e-324")):
        if w not in sim_ok:
            fails.append(f"coverage: partial_matching accepts no similarity {what}")
    for w, what in ((lo_w + 1, "one ulp below the low end"), (hi_w + 1, "one ulp above +0.0 (5e-324)")):
        if w not in sim_refused:
            fails.append(f"coverage: partial_matching refuses no similarity {what}")
    for w, what in ((0, "+0.0"), (SIGN, "-0.0")):
        if w not in pen_ok:
            fails.append(f"coverage: partial_matching accepts no penalty {what}")
    if SIGN | 1 not in pen_refused:
        fails.append("coverage: partial_matching refuses no penalty -5e-324")
    for what in (("partial_matching", "an empty list giving +0.0"), ("generation_effect", "Ok with the bool true"),
                 ("generation_effect", "Ok with the bool false"), ("testing_effect", "Ok with the bool true"),
                 ("testing_effect", "Ok with the bool false"), ("spreading_activation", "an empty list")):
        if what not in edges:
            fails.append(f"coverage: no {what[0]} row with {what[1]}")
    for what in ("an empty list", "a non-finite element (null)"):
        if what not in ch_to:
            fails.append(f"coverage: no ChunkHistory::to_json row with {what}")
    for what in ("the sequence form", "an empty array"):
        if what not in ch_from:
            fails.append(f"coverage: ChunkHistory::from_json accepts no row in {what}")
    if "refused" not in seen.get(MM_CH + "from_json", set()):
        fails.append("coverage: ChunkHistory::from_json has no refused row")
    fails += pl.coverage()
    shown = ", ".join(f"{v} {table[v]!r}" for v in variants)
    paths = {}
    for p, _w, o in bla:
        paths.setdefault(p, set()).add(o)
    read = (f"the pub fns, ChunkHistory's {fields[0][0]}: {fields[0][1]}, ProcessingLevel's table ({shown}), the "
            f"guard's f64::{guard}, the fold's (f64::{fold[0]}, f64::{fold[1]}) and similarity's `{bounds[2]}` read "
            f"independently; base_level_activation's sum at MIN_POSITIVE and an ulp either side, the log space "
            f"from below and from +inf; {pl.reads + reads} documents re-read by model 2, {pl.mapped + mapped} of them "
            f"bayan's whole-document refusals")
    bfails, bread = bhava_coverage("memory", bhava)
    fails += bfails
    return fails, read + "; " + bread


# attention.rs, one fn each, in the same manner: comparisons by f_cmp, `-x` by neg (−0.0 for +0.0), every `+ − × ÷`
# exact and rounded once, exp MPFR's and `math::powi(x, 2)` the correctly rounded pow(x, 2) (D5). `f64::max` / `min`
# are rust_maxmin_safe (equal operands give the second, so `(-0.0).max(0.0)` is +0.0). A usize is the row's i64 token
# read as its u64 (`as f64` by usize_as_f64), a bool the row's `i:0` / `i:1`. attention_from_source reads, with lex:
# the pub fns, the enums (no struct) and their variants, and for each fn its signature, the validator calls that open
# its body, and each statement the model transcribes, every one found once and in this order.

AT = "attention::"
AT_ENUM = {"c": "CueValidity", "s": "SearchType"}       # a shape letter → the fieldless enum it takes
AT_SOURCE = {  # fn: (its signature, the validator calls that open its body, the statements modelled, in source order)
    "posner_cueing_rt": (
        "pub fn posner_cueing_rt(base_rt: f64, validity: CueValidity, benefit: f64, cost: f64,) -> Result<f64> {",
        'validate_positive(base_rt, "")?; validate_non_negative(benefit, "")?; validate_non_negative(cost, "")?;',
        ["CueValidity::Valid => -benefit,", "CueValidity::Neutral => 0.0,", "CueValidity::Invalid => cost,",
         "let rt = base_rt + effect;", "if rt <= 0.0 { return Err(BodhError::InvalidParameter(",
         'finite_result(rt, "")']),
    "orienting_effect": ("pub fn orienting_effect(benefit: f64, cost: f64) -> f64 {", "", ["{ cost + benefit }"]),
    "inhibition_of_return": (
        "pub fn inhibition_of_return(soa_ms: f64, benefit: f64, crossover_ms: f64, scale: f64,) -> Result<f64> {",
        'validate_finite(soa_ms, "")?; validate_finite(benefit, "")?; validate_finite(crossover_ms, "")?; '
        'validate_positive(scale, "")?;',
        ["let sigmoid = 1.0 / (1.0 + math::exp(-((soa_ms - crossover_ms) / scale)));",
         "Ok(benefit * (1.0 - 2.0 * sigmoid))"]),
    "visual_search_rt": (
        "pub fn visual_search_rt(search_type: SearchType, set_size: usize, base_rt: f64, per_item_ms: f64, "
        "target_present: bool,) -> Result<f64> {",
        'validate_non_negative(base_rt, "")?; validate_non_negative(per_item_ms, "")?;',
        ["if set_size == 0 { return Err(BodhError::InvalidParameter(", "match search_type {",
         "SearchType::Feature => Ok(base_rt),", "SearchType::Conjunction => {",
         "let slope = if target_present { per_item_ms } else { per_item_ms * 2.0 };",
         'finite_result(base_rt + slope * set_size as f64, "")']),
    "search_slope": (
        "pub fn search_slope(rt1: f64, set_size1: usize, rt2: f64, set_size2: usize) -> Result<f64> {",
        'validate_finite(rt1, "")?; validate_finite(rt2, "")?;',
        ["if set_size1 == set_size2 { return Err(BodhError::InvalidParameter(",
         'finite_result((rt2 - rt1) / (set_size2 as f64 - set_size1 as f64), ""']),
    "attentional_blink": (
        "pub fn attentional_blink(lag: usize, baseline_accuracy: f64, depth: f64, blink_center: f64, spread: f64,) "
        "-> Result<f64> {",
        'validate_unit(baseline_accuracy, "")?; validate_non_negative(depth, "")?; validate_finite(blink_center, "")?; '
        'validate_positive(spread, "")?;',
        ["if lag == 0 { return Err(BodhError::InvalidParameter(", "if lag == 1 { return Ok(baseline_accuracy); }",
         "let deviation = lag as f64 - blink_center;",
         "let blink_curve = math::exp(-0.5 * math::powi(deviation / spread, 2));",
         "let accuracy = baseline_accuracy - depth * blink_curve;", "Ok(accuracy.max(0.0))"]),
    "capacity_throughput": (
        "pub fn capacity_throughput(demand: f64, capacity: f64) -> Result<f64> {",
        'validate_positive(demand, "")?; validate_positive(capacity, "")?;', ["Ok((capacity / demand).min(1.0))"]),
}


def attention_from_source(root):
    """From rust-old/src/attention.rs's library code, with lex: the pub fns, the structs and enums by name, each enum's
    variants (unit_enum_from_source), and each AT_SOURCE fn's signature at its `pub fn` (its parameters' types giving
    the row's shape: f64 `f`, usize `u`, bool `b`, an enum its AT_ENUM letter), its validator calls as the first tokens
    of its body, and its statements, each found once in the body, in order."""
    toks = library_tokens(root, "attention")
    pub = pub_fns(toks)
    structs = [toks[k + 1][1] for k in range(len(toks) - 1) if toks[k] == ("id", "struct")]
    enums = [toks[k + 1][1] for k in range(len(toks) - 1) if toks[k] == ("id", "enum")]
    variants = {e: unit_enum_from_source(root, "attention", e, None)[0] for e in enums}
    letter = {"f64": "f", "usize": "u", "bool": "b"} | {e: c for c, e in AT_ENUM.items()}
    shapes = {}
    for name, (sig, checks, stmts) in AT_SOURCE.items():
        assert name in pub, f"no pub fn {name}"
        k = pub[name] - 1
        want = lex(sig)
        assert toks[k:k + len(want)] == want, f"{name}'s signature: {' '.join(v for _t, v in toks[k:k + len(want)])}"
        params = want[want.index(("p", "(")):want.index(("p", ")"))]
        shapes[name] = "".join(letter[params[j + 1][1]] for j in range(len(params)) if params[j] == ("p", ":"))
        span = fn_body(toks, name)
        assert span[0] == k + len(want) - 1, f"{name}'s body does not follow its signature"
        want = lex(checks)
        assert toks[span[0] + 1:span[0] + 1 + len(want)] == want, f"{name}'s validators differ from {checks!r}"
        at = span[0]
        for s in stmts:
            nxt = find_once(toks, span, lex(s), name)
            assert nxt > at, f"{name}: `{s}` is out of order"
            at = nxt
    return pub, structs, enums, variants, shapes


def at_posner_cueing_rt(base_rt, validity, benefit, cost, info):
    v_positive(base_rt)
    v_non_negative(benefit)
    v_non_negative(cost)
    info["checked"] = True
    effect = neg(benefit) if validity == "Valid" else 0.0 if validity == "Neutral" else cost
    rt = ieee_add(base_rt, effect, F64)                 # `base_rt + effect`
    info["rt"] = rt
    if f_cmp(rt, "<=", 0.0):                            # +0.0 (benefit == base_rt) is refused too
        raise Refusal(IP)
    return finite_result(rt)


def at_orienting_effect(benefit, cost, info):
    return ieee_add(cost, benefit, F64)                 # `cost + benefit`; no validation, no Result


def at_inhibition_of_return(soa, benefit, crossover, scale, info):
    v_finite(soa)
    v_finite(benefit)
    v_finite(crossover)
    v_positive(scale)
    info["checked"] = True
    arg = neg(ieee_div(ieee_sub(soa, crossover), scale))          # `-((soa_ms - crossover_ms) / scale)`
    e = exp(arg)
    sigmoid = ieee_div(1.0, ieee_add(1.0, e, F64))
    info.update(arg=arg, e=e, sigmoid=sigmoid)
    return ieee_mul(benefit, ieee_sub(1.0, ieee_mul(2.0, sigmoid)))   # `benefit * (1.0 - 2.0 * sigmoid)`, no check


def at_visual_search_rt(search_type, set_size, base_rt, per_item, present, info):
    v_non_negative(base_rt)
    v_non_negative(per_item)
    info["checked"] = True
    if set_size == 0:
        raise Refusal(IP)
    if search_type == "Feature":
        return base_rt                                  # `Ok(base_rt)`, −0.0 kept
    slope = per_item if present else ieee_mul(per_item, 2.0)
    info["slope"] = slope
    # `base_rt + slope * set_size as f64`: `as` binds first, then `*`, then `+`
    return finite_result(ieee_add(base_rt, ieee_mul(slope, usize_as_f64(set_size)), F64))


def at_search_slope(rt1, s1, rt2, s2, info):
    v_finite(rt1)
    v_finite(rt2)
    info["checked"] = True
    if s1 == s2:                                        # the usizes compared, not their f64s
        raise Refusal(IP)
    num = ieee_sub(rt2, rt1)
    den = ieee_sub(usize_as_f64(s2), usize_as_f64(s1))
    info.update(num=num, den=den)
    return finite_result(ieee_div(num, den))


def at_attentional_blink(lag, baseline, depth, center, spread, info):
    v_unit(baseline)
    v_non_negative(depth)
    v_finite(center)
    v_positive(spread)
    info["checked"] = True
    if lag == 0:
        raise Refusal(IP)
    if lag == 1:
        return baseline                                 # lag-1 sparing: −0.0 kept
    deviation = ieee_sub(usize_as_f64(lag), center)
    q = ieee_div(deviation, spread)
    arg = ieee_mul(neg(0.5), powi(q, 2))                # `-0.5 * math::powi(deviation / spread, 2)`
    curve = exp(arg)
    accuracy = ieee_sub(baseline, ieee_mul(depth, curve))
    info.update(q=q, arg=arg, curve=curve, accuracy=accuracy)
    return rust_maxmin_safe(True, accuracy, 0.0)        # `accuracy.max(0.0)`


def at_capacity_throughput(demand, capacity, info):
    v_positive(demand)
    v_positive(capacity)
    q = ieee_div(capacity, demand)
    info["q"] = q
    return rust_maxmin_safe(False, q, 1.0)              # `.min(1.0)`


AT_FNS = {  # fn: (class, input shape, model, the error variants it can return)
    AT + "posner_cueing_rt": ("B", "fcff", at_posner_cueing_rt, {IP, CE}),
    AT + "orienting_effect": ("B", "ff", at_orienting_effect, set()),
    AT + "inhibition_of_return": ("C", "ffff", at_inhibition_of_return, {IP}),
    AT + "visual_search_rt": ("B", "suffb", at_visual_search_rt, {IP, CE}),
    AT + "search_slope": ("B", "fufu", at_search_slope, {IP, CE}),
    AT + "attentional_blink": ("C", "uffff", at_attentional_blink, {IP}),
    AT + "capacity_throughput": ("B", "ff", at_capacity_throughput, {IP}),
}
AT_JSON = {AT + f"{e}::{m}": "A" for e in AT_ENUM.values() for m in ("to_json", "from_json")}
AT_EDGES = {  # fn: the branch points and check-order cases the rows must reach (at_edges' names)
    "posner_cueing_rt": ["Ok Valid", "Ok Neutral", "Ok Invalid", "rt == +0.0 refused", "rt < 0 refused",
                         "Ok Valid, rt one ulp of base_rt", "Ok Valid, rt the least subnormal",
                         "Ok Invalid, rt rounded down to f64::MAX", "an overflow (ComputationError)",
                         "a validator refusal before an overflow"],
    "orienting_effect": ["inf - inf gives NaN", "-0.0 + -0.0 gives -0.0", "finite operands overflow to inf",
                         "a NaN operand"],
    "inhibition_of_return": ["exp overflows (sigmoid 0, the result benefit)",
                             "exp underflows to 0 (sigmoid 1, the result -benefit)",
                             "sigmoid 1 from a subnormal exp", "the exact crossover, benefit > 0 (+0.0)",
                             "the exact crossover, benefit < 0 (-0.0)", "exp rounds to 1 off the crossover (±0.0)",
                             "soa_ms - crossover_ms overflows", "an exponent of -inf (sigmoid 1)",
                             "an exponent of +inf (sigmoid 0)"],
    "visual_search_rt": ["Ok Feature present", "Ok Feature absent", "Ok Conjunction present", "Ok Conjunction absent",
                         "Feature keeps base_rt -0.0", "a Conjunction -0.0 result", "an inexact `set_size as f64`",
                         "an overflow (ComputationError), target present",
                         "an overflow (ComputationError), target absent", "per_item_ms * 2.0 overflows",
                         "Feature refuses set_size 0", "Conjunction refuses set_size 0",
                         "Feature refuses a bad per_item_ms", "a validator refusal before an overflow"],
    "search_slope": ["equal sizes refused", "sizes that differ convert to one f64", "0 / 0 from sizes that differ",
                     "rt2 - rt1 overflows", "Ok, set_size1 > set_size2", "Ok, an inexact `as f64`", "a -0.0 slope",
                     "a non-finite rt refused, the sizes differ"],
    "attentional_blink": ["lag 0 refused", "lag 1 sparing", "lag 1 sparing keeps baseline -0.0",
                          "a validator refusal at lag 1", "accuracy < 0 floored to +0.0", "accuracy exactly +0.0",
                          "accuracy -0.0 made +0.0 by max", "exp underflows to 0 (the Gaussian)",
                          "an exp result below 1 (a blink)", "lag == blink_center (exp 1)", "depth 0 (no blink)",
                          "an inexact `lag as f64`", "deviation / spread overflows"],
    "capacity_throughput": ["capacity / demand exactly 1", "capacity / demand 1 - 2^-53",
                            "capacity / demand 1 + 2^-52", "capacity / demand overflows (min gives 1)",
                            "capacity / demand subnormal", "capacity / demand underflows to 0"],
}


def at_args(fn, ins):
    """The row's inputs as the model's arguments, or None when they are not the fn's shape: `f` an f64, `u` a usize (an
    i64 token, read as its u64), `b` a bool (`i:0` / `i:1`), `c` / `s` a CueValidity / SearchType variant read from
    rust-old/src (UNIT_ENUMS)."""
    shape = AT_FNS[fn][1]
    if len(ins) != len(shape):
        return None
    args = []
    for c, x in zip(shape, ins):
        if c == "f" and isinstance(x, float):
            args.append(x)
        elif c == "u" and type(x) is int and -(1 << 63) <= x < 1 << 63:
            args.append(x & U64)
        elif c == "b" and type(x) is int and x in (0, 1):
            args.append(x == 1)
        elif c in AT_ENUM and isinstance(x, str) and x.startswith(f"e:{AT_ENUM[c]}.") \
                and x[len(AT_ENUM[c]) + 3:] in UNIT_ENUMS[AT_ENUM[c]]:
            args.append(x[len(AT_ENUM[c]) + 3:])
        else:
            return None
    return args


def at_edges(name, args, outcome, want, info):
    """The AT_EDGES names one row reaches. `checked` is set once a fn's validators pass, so a refusal without it is a
    validator's, and the check-order cases are the rows where a later check would also have fired."""
    e, checked, ok = set(), info.get("checked", False), outcome == "ok"
    one = bits(1.0)
    if name == "posner_cueing_rt":
        base_rt, validity, benefit, cost = args
        if ok:
            e.add(f"Ok {validity}")
            if validity == "Valid" and 0.0 < benefit < base_rt and bits(base_rt) - bits(benefit) == 1:
                e.add("Ok Valid, rt one ulp of base_rt")
            if validity == "Valid" and bits(want) == 1:
                e.add("Ok Valid, rt the least subnormal")
            if validity == "Invalid" and want == sys.float_info.max \
                    and Fraction(base_rt) + Fraction(cost) > Fraction(want):
                e.add("Ok Invalid, rt rounded down to f64::MAX")
        elif outcome == IP and checked:
            e.add("rt == +0.0 refused" if bits(info["rt"]) == 0 else "rt < 0 refused")
        elif outcome == CE:
            e.add("an overflow (ComputationError)")
        elif validity == "Invalid" and is_finite_b(bits(base_rt)) and is_finite_b(bits(cost)) \
                and math.isinf(ieee_add(base_rt, cost, F64)):
            e.add("a validator refusal before an overflow")
    elif name == "orienting_effect":
        benefit, cost = args
        if want != want and math.isinf(benefit) and math.isinf(cost):
            e.add("inf - inf gives NaN")
        if bits(want) == SIGN:
            e.add("-0.0 + -0.0 gives -0.0")
        if math.isinf(want) and math.isfinite(benefit) and math.isfinite(cost):
            e.add("finite operands overflow to inf")
        if benefit != benefit or cost != cost:
            e.add("a NaN operand")
    elif name == "inhibition_of_return" and ok:
        soa, benefit, crossover, _scale = args
        arg, ex, sig = info["arg"], info["e"], info["sigmoid"]
        if math.isinf(arg):
            e.add(f"an exponent of {'-inf (sigmoid 1)' if arg < 0 else '+inf (sigmoid 0)'}")
            if math.isinf(ieee_sub(soa, crossover)):
                e.add("soa_ms - crossover_ms overflows")
        elif math.isinf(ex) and sig == 0.0 and same(want, benefit):
            e.add("exp overflows (sigmoid 0, the result benefit)")
        elif ex == 0.0 and sig == 1.0 and same(want, neg(benefit)):
            e.add("exp underflows to 0 (sigmoid 1, the result -benefit)")
        elif 0 < bits(ex) < 1 << 52 and sig == 1.0:
            e.add("sigmoid 1 from a subnormal exp")
        if sig == 0.5 and benefit != 0.0 and Fraction(soa) == Fraction(crossover):
            e.add(f"the exact crossover, benefit {'> 0 (+0.0)' if bits(want) == 0 else '< 0 (-0.0)'}")
        elif sig == 0.5 and benefit != 0.0:
            e.add("exp rounds to 1 off the crossover (±0.0)")
    elif name == "visual_search_rt":
        search_type, set_size, base_rt, per_item, present = args
        where = "present" if present else "absent"
        if ok:
            e.add(f"Ok {search_type} {where}")
            if bits(want) == SIGN:
                e.add("Feature keeps base_rt -0.0" if search_type == "Feature" else "a Conjunction -0.0 result")
            if search_type == "Conjunction" and Fraction(usize_as_f64(set_size)) != set_size:
                e.add("an inexact `set_size as f64`")
        elif outcome == CE:
            e.add(f"an overflow (ComputationError), target {where}")
            if math.isinf(info["slope"]):
                e.add("per_item_ms * 2.0 overflows")
        elif checked:
            e.add(f"{search_type} refuses set_size 0")
        elif search_type == "Feature" and is_finite_b(bits(base_rt)) and f_cmp(base_rt, ">=", 0.0):
            e.add("Feature refuses a bad per_item_ms")             # Feature never reads it, but its check runs first
        elif search_type == "Conjunction" and set_size and is_finite_b(bits(base_rt)) \
                and is_finite_b(bits(per_item)):
            slope = per_item if present else ieee_mul(per_item, 2.0)
            if math.isinf(ieee_add(base_rt, ieee_mul(slope, usize_as_f64(set_size)), F64)):
                e.add("a validator refusal before an overflow")
    elif name == "search_slope":
        _rt1, s1, _rt2, s2 = args
        if outcome == IP:
            e.add("equal sizes refused" if checked else "a non-finite rt refused, the sizes differ" if s1 != s2
                  else "")
        elif outcome == CE:
            num, den = info["num"], info["den"]
            if den == 0.0:
                e.add("sizes that differ convert to one f64")
                if num == 0.0:
                    e.add("0 / 0 from sizes that differ")
            if math.isinf(num):
                e.add("rt2 - rt1 overflows")
        else:
            if s1 > s2:
                e.add("Ok, set_size1 > set_size2")
            if Fraction(usize_as_f64(s1)) != s1 or Fraction(usize_as_f64(s2)) != s2:
                e.add("Ok, an inexact `as f64`")
            if bits(want) == SIGN:
                e.add("a -0.0 slope")
    elif name == "attentional_blink":
        lag, baseline = args[0], args[1]
        if outcome == IP:
            e.add("lag 0 refused" if checked else "a validator refusal at lag 1" if lag == 1 else "")
        elif lag == 1:
            e.add("lag 1 sparing")
            if bits(want) == SIGN:
                e.add("lag 1 sparing keeps baseline -0.0")
        else:
            acc, curve = info["accuracy"], info["curve"]
            if f_cmp(acc, "<", 0.0):
                e.add("accuracy < 0 floored to +0.0")
            elif bits(acc) == 0 and baseline != 0.0:
                e.add("accuracy exactly +0.0")
            elif bits(acc) == SIGN and bits(want) == 0:
                e.add("accuracy -0.0 made +0.0 by max")
            if curve == 0.0 and math.isfinite(info["arg"]):
                e.add("exp underflows to 0 (the Gaussian)")
            if 0.0 < curve < 1.0:
                e.add("an exp result below 1 (a blink)")
            if curve == 1.0 and Fraction(usize_as_f64(lag)) == Fraction(args[3]):
                e.add("lag == blink_center (exp 1)")
            if args[2] == 0.0:
                e.add("depth 0 (no blink)")
            if Fraction(usize_as_f64(lag)) != lag:
                e.add("an inexact `lag as f64`")
            if math.isinf(info["q"]):
                e.add("deviation / spread overflows")
    elif name == "capacity_throughput" and ok:
        w = bits(info["q"])
        e.add({one: "capacity / demand exactly 1", one - 1: "capacity / demand 1 - 2^-53",
               one + 1: "capacity / demand 1 + 2^-52", bits(math.inf): "capacity / demand overflows (min gives 1)",
               0: "capacity / demand underflows to 0"}.get(w, "capacity / demand subnormal" if 0 < w < 1 << 52 else ""))
    e.discard("")
    return e


def check_attention(root, rows, notes):
    """Every attention row re-derived, the ADR 0002 row 8 and row 16 notes placed exactly, and the grid's coverage.
    Returns (fails, the source read and the edges reached: a description)."""
    fails = []
    try:
        pub, structs, enums, variants, shapes = attention_from_source(root)
    except AssertionError as exc:
        return [f"attention.rs differs from the transcription: {exc}"], "-"
    if structs or sorted(enums) != sorted(AT_ENUM.values()):
        return [f"attention.rs's structs {structs} and enums {enums} differ from the modelled none and "
                f"{sorted(AT_ENUM.values())}"], "-"
    if variants["CueValidity"] != ["Valid", "Neutral", "Invalid"] or variants["SearchType"] != ["Feature",
                                                                                                "Conjunction"]:
        return [f"attention.rs's variants {variants} differ from the modelled match arms"], "-"
    if set(pub) != {fn[len(AT):] for fn in AT_FNS}:
        fails.append(f"attention.rs's pub fns {sorted(pub)} differ from the modelled {sorted(AT_SOURCE)}")
    for fn, (_c, shape, _m, _e) in AT_FNS.items():
        if shapes.get(fn[len(AT):]) != shape:
            fails.append(f"{fn}'s parameters read as {shapes.get(fn[len(AT):])}, the model takes {shape}")
    vnames = [n for n, _ in error_variants(root)]
    for code in (IP, CE):
        if code[2:] not in vnames:
            fails.append(f"{code[2:]} is no BodhError variant in rust-old/src/error.rs")
    enum_rows = {e: UnitEnumRows(AT, e, variants[e], {}, None) for e in AT_ENUM.values()}
    seen = {}                         # fn → its outcomes ("ok" or an E: token; "row" for an enum's)
    edges = {}                        # fn's short name → the AT_EDGES names reached
    big8 = set()                      # (fn, argument index) with a usize at or past 2^63
    adr8 = 0
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if fn in AT_FNS:
            want_cls = AT_FNS[fn][0]
        elif fn in AT_JSON:
            want_cls = AT_JSON[fn]
        else:
            fails.append(f"line {k}: {fn} is not an attention fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        if len(outs) != 1:
            fails.append(f"line {k}: {fn} has {len(outs)} outputs")
            continue
        seen.setdefault(fn, set())
        if fn in AT_JSON:
            seen[fn].add("row")
            if note.startswith("ADR 0002 row 8"):
                fails.append(f"line {k}: an ADR 0002 row 8 note on {fn}")
            fails += enum_rows[fn[len(AT):].split("::")[0]].check(k, fn, ins, outs, note)
            continue
        if note.startswith("ADR 0002 row 16"):
            fails.append(f"line {k}: an ADR 0002 row 16 note on {fn}")
        args = at_args(fn, ins)
        if args is None:
            fails.append(f"line {k}: {fn}: the inputs {ins} are not its shape {AT_FNS[fn][1]}")
            continue
        # ADR 0002 row 8: exactly the rows with a usize argument at or past 2^63 (1.1.0's value kept).
        big = [j for j, c in enumerate(AT_FNS[fn][1]) if c == "u" and args[j] >= 1 << 63]
        if bool(big) != note.startswith("ADR 0002 row 8"):
            fails.append(f"line {k}: {fn}{tuple(ins)}: a usize ≥ 2^63 is {bool(big)}, the note {note[:40]!r}")
        adr8 += bool(big)
        big8 |= {(fn, j) for j in big}
        info = {}
        try:
            want = AT_FNS[fn][2](*args, info)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        if not dc_same(want, outs[0]):
            fails.append(f"line {k}: {fn}{tuple(ins)} = {outs[0]!r}, the model gives {want!r}")
        seen[fn].add(outcome)
        edges.setdefault(fn[len(AT):], set()).update(at_edges(fn[len(AT):], args, outcome, want, info))
    # Coverage: every fn, each outcome it can have, the edges of AT_EDGES, and row 8 at every usize argument.
    for fn in list(AT_FNS) + list(AT_JSON):
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn, (_c, _s, _m, errs) in AT_FNS.items():
        missing = ({"ok"} | errs) - seen.get(fn, set())
        extra = seen.get(fn, set()) - ({"ok"} | errs)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    for name, whats in AT_EDGES.items():
        for what in whats:
            if what not in edges.get(name, set()):
                fails.append(f"coverage: no {name} row with {what}")
    for fn, (_c, shape, _m, _e) in AT_FNS.items():
        for j in (j for j, c in enumerate(shape) if c == "u"):
            if (fn, j) not in big8:
                fails.append(f"coverage: no {fn} row with argument {j} a usize at or past 2^63")
    for r in enum_rows.values():
        fails += r.coverage()
    reads = sum(r.reads for r in enum_rows.values())
    mapped = sum(r.mapped for r in enum_rows.values())
    shown = "; ".join(f"{e} ({', '.join(variants[e])})" for e in AT_ENUM.values())
    reached = sum(len(set(w) & edges.get(n, set())) for n, w in AT_EDGES.items())
    read = (f"the pub fns, their signatures, validators and modelled statements, {shown} read independently; "
            f"{reached} of {sum(len(w) for w in AT_EDGES.values())} branch points and check-order cases reached; "
            f"{reads} documents re-read by model 2, {mapped} of them bayan's whole-document refusals; {adr8} usize "
            f"rows past 2^63 noted as ADR 0002 row 8")
    return fails, read


# bayesian.rs, one fn each, its private helpers too: comparisons by f_cmp, `-x` by neg, `is_normal` / `is_nan` on the
# bit patterns, every `+ − × ÷` exact and rounded once, ln and exp MPFR's. bayesian_from_source matches each fn's whole
# text, signature to closing brace, token for token against rust-old/src (strings are blank tokens, so only the error
# messages may differ), and reads base_rate_neglect's neutral prior there. A row's outputs are compared bit for bit,
# NaN's included: the only NaN is odds_to_probability's `f64::NAN`, whose bits are 0x7ff8000000000000.

BY = "bayesian::"
BY_SRC = {}             # filled by check_bayesian: "neutral" (base_rate_neglect's `(1.0 - base_rate_weight) * <lit>`)
BY_LIT = ("id", "LITERAL")      # in a BY_SOURCE text, a placeholder for one float literal, read from the source
BY_SOURCE = {  # fn: its whole text as 1.1.0 writes it (strings blank), in the order the model's fns follow it
    "bayes_posterior": """pub fn bayes_posterior(prior: f64, likelihood: f64, likelihood_complement: f64)
            -> Result<f64> {
        validate_probability(prior, "")?; validate_probability(likelihood, "")?;
        validate_probability(likelihood_complement, "")?;
        let p_evidence = likelihood * prior + likelihood_complement * (1.0 - prior);
        if p_evidence <= 0.0 { return Err(BodhError::ComputationError("".into(),)); }
        Ok((likelihood * prior) / p_evidence) }""",
    "likelihood_ratio": """pub fn likelihood_ratio(likelihood: f64, likelihood_complement: f64) -> Result<f64> {
        validate_probability(likelihood, "")?;
        if likelihood_complement <= 0.0 || likelihood_complement > 1.0 || !likelihood_complement.is_finite() {
            return Err(BodhError::InvalidParameter("".into(),)); }
        Ok(likelihood / likelihood_complement) }""",
    "posterior_odds": """pub fn posterior_odds(prior_odds: f64, lr: f64) -> Result<f64> {
        validate_finite(prior_odds, "")?; validate_finite(lr, "")?;
        if prior_odds < 0.0 { return Err(BodhError::InvalidParameter("".into(),)); }
        if lr < 0.0 { return Err(BodhError::InvalidParameter("".into(),)); }
        finite_result(prior_odds * lr, "") }""",
    "odds_to_probability": """pub fn odds_to_probability(odds: f64) -> f64 {
        if odds.is_nan() || odds < 0.0 { return f64::NAN; }
        if odds.is_infinite() { return 1.0; }
        odds / (1.0 + odds) }""",
    "probability_to_odds": """pub fn probability_to_odds(p: f64) -> Result<f64> {
        validate_finite(p, "")?;
        if !(0.0..1.0).contains(&p) { return Err(BodhError::InvalidParameter("".into(),)); }
        Ok(p / (1.0 - p)) }""",
    "base_rate_neglect": """pub fn base_rate_neglect(prior: f64, likelihood: f64, likelihood_complement: f64,
            base_rate_weight: f64,) -> Result<f64> {
        validate_probability(prior, "")?; validate_probability(likelihood, "")?;
        validate_probability(likelihood_complement, "")?; validate_finite(base_rate_weight, "")?;
        if !(0.0..=1.0).contains(&base_rate_weight) { return Err(BodhError::InvalidParameter("".into(),)); }
        let effective_prior = base_rate_weight * prior + (1.0 - base_rate_weight) * LITERAL;
        bayes_posterior(effective_prior, likelihood, likelihood_complement) }""",
    "conservative_updating": """pub fn conservative_updating(prior: f64, likelihood: f64, likelihood_complement: f64,
            conservatism: f64,) -> Result<f64> {
        validate_probability(prior, "")?; validate_probability(likelihood, "")?;
        validate_probability(likelihood_complement, "")?; validate_finite(conservatism, "")?;
        if !(0.0..=1.0).contains(&conservatism) { return Err(BodhError::InvalidParameter("".into(),)); }
        let llr = log_likelihood_ratio(likelihood, likelihood_complement)?;
        if conservatism == 0.0 { return Ok(prior); }
        let log_odds = logit(prior) + conservatism * llr;
        if log_odds.is_nan() { return Err(BodhError::ComputationError("".into(),)); }
        Ok(logistic(log_odds)) }""",
    "sequential_update": """pub fn sequential_update(prior: f64, evidence: &[(f64, f64)]) -> Result<f64> {
        validate_probability(prior, "")?;
        if evidence.is_empty() { return Ok(prior); }
        let mut odds = prior / (1.0 - prior);
        if odds.is_normal() {
            let mut in_range = true;
            for (i, &(lh, lh_comp)) in evidence.iter().enumerate() {
                validate_evidence(i, lh, lh_comp)?;
                let ratio = lh / lh_comp;
                odds *= ratio;
                if !(ratio.is_normal() && odds.is_normal()) { in_range = false; break; } }
            if in_range { return Ok(odds / (1.0 + odds)); } }
        sequential_update_log_odds(prior, evidence) }""",
    "sequential_update_log_odds": """fn sequential_update_log_odds(prior: f64, evidence: &[(f64, f64)]) -> Result<f64> {
        let mut log_odds = logit(prior);
        for (i, &(lh, lh_comp)) in evidence.iter().enumerate() {
            validate_evidence(i, lh, lh_comp)?;
            log_odds += log_likelihood_ratio(lh, lh_comp)
                .map_err(|e| BodhError::ComputationError(format!("")))?;
            if log_odds.is_nan() { return Err(BodhError::ComputationError(format!(""))); } }
        Ok(logistic(log_odds)) }""",
    "validate_evidence": """fn validate_evidence(i: usize, lh: f64, lh_comp: f64) -> Result<()> {
        validate_probability(lh, "").and_then(|()| validate_probability(lh_comp, ""))
            .map_err(|e| BodhError::InvalidParameter(format!(""))) }""",
    "logit": "fn logit(p: f64) -> f64 { math::ln(p / (1.0 - p)) }",
    "logistic": "fn logistic(x: f64) -> f64 { 1.0 / (1.0 + math::exp(-x)) }",
    "log_likelihood_ratio": """fn log_likelihood_ratio(likelihood: f64, likelihood_complement: f64) -> Result<f64> {
        if likelihood == 0.0 && likelihood_complement == 0.0 {
            return Err(BodhError::ComputationError("".into(),)); }
        let ratio = likelihood / likelihood_complement;
        if ratio.is_normal() { Ok(math::ln(ratio)) }
        else { Ok(math::ln(likelihood) - math::ln(likelihood_complement)) } }""",
    "validate_probability": """fn validate_probability(p: f64, name: &str) -> Result<()> {
        validate_finite(p, name)?;
        if !(0.0..=1.0).contains(&p) { return Err(BodhError::InvalidParameter(format!(""))); }
        Ok(()) }""",
}
BY_USE = "use crate::error::{BodhError, Result, finite_result, validate_finite}; use crate::math; use alloc::format;"


def bayesian_from_source(root):
    """From rust-old/src/bayesian.rs's library code, with lex: the `use` lines that open it (BY_USE: error.rs's
    validate_finite and finite_result, math's shims), and every fn, each found once from its `pub fn` / `fn` to its
    closing brace and equal token for token to its BY_SOURCE text; BY_LIT matches one float literal, read there. Asserts
    nothing else is an item (no struct, enum, impl, const or static) and every fn is modelled. Returns (the pub fns,
    each fn's parameter shape: `f` an f64, `p` a `&[(f64, f64)]`, `u` a usize; the literals read, in text order)."""
    toks = library_tokens(root, "bayesian")
    want = lex(BY_USE)
    assert toks[:len(want)] == want, f"the use lines: {' '.join(v for _k, v in toks[:len(want)])}"
    for item in ("struct", "enum", "impl", "const", "static", "trait", "macro_rules"):
        assert ("id", item) not in toks, f"a `{item}` in bayesian.rs"
    fns = {toks[i + 1][1] for i in range(len(toks) - 1) if toks[i] == ("id", "fn")}
    assert fns == set(BY_SOURCE), f"bayesian.rs's fns {sorted(fns)} differ from the modelled {sorted(BY_SOURCE)}"
    pub, shapes, lits = pub_fns(toks), {}, []
    for name, text in BY_SOURCE.items():
        _b, e = fn_body(toks, name)
        k = next(i for i in range(len(toks) - 1) if toks[i] == ("id", "fn") and toks[i + 1] == ("id", name))
        k -= toks[k - 1] == ("id", "pub")
        want = lex(text)
        got = toks[k:e + 1]
        assert len(got) == len(want) and all(w == g or w == BY_LIT and g[0] == "num" for w, g in zip(want, got)), \
            f"{name}: rust-old/src reads `{' '.join(v for _k, v in got)}`"
        lits += [g[1] for w, g in zip(want, got) if w == BY_LIT]
        # The parameters: `name: type` at depth 1 of the signature's parentheses.
        j, depth, params, cur = want.index(("p", "(")), 0, [], []
        for t in want[j:]:
            depth += {("p", "("): 1, ("p", "["): 1, ("p", ")"): -1, ("p", "]"): -1}.get(t, 0)
            if depth == 0:
                break
            if depth == 1 and t == ("p", ","):
                params.append(cur)
                cur = []
            elif not (depth == 1 and t == ("p", "(") and not cur):
                cur.append(t[1])
        params = [p for p in params + [cur] if p]
        letter = {"f64": "f", "&[(f64,f64)]": "p", "usize": "u", "&str": "s"}
        shapes[name] = "".join(letter["".join(p[2:])] for p in params)
        assert all(p[1] == ":" for p in params), params
    return pub, shapes, lits


class ByRow:
    """One call's trace for the coverage checks: `step` names the check running when a refusal fires."""

    def __init__(self):
        self.step, self.info = None, {}

    def check(self, step, validator, x):
        self.step = step
        validator(x)


def by_probability(p):
    """validate_probability: validate_finite, then `!(0.0..=1.0).contains(&p)`, i.e. `0.0 <= p && p <= 1.0` (−0.0
    passes, as it equals 0.0); either refusal is InvalidParameter."""
    v_finite(p)
    if not (f_cmp(0.0, "<=", p) and f_cmp(p, "<=", 1.0)):
        raise Refusal(IP)


def by_unit_weight(x):
    """validate_finite, then the fn's own `!(0.0..=1.0).contains(&x)` (base_rate_weight, conservatism)."""
    v_finite(x)
    if not (f_cmp(0.0, "<=", x) and f_cmp(x, "<=", 1.0)):
        raise Refusal(IP)


def by_logit(p):
    return ln(ieee_div(p, ieee_sub(1.0, p)))                     # `math::ln(p / (1.0 - p))`


def by_logistic(x):
    return ieee_div(1.0, ieee_add(1.0, exp(neg(x)), F64))        # `1.0 / (1.0 + math::exp(-x))`


def by_ratio_kind(ratio, lh, lc):
    """What log_likelihood_ratio's `ratio` is, for the coverage checks."""
    w = bits(ratio)
    if w == 1 << 52:
        return "exactly f64::MIN_POSITIVE"
    if w == (1 << 52) - 1:
        return "the largest subnormal"
    if is_normal_b(w):
        return "normal"
    if 0 < w < 1 << 52:
        return "subnormal"
    if w == 0 or w == SIGN:
        return "exactly 0"
    if math.isinf(ratio):
        return "-inf (a -0.0 complement)" if w >> 63 else "exactly inf" if lc == 0.0 else "overflowing to inf"
    return "NaN"


def by_log_likelihood_ratio(lh, lc, row):
    if f_cmp(lh, "==", 0.0) and f_cmp(lc, "==", 0.0):            # ±0.0 both
        row.info.setdefault("llr", []).append("a zero pair")
        raise Refusal(CE)
    ratio = ieee_div(lh, lc)
    row.info.setdefault("llr", []).append(by_ratio_kind(ratio, lh, lc))
    if is_normal_b(bits(ratio)):
        return ln(ratio)
    return ieee_sub(ln(lh), ln(lc))                              # `math::ln(likelihood) - math::ln(…)`


def by_bayes_posterior(prior, lh, lc, row):
    row.check("prior", by_probability, prior)
    row.check("likelihood", by_probability, lh)
    row.check("likelihood_complement", by_probability, lc)
    row.step = "P(E)"
    t1 = ieee_mul(lh, prior)
    t2 = ieee_mul(lc, ieee_sub(1.0, prior))
    pe = ieee_add(t1, t2, F64)                                   # `likelihood * prior + likelihood_complement * (…)`
    row.info.update(t1=t1, t2=t2, pe=pe, factors=((lh, prior), (lc, ieee_sub(1.0, prior))))
    if f_cmp(pe, "<=", 0.0):
        raise Refusal(CE)
    return ieee_div(ieee_mul(lh, prior), pe)                     # `(likelihood * prior) / p_evidence`


def by_likelihood_ratio(lh, lc, row):
    row.check("likelihood", by_probability, lh)
    row.step = "likelihood_complement"
    # `lc <= 0.0 || lc > 1.0 || !lc.is_finite()`: NaN fails both comparisons and is caught by the last test.
    if f_cmp(lc, "<=", 0.0) or f_cmp(lc, ">", 1.0) or not is_finite_b(bits(lc)):
        raise Refusal(IP)
    return ieee_div(lh, lc)                                      # no finite check: a subnormal lc may give +inf


def by_posterior_odds(po, lr, row):
    row.check("prior_odds finite", v_finite, po)
    row.check("lr finite", v_finite, lr)
    row.step = "prior_odds sign"
    if f_cmp(po, "<", 0.0):
        raise Refusal(IP)
    row.step = "lr sign"
    if f_cmp(lr, "<", 0.0):
        raise Refusal(IP)
    row.step = "product"
    return finite_result(ieee_mul(po, lr))


def by_odds_to_probability(odds, row):
    if is_nan_b(bits(odds)) or f_cmp(odds, "<", 0.0):
        return NAN_Q                                             # `f64::NAN`
    if not is_finite_b(bits(odds)):
        return 1.0
    return ieee_div(odds, ieee_add(1.0, odds, F64))


def by_probability_to_odds(p, row):
    row.check("p finite", v_finite, p)
    row.step = "p range"
    if not (f_cmp(0.0, "<=", p) and f_cmp(p, "<", 1.0)):        # `(0.0..1.0).contains(&p)`: 1.0 itself refused
        raise Refusal(IP)
    return ieee_div(p, ieee_sub(1.0, p))


def by_base_rate_neglect(prior, lh, lc, weight, row):
    row.check("prior", by_probability, prior)
    row.check("likelihood", by_probability, lh)
    row.check("likelihood_complement", by_probability, lc)
    row.check("base_rate_weight", by_unit_weight, weight)
    # `base_rate_weight * prior + (1.0 - base_rate_weight) * <neutral>`
    ep = ieee_add(ieee_mul(weight, prior), ieee_mul(ieee_sub(1.0, weight), BY_SRC["neutral"]), F64)
    row.info["effective_prior"] = ep
    inner = ByRow()
    try:
        return by_bayes_posterior(ep, lh, lc, inner)
    finally:
        row.step = "bayes_posterior " + inner.step
        row.info.update(inner.info)


def by_conservative_updating(prior, lh, lc, c, row):
    row.check("prior", by_probability, prior)
    row.check("likelihood", by_probability, lh)
    row.check("likelihood_complement", by_probability, lc)
    row.check("conservatism", by_unit_weight, c)
    row.step = "log_likelihood_ratio"
    llr = by_log_likelihood_ratio(lh, lc, row)                   # before the `c == 0` shortcut
    if f_cmp(c, "==", 0.0):                                      # −0.0 too
        row.step = "c == 0"
        return prior
    row.step = "update"
    log_odds = ieee_add(by_logit(prior), ieee_mul(c, llr), F64)  # `logit(prior) + conservatism * llr`
    row.info["log_odds"] = log_odds
    if is_nan_b(bits(log_odds)):
        raise Refusal(CE)
    return by_logistic(log_odds)


def by_evidence(lh, lc):
    """validate_evidence: likelihood, then likelihood_complement; any refusal InvalidParameter."""
    by_probability(lh)
    by_probability(lc)


def by_sequential_update(prior, pairs, row):
    row.check("prior", by_probability, prior)
    info = row.info
    if not pairs:
        row.step = "empty"
        return prior
    odds = ieee_div(prior, ieee_sub(1.0, prior))                 # `prior / (1.0 - prior)`
    info["start"] = odds
    if is_normal_b(bits(odds)):
        in_range = True
        info["fast"] = []                                        # (ratio, odds) after each step
        for i, (lh, lc) in enumerate(pairs):
            row.step = f"fast {i}"
            by_evidence(lh, lc)
            ratio = ieee_div(lh, lc)
            odds = ieee_mul(odds, ratio)                         # `odds *= ratio`
            info["fast"].append((ratio, odds))
            if not (is_normal_b(bits(ratio)) and is_normal_b(bits(odds))):
                in_range = False
                break
        if in_range:
            row.step = "fast done"
            return ieee_div(odds, ieee_add(1.0, odds, F64))
    return by_sequential_update_log_odds(prior, pairs, row)


def by_sequential_update_log_odds(prior, pairs, row):
    log_odds = by_logit(prior)
    row.info["log_start"] = log_odds
    for i, (lh, lc) in enumerate(pairs):
        row.step = f"log {i}"
        by_evidence(lh, lc)
        try:
            llr = by_log_likelihood_ratio(lh, lc, row)
        except Refusal:
            raise Refusal(CE) from None                          # `.map_err(|e| ComputationError(…))`
        log_odds = ieee_add(log_odds, llr, F64)                  # `log_odds += …`
        if is_nan_b(bits(log_odds)):
            row.step = f"log {i} nan"
            raise Refusal(CE)
    row.step = "log done"
    row.info["log_odds"] = log_odds
    return by_logistic(log_odds)


BY_FNS = {  # fn: (class, input shape, model, the error variants it can return)
    BY + "bayes_posterior": ("B", "fff", by_bayes_posterior, {IP, CE}),
    BY + "likelihood_ratio": ("B", "ff", by_likelihood_ratio, {IP}),
    BY + "posterior_odds": ("B", "ff", by_posterior_odds, {IP, CE}),
    BY + "odds_to_probability": ("B", "f", by_odds_to_probability, set()),
    BY + "probability_to_odds": ("B", "f", by_probability_to_odds, {IP}),
    BY + "base_rate_neglect": ("B", "ffff", by_base_rate_neglect, {IP, CE}),
    BY + "conservative_updating": ("C", "ffff", by_conservative_updating, {IP, CE}),
    BY + "sequential_update": ("C", "fp", by_sequential_update, {IP, CE}),
}
BY_EDGES = {  # fn: the branch points and check-order cases the rows must reach (by_edges' names)
    "bayes_posterior": ["prior refused", "likelihood refused", "likelihood_complement refused",
                        "a refusal where the raw P(E) is <= 0", "P(E) <= 0 from zero terms",
                        "P(E) <= 0 from non-zero terms that underflow", "P(E) -0.0 refused", "P(E) subnormal accepted",
                        "a -0.0 posterior", "a posterior of 1"],
    "likelihood_ratio": ["likelihood refused", "likelihood_complement +0.0 refused",
                         "likelihood_complement -0.0 refused", "likelihood_complement > 1 refused",
                         "likelihood_complement 1 + 2^-52 refused", "likelihood_complement NaN refused",
                         "likelihood_complement +inf refused", "likelihood_complement < 0 refused",
                         "likelihood_complement 1 accepted", "likelihood_complement the least subnormal accepted",
                         "an overflow to +inf (Ok)", "a -0.0 likelihood gives -0.0"],
    "posterior_odds": ["prior_odds non-finite refused", "lr non-finite refused", "prior_odds < 0 refused",
                       "lr < 0 refused", "prior_odds -0.0 accepted", "lr -0.0 accepted", "a -0.0 product",
                       "an overflow (ComputationError)", "the product underflows to 0",
                       "a sign refusal before an overflow", "the product exactly f64::MAX"],
    "odds_to_probability": ["NaN gives NaN", "negative gives NaN", "-inf gives NaN", "+inf gives 1",
                            "-0.0 gives -0.0", "+0.0 gives +0.0", "f64::MAX gives 1", "a subnormal odds",
                            "the least negative subnormal gives NaN"],
    "probability_to_odds": ["p non-finite refused", "p < 0 refused", "p == 1 refused", "p > 1 refused",
                            "p just below 1", "-0.0 gives -0.0", "+0.0 gives +0.0", "p the least subnormal"],
    "base_rate_neglect": ["prior refused", "likelihood refused", "likelihood_complement refused",
                          "base_rate_weight non-finite refused", "base_rate_weight < 0 refused",
                          "base_rate_weight > 1 refused", "base_rate_weight -0.0 accepted",
                          "base_rate_weight 0 (full neglect)", "base_rate_weight 1 (rational)",
                          "ComputationError", "a weight refusal with impossible evidence"],
    "conservative_updating": ["conservatism non-finite refused", "conservatism < 0 refused",
                              "conservatism > 1 refused", "a probability refused",
                              "a probability refusal with impossible evidence",
                              "a conservatism refusal with impossible evidence", "c = 0 shortcut",
                              "c = -0.0 shortcut", "c = 0 shortcut keeps a -0.0 prior",
                              "impossible evidence refused with c = 0", "impossible evidence refused with c = -0.0",
                              "impossible evidence refused with c > 0", "the NaN update: prior 1, llr -inf",
                              "the NaN update: prior 0, llr +inf", "the NaN update: prior -0.0, llr +inf",
                              "llr ratio normal", "llr ratio exactly f64::MIN_POSITIVE",
                              "llr ratio the largest subnormal", "llr ratio subnormal", "llr ratio overflowing to inf",
                              "llr ratio exactly 0", "llr ratio exactly inf", "llr ratio -inf (a -0.0 complement)",
                              "conclusive evidence with 0 < c < 1, 0 < prior < 1", "logistic saturates to 0",
                              "logistic saturates to 1", "a certain prior stays certain under finite evidence",
                              "an Ok strictly inside (0, 1)"],
    "sequential_update": ["prior refused", "prior refused, an empty list", "prior refused with an impossible pair",
                          "an empty list", "an empty list keeps a -0.0 prior", "the fast path completes",
                          "log path: starting odds 0 (prior 0)", "log path: starting odds -0.0 (prior -0.0)",
                          "log path: starting odds inf (prior 1)", "log path: starting odds subnormal",
                          "fast path: starting odds exactly f64::MIN_POSITIVE",
                          "log path: a ratio exactly 0", "log path: a ratio exactly inf", "log path: a ratio NaN (0/0)",
                          "log path: a ratio -inf (a -0.0 complement)", "log path: a ratio subnormal",
                          "log path: a ratio the largest subnormal", "log path: a ratio overflowing to inf",
                          "fast path: a ratio exactly f64::MIN_POSITIVE",
                          "log path: the running odds leave from below", "log path: the running odds leave from above",
                          "fast path: running odds exactly f64::MIN_POSITIVE",
                          "fast path: running odds one ulp above f64::MIN_POSITIVE",
                          "fast path: running odds exactly f64::MIN_POSITIVE from a tie",
                          "fast path: running odds one ulp below f64::MAX",
                          "log path: running odds overflow, the exact product within an ulp of 2^1024",
                          "the log path completes", "the log path saturates to 0", "the log path saturates to 1",
                          "log path ComputationError: a zero pair", "log path ComputationError: inf - inf",
                          "an invalid pair after an impossible one", "an invalid pair on the fast path",
                          "an invalid pair on the log path, from the start",
                          "an invalid pair on the log path, after the fast path left",
                          "the fast path leaves, the log path completes", "a long chain (over 100 pairs)",
                          "log path: running odds the largest subnormal (two normal factors)",
                          "fast path: running odds exactly f64::MAX", "an invalid pair before an impossible one"],
}
BY_GAPS = {}  # fn: branch points the corpus does not reach yet (reported, not failed); model 2's three are in BY_EDGES


def by_args(fn, ins):
    """The row's inputs as the model's arguments, or None when they are not the fn's shape: `f` an f64; `p` a `v:n`
    token then n pairs as 2n f64s, the last argument."""
    shape = BY_FNS[fn][1]
    is_f = lambda x: isinstance(x, float)                                       # noqa: E731
    if shape.endswith("p"):
        m = len(shape) - 1
        if len(ins) < m + 1 or not all(is_f(x) for x in ins[:m]) or not (isinstance(ins[m], tuple)
                                                                         and ins[m][0] == "v" and ins[m][1] >= 0):
            return None
        n, rest = ins[m][1], ins[m + 1:]
        if len(rest) != 2 * n or not all(is_f(x) for x in rest):
            return None
        return list(ins[:m]) + [[(rest[2 * j], rest[2 * j + 1]) for j in range(n)]]
    if len(ins) != len(shape) or not all(is_f(x) for x in ins):
        return None
    return list(ins)


def by_same(want, got):
    """One output token bit for bit: an f64 by its bits (NaN's and zeros' signs included), an `E:` by its variant."""
    if type(want) is not type(got):
        return False
    return bits(want) == bits(got) if isinstance(want, float) else want == got


def by_edges(name, args, outcome, want, row):
    """The BY_EDGES names one row reaches, from the model's trace (`row.step`, `row.info`)."""
    e, ok, step, info = set(), outcome == "ok", row.step, row.info
    wb = bits(want) if ok else None
    one, max_w, minp_w = bits(1.0), bits(sys.float_info.max), 1 << 52
    if name in ("bayes_posterior", "base_rate_neglect") and outcome == CE:
        (a, b), (c, d) = info["factors"]
        e.add("P(E) <= 0 from non-zero terms that underflow" if any(x != 0.0 and y != 0.0 for x, y in ((a, b), (c, d)))
              else "P(E) <= 0 from zero terms")
        if bits(info["pe"]) == SIGN:
            e.add("P(E) -0.0 refused")
    if name == "bayes_posterior":
        if outcome == IP:
            e.add(f"{step} refused")
            prior, lh, lc = args
            if f_cmp(ieee_add(ieee_mul(lh, prior), ieee_mul(lc, ieee_sub(1.0, prior)), F64), "<=", 0.0):
                e.add("a refusal where the raw P(E) is <= 0")
        elif ok:
            if 0 < bits(info["pe"]) < minp_w:
                e.add("P(E) subnormal accepted")
            e.add({SIGN: "a -0.0 posterior", one: "a posterior of 1"}.get(wb, ""))
    elif name == "likelihood_ratio":
        lh, lc = args
        if outcome == IP and step == "likelihood":
            e.add("likelihood refused")
        elif outcome == IP:
            w = bits(lc)
            e.add({0: "likelihood_complement +0.0 refused", SIGN: "likelihood_complement -0.0 refused",
                   bits(math.inf): "likelihood_complement +inf refused",
                   one + 1: "likelihood_complement 1 + 2^-52 refused"}.get(w, ""))
            if is_nan_b(w):
                e.add("likelihood_complement NaN refused")
            elif f_cmp(lc, ">", 1.0):
                e.add("likelihood_complement > 1 refused")
            elif f_cmp(lc, "<", 0.0):
                e.add("likelihood_complement < 0 refused")
        else:
            e.add({one: "likelihood_complement 1 accepted",
                   1: "likelihood_complement the least subnormal accepted"}.get(bits(lc), ""))
            if math.isinf(want):
                e.add("an overflow to +inf (Ok)")
            if bits(lh) == SIGN and wb == SIGN:
                e.add("a -0.0 likelihood gives -0.0")
    elif name == "posterior_odds":
        po, lr = args
        if outcome == IP:
            e.add({"prior_odds finite": "prior_odds non-finite refused", "lr finite": "lr non-finite refused",
                   "prior_odds sign": "prior_odds < 0 refused", "lr sign": "lr < 0 refused"}[step])
            if step.endswith("sign") and math.isinf(ieee_mul(po, lr)):
                e.add("a sign refusal before an overflow")
        elif outcome == CE:
            e.add("an overflow (ComputationError)")
        else:
            if bits(po) == SIGN:
                e.add("prior_odds -0.0 accepted")
            if bits(lr) == SIGN:
                e.add("lr -0.0 accepted")
            if wb == SIGN:
                e.add("a -0.0 product")
            if wb == max_w:
                e.add("the product exactly f64::MAX")
            if want == 0.0 and po != 0.0 and lr != 0.0:
                e.add("the product underflows to 0")
    elif name == "odds_to_probability":
        (odds,) = args
        w = bits(odds)
        if is_nan_b(w):
            e.add("NaN gives NaN")
        elif w == bits(-math.inf):
            e.add("-inf gives NaN")
        elif f_cmp(odds, "<", 0.0):
            e.add("the least negative subnormal gives NaN" if w == SIGN | 1 else "negative gives NaN")
        e.add({bits(math.inf): "+inf gives 1", SIGN: "-0.0 gives -0.0", 0: "+0.0 gives +0.0",
               max_w: "f64::MAX gives 1" if wb == one else ""}.get(w, "a subnormal odds" if 0 < w < minp_w else ""))
    elif name == "probability_to_odds":
        (p,) = args
        if outcome == IP:
            e.add("p non-finite refused" if step == "p finite" else "p == 1 refused" if p == 1.0
                  else "p > 1 refused" if f_cmp(p, ">", 1.0) else "p < 0 refused")
        else:
            e.add({one - 1: "p just below 1", SIGN: "-0.0 gives -0.0", 0: "+0.0 gives +0.0",
                   1: "p the least subnormal"}.get(bits(p), ""))
    elif name == "base_rate_neglect":
        lh, lc, weight = args[1], args[2], args[3]
        if outcome == IP and step == "base_rate_weight":
            e.add("base_rate_weight non-finite refused" if not is_finite_b(bits(weight))
                  else "base_rate_weight < 0 refused" if f_cmp(weight, "<", 0.0) else "base_rate_weight > 1 refused")
            if lh == 0.0 and lc == 0.0:
                e.add("a weight refusal with impossible evidence")
        elif outcome == IP:
            e.add(f"{step} refused")
        elif outcome == CE:
            e.add("ComputationError")
        if outcome != IP:
            e.add({SIGN: "base_rate_weight -0.0 accepted", 0: "base_rate_weight 0 (full neglect)",
                   one: "base_rate_weight 1 (rational)"}.get(bits(weight), ""))
    elif name == "conservative_updating":
        prior, lh, lc, c = args
        cw = bits(c)
        if outcome == IP and step == "conservatism":
            e.add("conservatism non-finite refused" if not is_finite_b(cw)
                  else "conservatism < 0 refused" if f_cmp(c, "<", 0.0) else "conservatism > 1 refused")
            if lh == 0.0 and lc == 0.0:
                e.add("a conservatism refusal with impossible evidence")
        elif outcome == IP:
            e.add("a probability refused")
            if lh == 0.0 and lc == 0.0:
                e.add("a probability refusal with impossible evidence")
        elif outcome == CE and step == "log_likelihood_ratio":
            e.add({0: "impossible evidence refused with c = 0", SIGN: "impossible evidence refused with c = -0.0"}
                  .get(cw, "impossible evidence refused with c > 0"))
        elif outcome == CE:
            e.add({bits(1.0): "the NaN update: prior 1, llr -inf", 0: "the NaN update: prior 0, llr +inf",
                   SIGN: "the NaN update: prior -0.0, llr +inf"}[bits(prior)])
        inside = f_cmp(0.0, "<", prior) and f_cmp(prior, "<", 1.0)
        if outcome != IP and info.get("llr") and step != "c == 0":         # the llr feeds the update
            e.add("llr ratio " + info["llr"][0])
            conclusive = info["llr"][0] in ("exactly 0", "exactly inf", "-inf (a -0.0 complement)")
            if ok and conclusive and inside and f_cmp(0.0, "<", c) and f_cmp(c, "<", 1.0):
                e.add("conclusive evidence with 0 < c < 1, 0 < prior < 1")
        if ok and step == "c == 0":
            e.add("c = -0.0 shortcut" if cw == SIGN else "c = 0 shortcut")
            if bits(prior) == SIGN:
                e.add("c = 0 shortcut keeps a -0.0 prior")
        elif ok:
            lo = info["log_odds"]
            if math.isfinite(lo) and want in (0.0, 1.0):
                e.add(f"logistic saturates to {int(want)}")
            if prior == 1.0 and want == 1.0 and info["llr"][0] in ("normal", "subnormal", "overflowing to inf"):
                e.add("a certain prior stays certain under finite evidence")
            if 0.0 < want < 1.0:
                e.add("an Ok strictly inside (0, 1)")
    elif name == "sequential_update":
        prior, pairs = args
        zero_pair = [j for j, (lh, lc) in enumerate(pairs) if lh == 0.0 and lc == 0.0]
        if step == "prior":
            e.add("prior refused")
            e.add("prior refused, an empty list" if not pairs else "prior refused with an impossible pair"
                  if zero_pair else "")
        elif step == "empty":
            e.add("an empty list keeps a -0.0 prior" if bits(prior) == SIGN else "an empty list")
            return e - {""}
        if len(pairs) > 100 and outcome != IP:
            e.add("a long chain (over 100 pairs)")
        start = info.get("start")
        fast = info.get("fast")
        if start is not None and fast is None:
            sw = bits(start)
            e.add({0: "log path: starting odds 0 (prior 0)", SIGN: "log path: starting odds -0.0 (prior -0.0)",
                   bits(math.inf): "log path: starting odds inf (prior 1)"}
                  .get(sw, "log path: starting odds subnormal" if 0 < sw < minp_w else ""))
            if outcome == IP:
                e.add("an invalid pair on the log path, from the start")
        if fast is not None:
            if bits(start) == minp_w:
                e.add("fast path: starting odds exactly f64::MIN_POSITIVE")
            prev = start
            for ratio, odds in fast:
                ow = bits(odds)
                if bits(ratio) == minp_w:
                    e.add("fast path: a ratio exactly f64::MIN_POSITIVE")
                if ow == minp_w:
                    e.add("fast path: running odds exactly f64::MIN_POSITIVE")
                    if is_normal_b(bits(ratio)) and Fraction(prev) * Fraction(ratio) < MIN_POSITIVE_Q:
                        e.add("fast path: running odds exactly f64::MIN_POSITIVE from a tie")
                e.add({minp_w + 1: "fast path: running odds one ulp above f64::MIN_POSITIVE",
                       max_w - 1: "fast path: running odds one ulp below f64::MAX",
                       max_w: "fast path: running odds exactly f64::MAX"}.get(ow, ""))
                if is_normal_b(bits(ratio)) and ow == minp_w - 1:
                    e.add("log path: running odds the largest subnormal (two normal factors)")
                if is_normal_b(bits(ratio)) and math.isinf(odds) and \
                        Fraction(prev) * Fraction(ratio) <= Fraction(2) ** 1024 + Fraction(2) ** 971:
                    e.add("log path: running odds overflow, the exact product within an ulp of 2^1024")
                prev = odds
            if outcome == IP and step.startswith("fast"):
                e.add("an invalid pair on the fast path")
            if step == "fast done":
                e.add("the fast path completes")
            left = not step.startswith("fast")
            if left:
                ratio, odds = fast[-1]
                rk = by_ratio_kind(ratio, *pairs[len(fast) - 1])
                if not is_normal_b(bits(ratio)):
                    e.add("log path: a ratio " + ("NaN (0/0)" if rk == "NaN" else rk))
                    if rk == "the largest subnormal":
                        e.add("log path: a ratio subnormal")
                else:
                    e.add("log path: the running odds leave from " + ("above" if math.isinf(odds) else "below"))
                if outcome == IP:
                    e.add("an invalid pair on the log path, after the fast path left")
                if ok:
                    e.add("the fast path leaves, the log path completes")
        if step == "log done":
            e.add("the log path completes")
            if math.isfinite(info["log_odds"]) and want in (0.0, 1.0):
                e.add(f"the log path saturates to {int(want)}")
        if outcome == CE:
            e.add("log path ComputationError: " + ("inf - inf" if step.endswith("nan") else "a zero pair"))
            i = int(step.split(" ")[1])
            if any(not (f_cmp(0.0, "<=", x) and f_cmp(x, "<=", 1.0)) or not is_finite_b(bits(x))
                   for pair in pairs[i + 1:] for x in pair):
                e.add("an invalid pair after an impossible one")
        if outcome == IP and step != "prior":
            # Would a later pair be impossible (a zero pair, or ∞ − ∞) once the invalid ones are made neutral?
            unit = lambda x: is_finite_b(bits(x)) and f_cmp(0.0, "<=", x) and f_cmp(x, "<=", 1.0)    # noqa: E731
            again = ByRow()
            try:
                by_sequential_update(prior, [q if unit(q[0]) and unit(q[1]) else (0.5, 0.5) for q in pairs], again)
            except Refusal as r:
                if str(r) == CE and int(again.step.split(" ")[1]) > int(step.split(" ")[1]):
                    e.add("an invalid pair before an impossible one")
    e.discard("")
    return e


def check_bayesian(root, rows, notes):
    """Every bayesian row re-derived bit for bit, no ADR 0002 note (no usize, enum or JSON here: each note describes its
    own call), and the grid's coverage. Returns (fails, the source read and the edges reached: a description)."""
    fails = []
    try:
        pub, shapes, lits = bayesian_from_source(root)
    except AssertionError as exc:
        return [f"bayesian.rs differs from the transcription: {exc}"], "-"
    if len(lits) != 1:
        return [f"bayesian.rs's modelled text holds {len(lits)} literals read, the model takes one"], "-"
    BY_SRC["neutral"] = lit_f64(lits[0])
    if set(pub) != {fn[len(BY):] for fn in BY_FNS}:
        fails.append(f"bayesian.rs's pub fns {sorted(pub)} differ from the modelled {sorted(BY_FNS)}")
    for fn, (_c, shape, _m, _e) in BY_FNS.items():
        if shapes.get(fn[len(BY):]) != shape:
            fails.append(f"{fn}'s parameters read as {shapes.get(fn[len(BY):])}, the model takes {shape}")
    vnames = [n for n, _ in error_variants(root)]
    for code in (IP, CE):
        if code[2:] not in vnames:
            fails.append(f"{code[2:]} is no BodhError variant in rust-old/src/error.rs")
    seen = {}                         # fn → its outcomes ("ok" or an E: token)
    edges = {}                        # fn's short name → the BY_EDGES names reached
    pairs_total = longest = 0
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if fn not in BY_FNS:
            fails.append(f"line {k}: {fn} is not a bayesian fn")
            continue
        if cls != BY_FNS[fn][0]:
            fails.append(f"line {k}: {fn} is class {cls}, must be {BY_FNS[fn][0]}")
        if "ADR" in note or not note.startswith(fn + "("):
            fails.append(f"line {k}: the note {note[:50]!r} is not a description of the {fn} call")
        args = by_args(fn, ins)
        if args is None:
            fails.append(f"line {k}: {fn}: the inputs {ins[:6]} are not its shape {BY_FNS[fn][1]}")
            continue
        if len(outs) != 1:
            fails.append(f"line {k}: {fn} has {len(outs)} outputs")
            continue
        if fn == BY + "sequential_update":
            pairs_total += len(args[1])
            longest = max(longest, len(args[1]))
        row = ByRow()
        try:
            want = BY_FNS[fn][2](*args, row)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        if not by_same(want, outs[0]):
            shown = ins if len(ins) <= 8 else ins[:8] + ["…"]
            tok = lambda x: f"f:{bits(x):016x} ({x!r})" if isinstance(x, float) else repr(x)    # noqa: E731
            fails.append(f"line {k}: {fn}{tuple(shown)} = {tok(outs[0])}, the model gives {tok(want)}")
        seen.setdefault(fn, set()).add(outcome)
        name = fn[len(BY):]
        edges.setdefault(name, set()).update(by_edges(name, args, outcome, want, row))
    # Coverage: every fn, each outcome it can have, and the edges of BY_EDGES.
    for fn, (_c, _s, _m, errs) in BY_FNS.items():
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
            continue
        missing = ({"ok"} | errs) - seen[fn]
        extra = seen[fn] - ({"ok"} | errs)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    for name, whats in BY_EDGES.items():
        for what in whats:
            if what not in edges.get(name, set()):
                fails.append(f"coverage: no {name} row with {what}")
    reached = sum(len(set(w) & edges.get(n, set())) for n, w in BY_EDGES.items())
    gaps = [f"{n}: {w}" for n, ws in BY_GAPS.items() for w in ws if w not in edges.get(n, set())]
    read = (f"every fn's text and base_rate_neglect's `{lits[0]}` read independently; {reached} of "
            f"{sum(len(w) for w in BY_EDGES.values())} branch points and check-order cases reached"
            + (f", {len(gaps)} known gaps not yet ({'; '.join(gaps)})" if gaps else "")
            + f"; sequential_update over {pairs_total} evidence pairs, the longest list {longest}")
    return fails, read


# perception.rs, one fn each, probit too: comparisons by f_cmp, `-x` by neg, `q.abs()` by f_abs, every `+ − × ÷` exact
# and rounded once, math::ln MPFR's, math::sqrt irt_sqrt (the integer square root's candidate, proved by bracketing).
# perception_from_source matches each fn's whole text, signature to closing brace, token for token against
# rust-old/src (strings blank), and reads there, as PC_LIT placeholders, probit's six `const [f64; 8]` arrays (AS241's
# 48 coefficients, `_`-separated, with exponents), its six other literals and criterion_c's `0.5`; each is its exact
# decimal rounded once to nearest, ties to even (lit_f64). horner's `acc * x + c` folds from +0.0, the product rounded,
# then the sum: no fused multiply-add. probit never returns −0.0 (q is +0.0 only at p = ½, where q · A(r) / B(r) is
# +0.0), so d′ is +0.0 at h = f and never −0.0, and criterion_c's `-0.5 * (z_hit + z_fa)` is −0.0 wherever the sum is
# +0.0, never +0.0. Every error is InvalidParameter, so new's check order is shown by coverage (ByRow's step), not by a
# variant.

PC = "perception::"
PC_SRC = {}             # filled by check_perception: "coeffs" {A … F: 8 f64s}, "lits" {name: f64}, "bounds" {bits: …}
PC_LIT = ("id", "LITERAL")      # in a PC_SOURCE text, a placeholder for one float literal, read from the source
PC_ARRAYS = "ABCDEF"
PC_PROBIT_LITS = ("half", "central", "r0", "split", "mid", "far")   # probit's literals after its arrays, in text order
PC_SOURCE = {  # fn: its whole text as 1.1.0 writes it (strings blank)
    "new": """pub fn new(hit_rate: f64, false_alarm_rate: f64) -> Result<Self> {
        validate_finite(hit_rate, "")?; validate_finite(false_alarm_rate, "")?;
        if hit_rate <= 0.0 || hit_rate >= 1.0 { return Err(BodhError::InvalidParameter("".into(),)); }
        if false_alarm_rate <= 0.0 || false_alarm_rate >= 1.0 {
            return Err(BodhError::InvalidParameter("".into(),)); }
        Ok(Self { hit_rate, false_alarm_rate, }) }""",
    "d_prime": """pub fn d_prime(hit_rate: f64, false_alarm_rate: f64) -> Result<f64> {
        let sd = SignalDetection::new(hit_rate, false_alarm_rate)?;
        let z_hit = probit(sd.hit_rate); let z_fa = probit(sd.false_alarm_rate);
        Ok(z_hit - z_fa) }""",
    "criterion_c": """pub fn criterion_c(hit_rate: f64, false_alarm_rate: f64) -> Result<f64> {
        let sd = SignalDetection::new(hit_rate, false_alarm_rate)?;
        let z_hit = probit(sd.hit_rate); let z_fa = probit(sd.false_alarm_rate);
        Ok(-LITERAL * (z_hit + z_fa)) }""",
    "probit": "fn probit(p: f64) -> f64 {"
              + "".join(f"const {a}: [f64; 8] = [" + "LITERAL, " * 8 + "];" for a in PC_ARRAYS) + """
        #[inline(always)]
        fn horner(coeffs: &[f64; 8], x: f64) -> f64 { coeffs.iter().fold(0.0, |acc, &c| acc * x + c) }
        let q = p - LITERAL;
        if q.abs() <= LITERAL { let r = LITERAL - q * q; return q * horner(&A, r) / horner(&B, r); }
        let tail = if q < 0.0 { p } else { 1.0 - p };
        let r = math::sqrt(-math::ln(tail));
        let x = if r <= LITERAL { let r = r - LITERAL; horner(&C, r) / horner(&D, r) }
            else { let r = r - LITERAL; horner(&E, r) / horner(&F, r) };
        if q < 0.0 { -x } else { x } }""",
}
PC_USE = "use crate::math; use serde::{Deserialize, Serialize}; use crate::error::{BodhError, Result, validate_finite};"
PC_PUB = {"SignalDetection::new", "d_prime", "criterion_c", "GestaltPrinciple::relative_strength"}


def perception_from_source(root):
    """From rust-old/src/perception.rs's library code, with lex: the `use` lines that open it (PC_USE); its items, which
    must be one struct (SignalDetection), one enum (GestaltPrinciple), one `impl` of each, the six consts of probit and
    the fns of PC_SOURCE with probit's inner horner and the enum's table fn; each PC_SOURCE fn found once and equal
    token for token to its text, PC_LIT matching one float literal, read there; SignalDetection's fields (struct_fields)
    and GestaltPrinciple's variants and `relative_strength` table (unit_enum_from_source). Returns (the pub fns, {fn:
    its literals' texts in text order}, the fields, the variants, the table)."""
    toks = library_tokens(root, "perception")
    want = lex(PC_USE)
    assert toks[:len(want)] == want, f"the use lines: {' '.join(v for _k, v in toks[:len(want)])}"
    for item in ("static", "trait", "macro_rules", "type", "mod", "unsafe"):
        assert ("id", item) not in toks, f"a `{item}` in perception.rs"
    after = lambda kw: [toks[i + 1][1] for i in range(len(toks) - 1) if toks[i] == ("id", kw)]     # noqa: E731
    assert after("struct") == ["SignalDetection"], f"the structs {after('struct')}"
    assert after("enum") == ["GestaltPrinciple"], f"the enums {after('enum')}"
    assert after("impl") == ["SignalDetection", "GestaltPrinciple"], f"the impl blocks {after('impl')}"
    assert sorted(after("fn")) == sorted(list(PC_SOURCE) + ["horner", "relative_strength"]), f"the fns {after('fn')}"
    assert after("const") == list(PC_ARRAYS), f"the consts {after('const')}"
    pub, lits = pub_fns(toks), {}
    for name, text in PC_SOURCE.items():
        _b, e = fn_body(toks, name)
        k = next(i for i in range(len(toks) - 1) if toks[i] == ("id", "fn") and toks[i + 1] == ("id", name))
        k -= toks[k - 1] == ("id", "pub")
        want = lex(text)
        got = toks[k:e + 1]
        assert len(got) == len(want) and all(w == g or w == PC_LIT and g[0] == "num" for w, g in zip(want, got)), \
            f"{name}: rust-old/src reads `{' '.join(v for _k, v in got)}`"
        lits[name] = [g[1] for w, g in zip(want, got) if w == PC_LIT]
    fields = struct_fields(toks, "SignalDetection")
    variants, table = unit_enum_from_source(root, "perception", "GestaltPrinciple", "relative_strength")
    return pub, lits, fields, variants, table


def pc_horner(coeffs, x):
    """`coeffs.iter().fold(0.0, |acc, &c| acc * x + c)`: from +0.0, highest degree first, each step's product rounded,
    then its sum."""
    acc = 0.0
    for c in coeffs:
        acc = ieee_add(ieee_mul(acc, x), c, F64)
    return acc


def pc_region(p):
    """probit's branch for p: ("central", q, None) when `q.abs() <= 0.425`, else ("intermediate tail" | "far tail", q,
    r) by `r <= 5.0`, where q is `p - 0.5` and r `math::sqrt(-math::ln(tail))`."""
    lit = PC_SRC["lits"]
    q = ieee_sub(p, lit["half"])
    if f_cmp(f_abs(q), "<=", lit["central"]):
        return "central", q, None
    tail = p if f_cmp(q, "<", 0.0) else ieee_sub(1.0, p)        # `if q < 0.0 { p } else { 1.0 - p }`
    r = irt_sqrt(neg(ln(tail)))                                 # tail ≤ 0.075: −ln(tail) is positive and finite
    return ("intermediate tail" if f_cmp(r, "<=", lit["split"]) else "far tail"), q, r


PC_PROBIT = {}          # p's bits → (z, region, q, r): probit is a pure fn of p, so each argument is computed once


def pc_probit(p):
    w = bits(p)
    if w not in PC_PROBIT:
        lit, cf = PC_SRC["lits"], PC_SRC["coeffs"]
        region, q, r = pc_region(p)
        if region == "central":
            rr = ieee_sub(lit["r0"], ieee_mul(q, q))                                    # `0.180_625 - q * q`
            z = ieee_div(ieee_mul(q, pc_horner(cf["A"], rr)), pc_horner(cf["B"], rr))  # `(q * A(r)) / B(r)`
        else:
            num, den, shift = ("C", "D", lit["mid"]) if region == "intermediate tail" else ("E", "F", lit["far"])
            rr = ieee_sub(r, shift)                                                     # the shadowing `r - 1.6`, …
            x = ieee_div(pc_horner(cf[num], rr), pc_horner(cf[den], rr))
            z = neg(x) if f_cmp(q, "<", 0.0) else x                                     # `if q < 0.0 { -x } else { x }`
        PC_PROBIT[w] = (z, region, q, r)
    return PC_PROBIT[w]


def pc_new(h, f, row):
    """SignalDetection::new: validate_finite on each rate, then each rate's `x <= 0.0 || x >= 1.0` (−0.0 refused, as it
    equals 0.0); every refusal InvalidParameter. Returns (hit_rate, false_alarm_rate)."""
    row.check("hit_rate finite", v_finite, h)
    row.check("false_alarm_rate finite", v_finite, f)
    for step, x in (("hit_rate range", h), ("false_alarm_rate range", f)):
        row.step = step
        if f_cmp(x, "<=", 0.0) or f_cmp(x, ">=", 1.0):
            raise Refusal(IP)
    row.step = "ok"
    return h, f


def pc_z(h, f, row):
    """`let sd = SignalDetection::new(h, f)?;`, then `probit(sd.hit_rate)` and `probit(sd.false_alarm_rate)`."""
    sd = pc_new(h, f, row)
    out = [pc_probit(x) for x in sd]
    row.info["probit"] = [(x,) + t[1:] for x, t in zip(sd, out)]
    return out[0][0], out[1][0]


def pc_d_prime(h, f, row):
    z_hit, z_fa = pc_z(h, f, row)
    return ieee_sub(z_hit, z_fa)                                    # `z_hit - z_fa`


def pc_criterion_c(h, f, row):
    z_hit, z_fa = pc_z(h, f, row)
    return ieee_mul(neg(PC_SRC["lits"]["c_half"]), ieee_add(z_hit, z_fa, F64))   # `-0.5 * (z_hit + z_fa)`


PC_FNS = {  # fn: (class, model, the error variants it can return); each takes two f64s
    PC + "SignalDetection::new": ("A", pc_new, {IP}),
    PC + "d_prime": ("C", pc_d_prime, {IP}),
    PC + "criterion_c": ("C", pc_criterion_c, {IP}),
}
PC_SD = PC + "SignalDetection::"
PC_JSON = {PC_SD + "to_json": "A", PC_SD + "from_json": "A"}
PC_RATES = ("hit_rate", "false_alarm_rate")
PC_CHECK_EDGES = (
    [f"{rate} {what} refused" for rate in PC_RATES for what in ("+0.0", "-0.0", "1", "NaN", "+inf", "-inf", "< 0",
                                                                 "> 1")]
    + [f"{rate} {what} accepted" for rate in PC_RATES for what in ("the least subnormal", "1 - 2^-53")]
    + ["a hit_rate range refusal with a non-finite false_alarm_rate",
       "a hit_rate range refusal with a false_alarm_rate range refusal",
       "a non-finite hit_rate with a non-finite false_alarm_rate",
       "a non-finite hit_rate with an out-of-range false_alarm_rate"])
PC_BOUND_EDGES = ["p < 1/2: the greatest p outside the central region", "p < 1/2: the least p in the central region",
                  "p > 1/2: the greatest p in the central region", "p > 1/2: the least p outside the central region",
                  "p < 1/2: the greatest p in the far tail", "p < 1/2: the least p in the intermediate tail",
                  "p > 1/2: the greatest p in the intermediate tail", "p > 1/2: the least p in the far tail",
                  "p the least subnormal", "p f64::MIN_POSITIVE", "p 1 - 2^-53"]
PC_PROBIT_EDGES = ["central, p < 1/2", "central, p > 1/2", "central, p = 1/2 (q = +0.0)", "intermediate tail, p < 1/2",
                   "intermediate tail, p > 1/2", "far tail, p < 1/2", "far tail, p > 1/2",
                   "|q| exactly 0.425 (central)", "r exactly 5.0 (intermediate tail)"] + PC_BOUND_EDGES
PC_EDGES = {  # fn: the branch points and check-order cases the rows must reach (pc_edges' names)
    "SignalDetection::new": PC_CHECK_EDGES,
    "d_prime": PC_CHECK_EDGES + PC_PROBIT_EDGES + ["d' +0.0 at h == f", "d' < 0", "d' > 0"],
    "criterion_c": PC_CHECK_EDGES + PC_PROBIT_EDGES + ["c -0.0 at h == f == 1/2",
                                                       "c -0.0 from a symmetric pair (h != f)", "c > 0 (conservative)",
                                                       "c < 0 (liberal)"],
}
def pc_flip(lo, hi, pred):
    """(the greatest p with pred false, the least with pred true) for a pred monotone over the positive floats between
    lo (false) and hi (true): bisection on the bit patterns, which order positive floats as their values."""
    a, b = bits(lo), bits(hi)
    assert not pred(lo) and pred(hi), (lo, hi)
    while b - a > 1:
        m = (a + b) // 2
        a, b = (a, m) if pred(from_bits(m)) else (m, b)
    return from_bits(a), from_bits(b)


def pc_bounds():
    """{p's bits: PC_BOUND_EDGES name}: the closest arguments either side of `q.abs() <= 0.425` and of `r <= 5.0`,
    below ½ and above ½, found by pc_flip on pc_region's own branch (each test monotone in p: q = p − 0.5 rounds
    monotonically, ln and sqrt are correctly rounded), and the extreme arguments."""
    central = lambda p: pc_region(p)[0] == "central"                       # noqa: E731
    inter = lambda p: pc_region(p)[0] == "intermediate tail"               # noqa: E731
    out_lo, in_lo = pc_flip(0.05, 0.1, central)
    in_hi, out_hi = pc_flip(0.9, 0.95, lambda p: not central(p))
    far_lo, int_lo = pc_flip(1e-12, 1e-10, inter)
    int_hi, far_hi = pc_flip(0.9999999999, 0.999999999999, lambda p: not inter(p))
    at = [out_lo, in_lo, in_hi, out_hi, far_lo, int_lo, int_hi, far_hi, from_bits(1), from_bits(1 << 52),
          from_bits(bits(1.0) - 1)]
    assert len({bits(p) for p in at}) == len(at) == len(PC_BOUND_EDGES)
    return {bits(p): name for p, name in zip(at, PC_BOUND_EDGES)}


def pc_rate_kind(x):
    w = bits(x)
    named = {0: "+0.0", SIGN: "-0.0", bits(1.0): "1", bits(math.inf): "+inf", bits(-math.inf): "-inf",
             1: "the least subnormal", bits(1.0) - 1: "1 - 2^-53"}
    if w in named:
        return named[w]
    if is_nan_b(w):
        return "NaN"
    return "< 0" if f_cmp(x, "<", 0.0) else "> 1" if f_cmp(x, ">", 1.0) else "inside"


def pc_edges(name, args, outcome, want, row):
    """The PC_EDGES names one row reaches, from the model's trace (`row.step`, `row.info`)."""
    e, (h, f) = set(), args
    inside = lambda x: f_cmp(x, ">", 0.0) and f_cmp(x, "<", 1.0)          # noqa: E731
    if outcome == IP:
        step, f_finite = row.step, is_finite_b(bits(f))
        own, x, other = ("hit_rate", h, f) if step.startswith("hit_rate") else ("false_alarm_rate", f, h)
        if inside(other):
            e.add(f"{own} {pc_rate_kind(x)} refused")
        if step == "false_alarm_rate finite" and not inside(h):
            e.add("a hit_rate range refusal with a non-finite false_alarm_rate")
        if step == "hit_rate range" and f_finite and not inside(f):
            e.add("a hit_rate range refusal with a false_alarm_rate range refusal")
        if step == "hit_rate finite":
            e.add("a non-finite hit_rate with a non-finite false_alarm_rate" if not f_finite
                  else "" if inside(f) else "a non-finite hit_rate with an out-of-range false_alarm_rate")
        e.discard("")
        return e
    for rate, x in zip(PC_RATES, args):
        if pc_rate_kind(x) in ("the least subnormal", "1 - 2^-53"):
            e.add(f"{rate} {pc_rate_kind(x)} accepted")
    lit = PC_SRC["lits"]
    for p, region, q, r in row.info.get("probit", []):
        side = "<" if f_cmp(q, "<", 0.0) else ">"
        e.add("central, p = 1/2 (q = +0.0)" if bits(q) == 0 else f"{region}, p {side} 1/2")
        e.add(PC_SRC["bounds"].get(bits(p), ""))
        if region == "central" and f_cmp(f_abs(q), "==", lit["central"]):
            e.add("|q| exactly 0.425 (central)")
        if r is not None and f_cmp(r, "==", lit["split"]):
            e.add("r exactly 5.0 (intermediate tail)")
    if name == "d_prime":
        if bits(want) == 0 and bits(h) == bits(f):
            e.add("d' +0.0 at h == f")
        e.add("d' < 0" if f_cmp(want, "<", 0.0) else "d' > 0" if f_cmp(want, ">", 0.0) else "")
    elif name == "criterion_c":
        if bits(want) == SIGN:
            e.add("c -0.0 at h == f == 1/2" if bits(h) == bits(f) else "c -0.0 from a symmetric pair (h != f)")
        e.add("c > 0 (conservative)" if f_cmp(want, ">", 0.0) else "c < 0 (liberal)" if f_cmp(want, "<", 0.0) else "")
    e.discard("")
    return e


def check_perception(root, rows, notes):
    """Every perception row re-derived bit for bit (class C too: 0 ulp, zeros' signs included), the ADR 0002 row 16
    notes placed exactly (no row 8: perception has no usize), every other note a description of its call, and the
    grid's coverage. Returns (fails, the source read and the edges reached: a description)."""
    from urllib.parse import unquote_to_bytes
    fails = []
    try:
        pub, lits, fields, variants, table = perception_from_source(root)
    except AssertionError as exc:
        return [f"perception.rs differs from the transcription: {exc}"], "-"
    pl = lits["probit"]
    if len(pl) != 8 * len(PC_ARRAYS) + len(PC_PROBIT_LITS) or len(lits["criterion_c"]) != 1:
        return [f"perception.rs's modelled text holds {len(pl)} + {len(lits['criterion_c'])} literals read, the model "
                f"takes {8 * len(PC_ARRAYS) + len(PC_PROBIT_LITS)} + 1"], "-"
    PC_SRC["coeffs"] = {a: [lit_f64(t) for t in pl[8 * j:8 * j + 8]] for j, a in enumerate(PC_ARRAYS)}
    PC_SRC["lits"] = dict(zip(PC_PROBIT_LITS, (lit_f64(t) for t in pl[8 * len(PC_ARRAYS):])))
    PC_SRC["lits"]["c_half"] = lit_f64(lits["criterion_c"][0])
    PC_PROBIT.clear()
    try:
        PC_SRC["bounds"] = pc_bounds()
    except AssertionError as exc:
        return [f"probit's branch points, from the coefficients and literals read: {exc}"], "-"
    if set(pub) != PC_PUB:
        fails.append(f"perception.rs's pub fns {sorted(pub)} differ from the modelled {sorted(PC_PUB)}")
    if sorted(n for n, _t in fields) != sorted(PC_RATES) or any(t != "f64" for _n, t in fields):
        return fails + [f"SignalDetection's fields {fields}: the model takes the f64s {PC_RATES}"], "-"
    STRUCTS["SignalDetection"] = fields
    vnames = [n for n, _ in error_variants(root)]
    if IP[2:] not in vnames:
        fails.append(f"{IP[2:]} is no BodhError variant in rust-old/src/error.rs")
    gp = UnitEnumRows(PC, "GestaltPrinciple", variants, table, "relative_strength")
    seen = {}                         # fn → its outcomes ("ok" or an E: token; "row", "accepted", "refused" for JSON)
    edges = {}                        # fn's short name → the PC_EDGES names reached
    nonfinite_json = sequence_json = reads = mapped = 0
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if "ADR 0002 row 8" in note:
            fails.append(f"line {k}: an ADR 0002 row 8 note, and perception has no usize: {note[:50]!r}")
        if fn in PC_FNS:
            want_cls = PC_FNS[fn][0]
        elif fn in PC_JSON or fn in gp.kind:
            want_cls = "A"
        else:
            fails.append(f"line {k}: {fn} is not a perception fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        if not (note.startswith(fn + "(") or note.startswith("ADR 0002 row 16: ")):
            fails.append(f"line {k}: the note {note[:50]!r} is not a description of the {fn} call")
        seen.setdefault(fn, set())
        if fn in gp.kind:
            if len(outs) != 1:
                fails.append(f"line {k}: {fn} has {len(outs)} outputs")
                continue
            seen[fn].add("row")
            fails += gp.check(k, fn, ins, outs, note)
            continue
        if fn == PC_SD + "from_json":
            if len(ins) != 1 or not isinstance(ins[0], str) or not ins[0].startswith("s:"):
                fails.append(f"line {k}: from_json takes one s: document, the row gives {ins}")
                continue
            doc = unquote_to_bytes(ins[0][2:])
            want = serde_read("SignalDetection", doc)
            reads += 1
            if len(want) != len(outs) or not all(by_same(a, b) for a, b in zip(want, outs)):
                fails.append(f"line {k}: from_json({doc[:60]!r}) recorded {outs}, model 2 reads {want}")
            if want == ["E:Deserialize"]:
                seen[fn].add("refused")
                bayan = None
            else:
                seen[fn].add("accepted")
                sequence_json += doc.lstrip(JSON_WS)[:1] == b"["
                bayan = bayan_refusal(doc)
            if (bayan is not None) != note.startswith("ADR 0002 row 16"):
                fails.append(f"line {k}: from_json({doc[:60]!r}): bayan's refusal {bayan!r}, the note {note[:40]!r}")
            mapped += bayan is not None
            continue
        if note.startswith("ADR"):
            fails.append(f"line {k}: an ADR 0002 note on {fn}: {note[:40]!r}")
        if fn == PC_SD + "to_json":
            seen[fn].add("ok")
            fails += struct_json_fails(k, fields, ins, outs)
            nonfinite_json += any(isinstance(x, float) and not is_finite_b(bits(x)) for x in ins)
            continue
        if len(ins) != 2 or not all(isinstance(x, float) for x in ins):
            fails.append(f"line {k}: {fn} takes two f64s, the row gives {ins}")
            continue
        row = ByRow()
        try:
            want = PC_FNS[fn][1](*ins, row)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        except AssertionError as exc:
            fails.append(f"line {k}: {fn}{tuple(ins)}: {exc}")
            continue
        if fn == PC + "SignalDetection::new" and outcome == "ok":
            want = [dict(zip(PC_RATES, want))[n] for n, _t in fields]          # the fields, in declaration order
        want = want if isinstance(want, list) else [want]
        if len(want) != len(outs) or not all(by_same(a, b) for a, b in zip(want, outs)):
            tok = lambda x: f"f:{bits(x):016x} ({x!r})" if isinstance(x, float) else repr(x)    # noqa: E731
            fails.append(f"line {k}: {fn}{tuple(ins)} = {[tok(x) for x in outs]}, the model gives "
                         f"{[tok(x) for x in want]}")
        seen[fn].add(outcome)
        name = fn[len(PC):]
        edges.setdefault(name, set()).update(pc_edges(name, ins, outcome, want[0], row))
    # Coverage: every fn, each outcome it can have, the edges of PC_EDGES, the struct's JSON and the enum's rows.
    for fn in list(PC_FNS) + list(PC_JSON) + list(gp.kind):
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn, (_c, _m, errs) in PC_FNS.items():
        missing = ({"ok"} | errs) - seen.get(fn, set())
        extra = seen.get(fn, set()) - ({"ok"} | errs)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    for name, whats in PC_EDGES.items():
        for what in whats:
            if what not in edges.get(name, set()):
                fails.append(f"coverage: no {name} row with {what}")
    if not nonfinite_json:
        fails.append("coverage: no SignalDetection::to_json row with a non-finite field (written null)")
    for what in ("accepted", "refused"):
        if what not in seen.get(PC_SD + "from_json", set()):
            fails.append(f"coverage: SignalDetection::from_json has no {what} row")
    if not sequence_json:
        fails.append("coverage: SignalDetection::from_json accepts no sequence form [hit_rate, false_alarm_rate]")
    fails += gp.coverage()
    reached = sum(len(set(w) & edges.get(n, set())) for n, w in PC_EDGES.items())
    read = (f"every fn's text, SignalDetection's fields ({', '.join(n for n, _t in fields)}), GestaltPrinciple's "
            f"{len(variants)} variants and table, AS241's {len(pl) - len(PC_PROBIT_LITS)} coefficients, probit's "
            f"`{'`, `'.join(pl[8 * len(PC_ARRAYS):])}` and criterion_c's `-{lits['criterion_c'][0]}` read "
            f"independently; {reached} of {sum(len(w) for w in PC_EDGES.values())} branch points and check-order "
            f"cases reached; {reads + gp.reads} documents re-read by model 2, {mapped + gp.mapped} of them bayan's "
            f"whole-document refusals")
    return fails, read


# psychometrics.rs, one fn each, its private helpers too: comparisons by f_cmp on the bit patterns, `.abs()` by f_abs,
# f64::max by rust_maxmin_safe, every f64 `+ − × ÷` exact and rounded once, `math::powi(x, 2)` the correctly rounded x²
# (ieee_square, which is `x * x`), math::sqrt irt_sqrt with IEEE's specials, Iterator::sum rust_sum (from −0.0), the
# `vec![0.0_f64; n]` and `let mut … = 0.0` accumulators from +0.0, `usize as f64` and `u32 as f64` usize_as_f64, an
# f32's `as f64` exact. score_dimension's `max_score + 1.0 - score` is f32 arithmetic: each of its two operations exact,
# then rounded once to binary32 (round_rational's F32, overflowing to ±∞), and only then widened. psychometrics_from_
# source matches each fn's whole text, signature to closing brace, token for token against rust-old/src (strings blank)
# and reads there, as PM_LIT placeholders, is_zero_variance's `4.0`, raw_to_t_score's `50.0` and `10.0`, likert's and
# Spearman-Brown's `2.0`, score_dimension's f32 `1.0` and profile_similarity's two `1e-15`; ItemResponse's and
# BigFiveProfile's fields (struct_fields) and BigFiveDimension's variants (unit_enum_from_source, no table) likewise.
# Facts of 1.1.0's text the model keeps: cronbachs_alpha's zero-variance test takes the sample variance of the totals
# (ss ÷ (n − 1)), pearson_correlation_f64's takes the bare sums of squares Σdx², each against (4ε · max|x|)²; the
# accumulators that start at +0.0 (the totals, the halves, sum_item_var, cov, score_dimension's total) can never end
# at −0.0, while the −0.0-seeded sums (the means, ss, profile_similarity's dot) can; validate_sums, not a scan of the
# scores, refuses a non-finite score (an f32 cannot overflow the f64 sums, so a NaN or ±∞ always reaches one); the
# reverse-keyed path has no finiteness check after the f32 arithmetic (f32::MAX + 1 − (−f32::MAX) is Ok(+∞)), nor has
# raw_to_t_score after its quotient; ragged items are not in the corpus (ADR 0002 row 6: the port takes a k × n matrix).

PM = "psychometrics::"
PM_SRC = {}             # filled by check_psychometrics: the PM_LITS values read from the source
PM_LIT = ("id", "LITERAL")      # in a PM_SOURCE text, a placeholder for one float literal, read from the source
ME = "E:MeasurementError"
PM_SOURCE = {  # fn: its whole text as 1.1.0 writes it (strings blank)
    "cronbachs_alpha": """pub fn cronbachs_alpha(items: &[Vec<f32>]) -> Result<f64> {
        let k = items.len();
        if k < 2 { return Err(BodhError::MeasurementError("".into(),)); }
        let n = items[0].len();
        if n < 2 { return Err(BodhError::MeasurementError("".into(),)); }
        validate_item_lengths(items, n)?;
        let mut sum_item_var = 0.0_f64;
        for item in items { sum_item_var += variance_f32(item); }
        let mut totals = vec![0.0_f64; n];
        for item in items { for (j, &score) in item.iter().enumerate() { totals[j] += score as f64; } }
        validate_sums(&totals)?;
        let var_total = variance_f64(&totals);
        if is_zero_variance(var_total, &totals) { return Err(BodhError::MeasurementError("".into(),)); }
        let k_f = k as f64;
        Ok((k_f / (k_f - 1.0)) * (1.0 - sum_item_var / var_total)) }""",
    "split_half_reliability": """pub fn split_half_reliability(items: &[Vec<f32>]) -> Result<f64> {
        if items.len() < 4 { return Err(BodhError::MeasurementError("".into(),)); }
        let n = items[0].len();
        if n < 2 { return Err(BodhError::MeasurementError("".into(),)); }
        validate_item_lengths(items, n)?;
        let mut half1 = vec![0.0_f64; n];
        let mut half2 = vec![0.0_f64; n];
        for (i, item) in items.iter().enumerate() {
            let target = if i % 2 == 0 { &mut half1 } else { &mut half2 };
            for (j, &score) in item.iter().enumerate() { target[j] += score as f64; } }
        validate_sums(&half1)?;
        validate_sums(&half2)?;
        let r_half = pearson_correlation_f64(&half1, &half2)
            .ok_or_else(|| BodhError::MeasurementError("".into()))?;
        if 1.0 + r_half <= 0.0 { return Err(BodhError::MeasurementError("".into(),)); }
        Ok(LITERAL * r_half / (1.0 + r_half)) }""",
    "likert_midpoint": """pub fn likert_midpoint(min: u32, max: u32) -> f64 { (min as f64 + max as f64) / LITERAL }""",
    "score_dimension": """pub fn score_dimension(items: &[f32], reverse_keyed: &[usize], max_score: f32)
            -> Result<f64> {
        if items.is_empty() { return Err(BodhError::MeasurementError("".into(),)); }
        if !max_score.is_finite() { return Err(BodhError::MeasurementError(format!(""))); }
        if let Some(&bad) = reverse_keyed.iter().find(|&&i| i >= items.len()) {
            return Err(BodhError::MeasurementError(format!("", items.len()))); }
        validate_scores(items, "")?;
        let mut total = 0.0_f64;
        for (i, &score) in items.iter().enumerate() {
            let adjusted = if reverse_keyed.contains(&i) { (max_score + LITERAL - score) as f64 }
                else { score as f64 };
            total += adjusted; }
        Ok(total / items.len() as f64) }""",
    "raw_to_t_score": """pub fn raw_to_t_score(raw: f64, norm_mean: f64, norm_std: f64) -> Result<f64> {
        crate::error::validate_finite(raw, "")?;
        crate::error::validate_finite(norm_mean, "")?;
        crate::error::validate_positive(norm_std, "")?;
        Ok(LITERAL + LITERAL * (raw - norm_mean) / norm_std) }""",
    "profile_distance": """pub fn profile_distance(a: &BigFiveProfile, b: &BigFiveProfile) -> f64 {
        let d_o = a.openness - b.openness;
        let d_c = a.conscientiousness - b.conscientiousness;
        let d_e = a.extraversion - b.extraversion;
        let d_a = a.agreeableness - b.agreeableness;
        let d_n = a.neuroticism - b.neuroticism;
        math::sqrt(d_o * d_o + d_c * d_c + d_e * d_e + d_a * d_a + d_n * d_n) }""",
    "profile_similarity": """pub fn profile_similarity(a: &BigFiveProfile, b: &BigFiveProfile) -> f64 {
        let a_vec = [a.openness, a.conscientiousness, a.extraversion, a.agreeableness, a.neuroticism,];
        let b_vec = [b.openness, b.conscientiousness, b.extraversion, b.agreeableness, b.neuroticism,];
        let dot: f64 = a_vec.iter().zip(&b_vec).map(|(x, y)| x * y).sum();
        let mag_a: f64 = math::sqrt(a_vec.iter().map(|x| x * x).sum::<f64>());
        let mag_b: f64 = math::sqrt(b_vec.iter().map(|x| x * x).sum::<f64>());
        if mag_a < LITERAL || mag_b < LITERAL { return 0.0; }
        dot / (mag_a * mag_b) }""",
    "validate_scores": """fn validate_scores(scores: &[f32], name: &str) -> Result<()> {
        match scores.iter().position(|s| !s.is_finite()) {
            Some(i) => Err(BodhError::MeasurementError(format!("", scores[i]))),
            None => Ok(()), } }""",
    "validate_item_lengths": """fn validate_item_lengths(items: &[Vec<f32>], n: usize) -> Result<()> {
        if items.iter().any(|item| item.len() != n) { return Err(BodhError::MeasurementError("".into(),)); }
        Ok(()) }""",
    "validate_sums": """fn validate_sums(sums: &[f64]) -> Result<()> {
        match sums.iter().position(|s| !s.is_finite()) {
            Some(j) => Err(BodhError::MeasurementError(format!(""))),
            None => Ok(()), } }""",
    "is_zero_variance": """fn is_zero_variance(var: f64, data: &[f64]) -> bool {
        let scale = data.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let tol = LITERAL * f64::EPSILON * scale;
        var <= tol * tol }""",
    "variance_f32": """fn variance_f32(data: &[f32]) -> f64 {
        let n = data.len() as f64;
        if n < 2.0 { return 0.0; }
        let mean = data.iter().map(|&x| x as f64).sum::<f64>() / n;
        let ss: f64 = data.iter().map(|&x| math::powi(x as f64 - mean, 2)).sum();
        ss / (n - 1.0) }""",
    "variance_f64": """fn variance_f64(data: &[f64]) -> f64 {
        let n = data.len() as f64;
        if n < 2.0 { return 0.0; }
        let mean = data.iter().sum::<f64>() / n;
        let ss: f64 = data.iter().map(|x| math::powi(x - mean, 2)).sum();
        ss / (n - 1.0) }""",
    "pearson_correlation_f64": """fn pearson_correlation_f64(x: &[f64], y: &[f64]) -> Option<f64> {
        let n = x.len() as f64;
        if n < 2.0 { return None; }
        let mean_x = x.iter().sum::<f64>() / n;
        let mean_y = y.iter().sum::<f64>() / n;
        let mut cov = 0.0;
        let mut var_x = 0.0;
        let mut var_y = 0.0;
        for (&xi, &yi) in x.iter().zip(y) {
            let dx = xi - mean_x;
            let dy = yi - mean_y;
            cov += dx * dy;
            var_x += dx * dx;
            var_y += dy * dy; }
        if is_zero_variance(var_x, x) || is_zero_variance(var_y, y) { return None; }
        Some(cov / math::sqrt(var_x * var_y)) }""",
}
PM_LITS = {  # fn: the names of its PM_LIT placeholders, in text order
    "split_half_reliability": ("sb_two",), "likert_midpoint": ("half_divisor",), "score_dimension": ("reverse_one",),
    "raw_to_t_score": ("t_mean", "t_scale"), "profile_similarity": ("cut_a", "cut_b"),
    "is_zero_variance": ("tol_factor",),
}
PM_USE = ("use crate::math; use alloc::{format, vec, vec::Vec}; use serde::{Deserialize, Serialize}; "
          "use crate::error::{BodhError, Result};")
PM_STRUCTS = ("ItemResponse", "BigFiveProfile")
PM_PROFILE = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")   # the texts' order


def psychometrics_from_source(root):
    """From rust-old/src/psychometrics.rs's library code, with lex: the `use` lines that open it (PM_USE); its items,
    which must be the structs ItemResponse and BigFiveProfile, the enum BigFiveDimension, no impl or const, and the fns
    of PM_SOURCE, each found once and equal token for token to its text, PM_LIT matching one float literal, read there;
    the structs' fields (struct_fields) and the enum's variants (unit_enum_from_source, no table). Returns (the pub fns,
    {PM_LITS name: the literal's text}, {struct: fields}, the variants)."""
    toks = library_tokens(root, "psychometrics")
    want = lex(PM_USE)
    assert toks[:len(want)] == want, f"the use lines: {' '.join(v for _k, v in toks[:len(want)])}"
    for item in ("impl", "const", "static", "trait", "macro_rules", "mod", "unsafe"):
        assert ("id", item) not in toks, f"a `{item}` in psychometrics.rs"
    after = lambda kw: [toks[i + 1][1] for i in range(len(toks) - 1) if toks[i] == ("id", kw)]     # noqa: E731
    assert after("struct") == list(PM_STRUCTS), f"the structs {after('struct')}"
    assert after("enum") == ["BigFiveDimension"], f"the enums {after('enum')}"
    assert sorted(after("fn")) == sorted(PM_SOURCE), f"the fns {after('fn')}"
    pub, lits = pub_fns(toks), {}
    for name, text in PM_SOURCE.items():
        _b, e = fn_body(toks, name)
        k = next(i for i in range(len(toks) - 1) if toks[i] == ("id", "fn") and toks[i + 1] == ("id", name))
        k -= toks[k - 1] == ("id", "pub")
        want = lex(text)
        got = toks[k:e + 1]
        assert len(got) == len(want) and all(w == g or w == PM_LIT and g[0] == "num" for w, g in zip(want, got)), \
            f"{name}: rust-old/src reads `{' '.join(v for _k, v in got)}`"
        texts = [g[1] for w, g in zip(want, got) if w == PM_LIT]
        assert len(texts) == len(PM_LITS.get(name, ())), f"{name}: {len(texts)} literals"
        lits.update(zip(PM_LITS.get(name, ()), texts))
    fields = {s: struct_fields(toks, s) for s in PM_STRUCTS}
    variants, _none = unit_enum_from_source(root, "psychometrics", "BigFiveDimension", None)
    return pub, lits, fields, variants


def pm_sqrt(x):
    """math::sqrt (libm's: IEEE 754): NaN and every x < 0 give NaN, ±0 and +∞ themselves, else irt_sqrt."""
    w = bits(x)
    if is_nan_b(w) or w >> 63 and w & ~SIGN:
        return NAN_Q
    if w & ~SIGN == 0 or not is_finite_b(w):
        return x
    return irt_sqrt(x)


def pm_variance(data):
    """variance_f32 and variance_f64 (the same steps; an f32's `x as f64` is exact): `n < 2.0` gives 0.0; the mean is
    the −0.0-seeded sum ÷ n; ss sums `math::powi(x - mean, 2)` from −0.0; then ss ÷ (n − 1.0)."""
    n = usize_as_f64(len(data))
    if f_cmp(n, "<", 2.0):
        return 0.0
    mean = ieee_div(rust_sum(data), n)
    ss = rust_sum([ieee_square(ieee_sub(x, mean)) for x in data])
    return ieee_div(ss, ieee_sub(n, 1.0))


def pm_zero_variance(var, data, trace):
    """is_zero_variance: scale `.fold(0.0_f64, |m, x| m.max(x.abs()))`, tol `(4.0 * f64::EPSILON) * scale`, then
    `var <= tol * tol`. Appends (var, tol², len) to `trace`."""
    scale = 0.0
    for x in data:
        scale = rust_maxmin_safe(True, scale, f_abs(x))
    tol = ieee_mul(ieee_mul(PM_SRC["tol_factor"], STD[("f64", "EPSILON")]), scale)
    tol2 = ieee_mul(tol, tol)
    trace.append((var, tol2, len(data)))
    return f_cmp(var, "<=", tol2)


def pm_item_checks(items, least, row):
    """The checks that open cronbachs_alpha (`k < 2`) and split_half_reliability (`items.len() < 4`): the item count,
    `n = items[0].len()` and `n < 2`, then validate_item_lengths. Returns n."""
    row.step = "count"
    if len(items) < least:
        raise Refusal(ME)
    n = len(items[0])
    row.step = "respondents"
    if n < 2:
        raise Refusal(ME)
    row.step = "lengths"
    if any(len(item) != n for item in items):
        raise Refusal(ME)
    return n


def pm_validate_sums(sums):
    if any(not is_finite_b(bits(s)) for s in sums):
        raise Refusal(ME)


def pm_cronbachs_alpha(items, row):
    n = pm_item_checks(items, 2, row)
    sum_item_var = 0.0                                          # `0.0_f64`, then `+=` each item's variance in order
    for item in items:
        sum_item_var = ieee_add(sum_item_var, pm_variance(item), F64)
    totals = [0.0] * n                                          # `vec![0.0_f64; n]`: +0.0
    for item in items:
        for j, score in enumerate(item):
            totals[j] = ieee_add(totals[j], score, F64)
    row.step = "sums"
    pm_validate_sums(totals)
    var_total = pm_variance(totals)
    row.step = "zero variance"
    if pm_zero_variance(var_total, totals, row.info.setdefault("zv", [])):
        raise Refusal(ME)
    row.step = "ok"
    k_f = usize_as_f64(len(items))
    # `(k_f / (k_f - 1.0)) * (1.0 - sum_item_var / var_total)`
    return ieee_mul(ieee_div(k_f, ieee_sub(k_f, 1.0)), ieee_sub(1.0, ieee_div(sum_item_var, var_total)))


def pm_pearson(x, y, row):
    """pearson_correlation_f64; None for its `return None`s. `row.step` names the half whose test refuses."""
    n = usize_as_f64(len(x))
    if f_cmp(n, "<", 2.0):
        return None
    mean_x = ieee_div(rust_sum(x), n)
    mean_y = ieee_div(rust_sum(y), n)
    cov = var_x = var_y = 0.0                                   # `let mut cov = 0.0;` …: +0.0
    for xi, yi in zip(x, y):
        dx = ieee_sub(xi, mean_x)
        dy = ieee_sub(yi, mean_y)
        cov = ieee_add(cov, ieee_mul(dx, dy), F64)
        var_x = ieee_add(var_x, ieee_mul(dx, dx), F64)
        var_y = ieee_add(var_y, ieee_mul(dy, dy), F64)
    zv = row.info.setdefault("zv", [])
    row.step = "half1 zero variance"
    if pm_zero_variance(var_x, x, zv):                          # `||`: half2's test runs only when half1's passes
        return None
    row.step = "half2 zero variance"
    if pm_zero_variance(var_y, y, zv):
        return None
    return ieee_div(cov, pm_sqrt(ieee_mul(var_x, var_y)))


def pm_split_half(items, row):
    n = pm_item_checks(items, 4, row)
    half1, half2 = [0.0] * n, [0.0] * n
    for i, item in enumerate(items):
        target = half1 if i % 2 == 0 else half2
        for j, score in enumerate(item):
            target[j] = ieee_add(target[j], score, F64)
    row.step = "half1 sums"
    pm_validate_sums(half1)
    row.step = "half2 sums"
    pm_validate_sums(half2)
    r_half = pm_pearson(half1, half2, row)
    if r_half is None:
        raise Refusal(ME)
    row.info["r_half"] = r_half
    row.step = "spearman-brown"
    if f_cmp(ieee_add(1.0, r_half, F64), "<=", 0.0):
        raise Refusal(ME)
    row.step = "ok"
    return ieee_div(ieee_mul(PM_SRC["sb_two"], r_half), ieee_add(1.0, r_half, F64))   # `2.0 * r_half / (1.0 + r_half)`


def pm_likert_midpoint(lo, hi, row):
    return ieee_div(ieee_add(usize_as_f64(lo), usize_as_f64(hi), F64), PM_SRC["half_divisor"])


def pm_score_dimension(items, reverse_keyed, max_score, row):
    row.step = "empty"
    if not items:
        raise Refusal(ME)
    row.step = "max_score finite"
    if not is_finite_b(bits(max_score)):
        raise Refusal(ME)
    row.step = "index"
    n = len(items)
    if any(i & U64 >= n for i in reverse_keyed):                # a usize: the token's i64 bits read as the u64
        raise Refusal(ME)
    row.step = "scores"
    if any(not is_finite_b(bits(s)) for s in items):
        raise Refusal(ME)
    row.step = "ok"
    keyed = {i & U64 for i in reverse_keyed}                    # `reverse_keyed.contains(&i)`: a repeat reverses once
    total, rev, adj = 0.0, [], []
    for i, score in enumerate(items):
        if i in keyed:
            up = ieee_add(max_score, PM_SRC["reverse_one"], F32)            # f32 `max_score + 1.0`
            adjusted = ieee_add(up, neg(score), F32)                        # f32 `… - score`, then `as f64`
            rev.append((max_score, score, up, adjusted))
        else:
            adjusted = score
        adj.append(adjusted)
        total = ieee_add(total, adjusted, F64)                  # from `0.0_f64`: +0.0
    row.info.update(rev=rev, adj=adj)
    return ieee_div(total, usize_as_f64(n))


def pm_raw_to_t_score(raw, norm_mean, norm_std, row):
    row.check("raw finite", v_finite, raw)
    row.check("norm_mean finite", v_finite, norm_mean)
    row.check("norm_std finite", v_finite, norm_std)            # validate_positive: finiteness first, then `> 0.0`
    row.step = "norm_std positive"
    if not f_cmp(norm_std, ">", 0.0):
        raise Refusal(IP)
    row.step = "ok"
    diff = ieee_sub(raw, norm_mean)
    scaled = ieee_mul(PM_SRC["t_scale"], diff)                  # `50.0 + 10.0 * (raw - norm_mean) / norm_std`:
    quot = ieee_div(scaled, norm_std)                           # 50.0 + ((10.0 * (raw - norm_mean)) / norm_std)
    row.info.update(diff=diff, scaled=scaled, quot=quot)
    return ieee_add(PM_SRC["t_mean"], quot, F64)


def pm_profile_distance(a, b, row):
    d = [ieee_sub(x, y) for x, y in zip(a, b)]
    sq = [ieee_mul(x, x) for x in d]
    s = sq[0]                                                   # `d_o * d_o + d_c * d_c + …`, left to right, unseeded
    for t in sq[1:]:
        s = ieee_add(s, t, F64)
    row.info.update(d=d, sq=sq, s=s)
    return pm_sqrt(s)


def pm_profile_similarity(a, b, row):
    dot = rust_sum([ieee_mul(x, y) for x, y in zip(a, b)])     # `.map(|(x, y)| x * y).sum()`: from −0.0
    mag_a = pm_sqrt(rust_sum([ieee_mul(x, x) for x in a]))
    mag_b = pm_sqrt(rust_sum([ieee_mul(x, x) for x in b]))
    row.info.update(dot=dot, mag_a=mag_a, mag_b=mag_b)
    if f_cmp(mag_a, "<", PM_SRC["cut_a"]) or f_cmp(mag_b, "<", PM_SRC["cut_b"]):
        row.step = "cut-off"
        return 0.0
    row.step = "cosine"
    return ieee_div(dot, ieee_mul(mag_a, mag_b))


PM_FNS = {  # fn: (class, input shape, model, the error variants it can return)
    PM + "cronbachs_alpha": ("B", "items", pm_cronbachs_alpha, {ME}),
    PM + "split_half_reliability": ("B", "items", pm_split_half, {ME}),
    PM + "likert_midpoint": ("B", "uu", pm_likert_midpoint, set()),
    PM + "score_dimension": ("B", "scored", pm_score_dimension, {ME}),
    PM + "raw_to_t_score": ("B", "fff", pm_raw_to_t_score, {IP}),
    PM + "profile_distance": ("B", "profiles", pm_profile_distance, set()),
    PM + "profile_similarity": ("B", "profiles", pm_profile_similarity, set()),
}
PM_JSON = {PM + f"{s}::{m}": "A" for s in PM_STRUCTS for m in ("to_json", "from_json")}
PM_COUNT_EDGES = {"cronbachs_alpha": ("0 items refused", "1 item refused"),
                  "split_half_reliability": ("0 items refused", "1 item refused", "3 items refused")}
PM_ITEMS_EDGES = ["0 respondents refused", "1 respondent refused", "a NaN score refused", "a +inf score refused",
                  "a -inf score refused", "+inf and -inf in one respondent (a NaN sum) refused"]
PM_EDGES = {  # fn: the branch points and check-order cases the rows must reach (pm_edges' names)
    "cronbachs_alpha": list(PM_COUNT_EDGES["cronbachs_alpha"]) + PM_ITEMS_EDGES + [
        "a count refusal with a non-finite score", "a respondent refusal with a non-finite score",
        "var_total exactly 0 refused", "0 < var_total <= tol^2 refused",
        "0 < var_total <= tol^2 refused with var_total > f64::EPSILON (an absolute test would accept)",
        "0 < var_total <= tol^2 refused where (n - 1)·var_total > tol^2 (a sum-of-squares test would accept)",
        "var_total > tol^2 accepted with var_total < f64::EPSILON (small units: an absolute test would refuse)",
        "tol^2/2 < var_total <= tol^2 refused (just inside)", "tol^2 < var_total <= 2 tol^2 accepted (just outside)",
        "alpha < 0", "alpha +0.0", "0 < alpha < 1", "alpha 1"],
    "split_half_reliability": list(PM_COUNT_EDGES["split_half_reliability"]) + PM_ITEMS_EDGES + [
        "a respondent refusal with a non-finite score", "r_half > 1 (rounding)",
        "a count refusal with a non-finite score", "half1 (an even item) non-finite refused",
        "half2 (odd items only) non-finite refused", "half1 Σdx² exactly 0 refused", "0 < half1 Σdx² <= tol^2 refused",
        "half2 Σdy² exactly 0 refused", "0 < half2 Σdy² <= tol^2 refused",
        "tol^2/2 < half1 Σdx² <= tol^2 refused (just inside)", "tol^2 < half1 Σdx² <= 2 tol^2 accepted (just outside)",
        "tol^2/2 < half2 Σdy² <= tol^2 refused (just inside)", "tol^2 < half2 Σdy² <= 2 tol^2 accepted (just outside)",
        "a half accepted with tol^2 < Σd² <= (n - 1)·tol^2 (a variance-based test would refuse)",
        "r_half -1 refused (1 + r_half = +0.0)", "r_half < -1 refused (rounding past -1)",
        "-1 < r_half within 2^-40 of -1 accepted", "-1 < r_half < -1/3 (Ok below -1)", "-1/3 <= r_half < 0",
        "r_half +0.0 (Ok +0.0)", "0 < r_half < 1", "r_half 1 (Ok 1)", "an odd item count (unequal halves) accepted"],
    "likert_midpoint": ["0, 0 gives +0.0", "u32::MAX, u32::MAX", "min > max (not refused)", "an odd sum (a .5)"],
    "score_dimension": [
        "empty refused", "empty with a later refusal (check order)", "max_score NaN refused",
        "max_score +inf refused", "max_score -inf refused", "index = n refused", "n < index < 2^63 refused",
        "index >= 2^63 refused", "an out-of-range index with a non-finite score", "a NaN score refused",
        "a +inf score refused", "a -inf score refused", "no reverse keys", "a reversed item",
        "a repeated reverse index (reversed once)", "the last item (index n - 1) reversed",
        "f32 max_score + 1.0 inexact", "f32 (max_score + 1.0) - score inexact",
        "f32 (max_score + 1.0) - score exact to +0.0", "f32 overflow to +inf (Ok +inf)",
        "f32 overflow to -inf (Ok -inf)", "-0.0 scores sum from +0.0 to +0.0",
        "a non-finite max_score with an out-of-range index"],
    "raw_to_t_score": [
        "raw NaN refused", "raw +inf refused", "raw -inf refused", "norm_mean NaN refused", "norm_mean +inf refused",
        "norm_mean -inf refused", "norm_std NaN refused", "norm_std +inf refused", "norm_std -inf refused",
        "norm_std +0.0 refused", "norm_std -0.0 refused", "norm_std < 0 refused",
        "a raw refusal with norm_std <= 0", "a norm_mean refusal with norm_std <= 0",
        "norm_std the least subnormal accepted", "raw - norm_mean overflows (Ok ±inf)",
        "10 × (raw - norm_mean) overflows (Ok ±inf)", "÷ norm_std overflows (Ok ±inf)", "Ok +inf", "Ok -inf",
        "Ok 50 at raw == norm_mean", "Ok +0.0 (50 + -50)"],
    "profile_distance": ["identical profiles: +0.0", "a NaN field: NaN", "an infinite difference: +inf",
                         "a finite difference whose square overflows: +inf",
                         "a nonzero difference whose square underflows", "inf - inf: NaN",
                         "a -0.0 difference (squared +0.0)"],
    "profile_similarity": [
        "mag_a < 1e-15: 0.0", "mag_b < 1e-15 (mag_a not): 0.0", "an all-zero profile: 0.0",
        "a magnitude exactly 1e-15 (computed)", "a magnitude one ulp below 1e-15: 0.0",
        "a NaN magnitude passes the cut-off: NaN", "an infinite magnitude", "cosine 1", "cosine < 0",
        "dot -0.0 (the -0.0-seeded sum): -0.0", "orthogonal (dot +0.0): +0.0",
        "a NaN mag_a with mag_b below the cut-off: 0.0", "cosine > 1 (rounding)", "cosine < -1 (rounding)"],
}
PM_GAPS = {}  # fn: branch points worth a row that the corpus does not reach yet (reported, not failed); none now


def pm_f32(x):
    """x is an f32 widened: a binary32 value, or a NaN whose payload fits binary32's (its low 29 bits zero)."""
    return isinstance(x, float) and f32_value_ok(x) and (x == x or bits(x) & ((1 << 29) - 1) == 0)


def pm_args(fn, ins, fields):
    """(the row's inputs as the model's arguments, None) or (None, why they are not the fn's shape): `items` is `v:k`,
    then each item as `v:n` and its n f32s, every n alike (ADR 0002 row 6); `scored` `v:n` and n f32s, `v:m` and m
    usizes (i64 tokens), then the f32 max_score; `uu` two u32s; `fff` three f64s; `profiles` ten f64s, each profile's
    fields in BigFiveProfile's declaration order (read from the source), handed on in PM_PROFILE's order."""
    shape = PM_FNS[fn][1]
    is_v = lambda x: isinstance(x, tuple) and x[0] == "v" and x[1] >= 0          # noqa: E731
    if shape == "items":
        if not ins or not is_v(ins[0]):
            return None, "no v:k"
        c, items = 1, []
        for _ in range(ins[0][1]):
            if c >= len(ins) or not is_v(ins[c]):
                return None, f"item {len(items)} has no v:n"
            m = ins[c][1]
            elems = ins[c + 1:c + 1 + m]
            if len(elems) != m or not all(pm_f32(x) for x in elems):
                return None, f"item {len(items)} is not {m} f32s"
            items.append(list(elems))
            c += 1 + m
        if c != len(ins):
            return None, "tokens past the last item"
        if len({len(item) for item in items}) > 1:
            return None, f"ragged items {[len(item) for item in items]} (ADR 0002 row 6: the port takes k × n)"
        return [items], None
    if shape == "scored":
        if not ins or not is_v(ins[0]):
            return None, "no v:n"
        n = ins[0][1]
        scores, c = ins[1:1 + n], 1 + n
        if len(scores) != n or not all(pm_f32(x) for x in scores) or c >= len(ins) or not is_v(ins[c]):
            return None, "not n f32s then v:m"
        m = ins[c][1]
        keys = ins[c + 1:c + 1 + m]
        if len(keys) != m or not all(type(x) is int and -(1 << 63) <= x < 1 << 63 for x in keys):
            return None, "not m usizes"
        rest = ins[c + 1 + m:]
        if len(rest) != 1 or not pm_f32(rest[0]):
            return None, "no f32 max_score last"
        return [list(scores), list(keys), rest[0]], None
    if shape == "uu":
        ok = len(ins) == 2 and all(type(x) is int and 0 <= x < 1 << 32 for x in ins)
        return (list(ins), None) if ok else (None, "not two u32s")
    if shape == "fff":
        ok = len(ins) == 3 and all(isinstance(x, float) for x in ins)
        return (list(ins), None) if ok else (None, "not three f64s")
    decl = [name for name, _t in fields["BigFiveProfile"]]
    if len(ins) != 2 * len(decl) or not all(isinstance(x, float) for x in ins):
        return None, "not two profiles of f64s"
    a, b = dict(zip(decl, ins[:len(decl)])), dict(zip(decl, ins[len(decl):]))
    return [[a[f] for f in PM_PROFILE], [b[f] for f in PM_PROFILE]], None


def pm_zv_edges(var, tol2, m, what, refused):
    """The zero-variance names one test reaches: refused at exactly 0, or positive within the tolerance (and how that
    compares with an absolute ε test and with the other normalisation); accepted near the threshold."""
    e, eps = set(), STD[("f64", "EPSILON")]
    if refused:
        if bits(var) == 0:
            e.add(f"{what} exactly 0 refused")
        else:
            e.add(f"0 < {what} <= tol^2 refused")
            if 2 * Fraction(var) > Fraction(tol2):
                e.add(f"tol^2/2 < {what} <= tol^2 refused (just inside)")
            if f_cmp(var, ">", eps):
                e.add(f"0 < {what} <= tol^2 refused with {what} > f64::EPSILON (an absolute test would accept)")
            if what == "var_total" and Fraction(var) * (m - 1) > Fraction(tol2):
                e.add(f"0 < {what} <= tol^2 refused where (n - 1)·{what} > tol^2 (a sum-of-squares test would accept)")
        return e
    if f_cmp(var, "<", eps):
        e.add(f"{what} > tol^2 accepted with {what} < f64::EPSILON (small units: an absolute test would refuse)")
    if Fraction(var) <= 2 * Fraction(tol2):
        e.add(f"tol^2 < {what} <= 2 tol^2 accepted (just outside)")
    if what != "var_total" and Fraction(var) <= Fraction(tol2) * (m - 1):
        e.add("a half accepted with tol^2 < Σd² <= (n - 1)·tol^2 (a variance-based test would refuse)")
    return e


def pm_edges(name, args, outcome, want, row):
    """The PM_EDGES (and PM_GAPS) names one row reaches, from the model's trace (`row.step`, `row.info`)."""
    e, ok, step, info = set(), outcome == "ok", row.step, row.info
    kind = lambda x: "NaN" if x != x else "+inf" if x == math.inf else "-inf" if x == -math.inf else None  # noqa: E731
    if name in ("cronbachs_alpha", "split_half_reliability"):
        (items,) = args
        scores = [x for item in items for x in item]
        bad = {kind(x) for x in scores} - {None}
        if step == "count":
            e.add(f"{len(items)} item{'s' if len(items) != 1 else ''} refused")
            if bad:
                e.add("a count refusal with a non-finite score")
        elif step == "respondents":
            e.add(f"{len(items[0])} respondent{'s' if len(items[0]) != 1 else ''} refused")
            if bad:
                e.add("a respondent refusal with a non-finite score")
        elif step in ("sums", "half1 sums", "half2 sums"):
            e.update(f"a {b} score refused" for b in bad)
            for j in range(len(items[0])):
                col = {kind(item[j]) for item in items}
                if {"+inf", "-inf"} <= col and "NaN" not in col:
                    e.add("+inf and -inf in one respondent (a NaN sum) refused")
            if step == "half1 sums":
                e.add("half1 (an even item) non-finite refused")
            elif step == "half2 sums":
                e.add("half2 (odd items only) non-finite refused")
        for t, (var, tol2, m) in enumerate(info.get("zv", [])):
            what = "var_total" if name == "cronbachs_alpha" else ("half1 Σdx²", "half2 Σdy²")[t]
            refused = step.endswith("zero variance") and t == len(info["zv"]) - 1
            e.update(pm_zv_edges(var, tol2, m, what, refused))
        if name == "cronbachs_alpha" and ok:
            e.add("alpha < 0" if f_cmp(want, "<", 0.0) else "alpha +0.0" if bits(want) == 0
                  else "0 < alpha < 1" if f_cmp(want, "<", 1.0) else "alpha 1" if want == 1.0 else "alpha > 1")
        if name == "split_half_reliability" and "r_half" in info:
            r = info["r_half"]
            if outcome == ME:
                e.add("r_half -1 refused (1 + r_half = +0.0)" if r == -1.0
                      else "r_half < -1 refused (rounding past -1)")
            else:
                q = Fraction(r)
                e.add("-1 < r_half < -1/3 (Ok below -1)" if q < Fraction(-1, 3) else "-1/3 <= r_half < 0" if q < 0
                      else "r_half +0.0 (Ok +0.0)" if q == 0 else "0 < r_half < 1" if q < 1
                      else "r_half 1 (Ok 1)" if q == 1 else "r_half > 1 (rounding)")
                if q + 1 <= Fraction(1, 1 << 40):
                    e.add("-1 < r_half within 2^-40 of -1 accepted")
                if len(items) % 2 == 1:
                    e.add("an odd item count (unequal halves) accepted")
    elif name == "likert_midpoint":
        lo, hi = args
        e.add({(0, 0): "0, 0 gives +0.0", (U32 - 1, U32 - 1): "u32::MAX, u32::MAX"}.get((lo, hi), ""))
        if lo > hi:
            e.add("min > max (not refused)")
        if (lo + hi) % 2 == 1:
            e.add("an odd sum (a .5)")
    elif name == "score_dimension":
        items, keys, max_score = args
        n = len(items)
        out = [k & U64 for k in keys if k & U64 >= n]
        bad = {kind(x) for x in items} - {None}
        if step == "empty":
            e.add("empty refused")
            if keys or not is_finite_b(bits(max_score)):
                e.add("empty with a later refusal (check order)")
        elif step == "max_score finite":
            e.add(f"max_score {kind(max_score)} refused")
            if out:
                e.add("a non-finite max_score with an out-of-range index")
        elif step == "index":
            for k in out:
                e.add("index = n refused" if k == n else "n < index < 2^63 refused" if k < 1 << 63
                      else "index >= 2^63 refused")
            if bad:
                e.add("an out-of-range index with a non-finite score")
        elif step == "scores":
            e.update(f"a {b} score refused" for b in bad)
        else:
            e.add("a reversed item" if info["rev"] else "no reverse keys")
            if len(keys) != len(set(k & U64 for k in keys)):
                e.add("a repeated reverse index (reversed once)")
            if n - 1 in {k & U64 for k in keys}:
                e.add("the last item (index n - 1) reversed")
            for m, s, up, adj in info["rev"]:
                if Fraction(up) != Fraction(m) + Fraction(PM_SRC["reverse_one"]):
                    e.add("f32 max_score + 1.0 inexact")
                if math.isinf(adj):
                    e.add(f"f32 overflow to {'+' if adj > 0 else '-'}inf (Ok {'+' if adj > 0 else '-'}inf)")
                elif Fraction(adj) != Fraction(up) - Fraction(s):
                    e.add("f32 (max_score + 1.0) - score inexact")
                elif adj == 0.0:
                    e.add("f32 (max_score + 1.0) - score exact to +0.0")
            if info["adj"] and all(bits(x) == SIGN for x in info["adj"]) and bits(want) == 0:
                e.add("-0.0 scores sum from +0.0 to +0.0")
    elif name == "raw_to_t_score":
        raw, mean, std = args
        bad_std = not is_finite_b(bits(std)) or not f_cmp(std, ">", 0.0)
        if step == "raw finite":
            e.add(f"raw {kind(raw)} refused")
            if bad_std:
                e.add("a raw refusal with norm_std <= 0")
        elif step == "norm_mean finite":
            e.add(f"norm_mean {kind(mean)} refused")
            if bad_std:
                e.add("a norm_mean refusal with norm_std <= 0")
        elif step == "norm_std finite":
            e.add(f"norm_std {kind(std)} refused")
        elif step == "norm_std positive":
            e.add({0: "norm_std +0.0 refused", SIGN: "norm_std -0.0 refused"}.get(bits(std), "norm_std < 0 refused"))
        else:
            if bits(std) == 1:
                e.add("norm_std the least subnormal accepted")
            for key, what in (("diff", "raw - norm_mean"), ("scaled", "10 × (raw - norm_mean)"),
                              ("quot", "÷ norm_std")):
                if math.isinf(info[key]):
                    e.add(f"{what} overflows (Ok ±inf)")
                    break
            e.add({bits(math.inf): "Ok +inf", bits(-math.inf): "Ok -inf", 0: "Ok +0.0 (50 + -50)"}.get(bits(want), ""))
            if bits(info["diff"]) == 0 and f_cmp(raw, "==", mean):
                e.add("Ok 50 at raw == norm_mean")
    elif name == "profile_distance":
        a, b = args
        d, sq = info["d"], info["sq"]
        if all(bits(x) == bits(y) for x, y in zip(a, b)) and all(x == x for x in a):
            e.add("identical profiles: +0.0" if bits(want) == 0 else "")
        if any(x != x for x in a + b):
            e.add("a NaN field: NaN")
        if any(math.isinf(x) and math.isinf(y) and (x > 0) == (y > 0) for x, y in zip(a, b)):
            e.add("inf - inf: NaN")
        if any(math.isinf(x) for x in d) and want == math.inf:
            e.add("an infinite difference: +inf")
        if any(math.isfinite(x) and math.isinf(s) for x, s in zip(d, sq)):
            e.add("a finite difference whose square overflows: +inf")
        if any(x == x and x != 0.0 and math.isfinite(x) and math.isfinite(s) and Fraction(s) < MIN_POSITIVE_Q
               for x, s in zip(d, sq)):
            e.add("a nonzero difference whose square underflows")
        if any(bits(x) == SIGN for x in d):
            e.add("a -0.0 difference (squared +0.0)")
    elif name == "profile_similarity":
        a, b = args
        ma, mb, dot = info["mag_a"], info["mag_b"], info["dot"]
        ca, cb = PM_SRC["cut_a"], PM_SRC["cut_b"]
        if step == "cut-off":
            if f_cmp(ma, "<", ca):
                e.add("mag_a < 1e-15: 0.0")
            elif ma != ma:
                e.add("a NaN mag_a with mag_b below the cut-off: 0.0")
            else:
                e.add("mag_b < 1e-15 (mag_a not): 0.0")
            if all(x == 0.0 for x in a) or all(x == 0.0 for x in b):
                e.add("an all-zero profile: 0.0")
            if bits(ma) == bits(ca) - 1 or bits(mb) == bits(cb) - 1:
                e.add("a magnitude one ulp below 1e-15: 0.0")
        else:
            if bits(ma) == bits(ca) or bits(mb) == bits(cb):
                e.add("a magnitude exactly 1e-15 (computed)")
            if ma != ma or mb != mb:
                e.add("a NaN magnitude passes the cut-off: NaN")
            if bits(dot) == SIGN and bits(want) == SIGN:
                e.add("dot -0.0 (the -0.0-seeded sum): -0.0")
            if bits(dot) == 0 and bits(want) == 0:
                e.add("orthogonal (dot +0.0): +0.0")
            if math.isinf(ma) or math.isinf(mb):
                e.add("an infinite magnitude")
            if want == want:
                e.add("cosine 1" if want == 1.0 else "cosine > 1 (rounding)" if want > 1.0
                      else "cosine < -1 (rounding)" if want < -1.0 else "cosine < 0" if want < 0.0 else "")
    e.discard("")
    return e


def check_psychometrics(root, rows, notes):
    """Every psychometrics row re-derived bit for bit (zeros' signs included), the ADR 0002 row 16 notes placed exactly
    (no row 8: 1.1.0 itself refuses every reverse-keyed index at or past 2^63, as out of range, in its own check order),
    every other note a description of its call, and the grid's coverage. Returns (fails, the source read and the edges
    reached: a description)."""
    from urllib.parse import unquote_to_bytes
    fails = []
    try:
        pub, lits, fields, variants = psychometrics_from_source(root)
    except AssertionError as exc:
        return [f"psychometrics.rs differs from the transcription: {exc}"], "-"
    PM_SRC.clear()
    PM_SRC.update({name: lit_f64(text) for name, text in lits.items() if name != "reverse_one"})
    PM_SRC["reverse_one"] = lit_typed(lits["reverse_one"], "f32", False)
    if set(pub) != {fn[len(PM):] for fn in PM_FNS}:
        fails.append(f"psychometrics.rs's pub fns {sorted(pub)} differ from the modelled {sorted(PM_FNS)}")
    if sorted(n for n, _t in fields["BigFiveProfile"]) != sorted(PM_PROFILE):
        return fails + [f"BigFiveProfile's fields {fields['BigFiveProfile']}: the model takes {PM_PROFILE}"], "-"
    for s, want_ty in (("BigFiveProfile", "f64"), ("ItemResponse", "f32")):
        if any(t != want_ty for _n, t in fields[s]):
            return fails + [f"{s}'s fields {fields[s]}: the model takes {want_ty} fields"], "-"
        STRUCTS[s] = fields[s]
    vnames = [n for n, _ in error_variants(root)]
    for code in (IP, ME):
        if code[2:] not in vnames:
            fails.append(f"{code[2:]} is no BodhError variant in rust-old/src/error.rs")
    dim = UnitEnumRows(PM, "BigFiveDimension", variants, {}, None)
    seen = {}                         # fn → its outcomes ("ok", an E: token; "row", "accepted", "refused" for JSON)
    edges = {}                        # fn's short name → the PM_EDGES names reached
    nonfinite_json, sequence_json, f32_range = set(), set(), set()
    reads = mapped = 0
    bhava = {}
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if "ADR 0002 row 8" in note:
            fails.append(f"line {k}: an ADR 0002 row 8 note: {note[:50]!r}")
        if note.startswith("bhava: "):
            fails += bhava_pass(k, fn, ins, note, bhava)
        if fn in PM_FNS:
            want_cls = PM_FNS[fn][0]
        elif fn in PM_JSON or fn in dim.kind:
            want_cls = "A"
        else:
            fails.append(f"line {k}: {fn} is not a psychometrics fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        if not (note.startswith(fn + "(") or note.startswith("ADR 0002 row 16: ") or note.startswith("bhava: ")):
            fails.append(f"line {k}: the note {note[:50]!r} is not a description of the {fn} call")
        seen.setdefault(fn, set())
        if fn in dim.kind:
            if len(outs) != 1:
                fails.append(f"line {k}: {fn} has {len(outs)} outputs")
                continue
            seen[fn].add("row")
            fails += dim.check(k, fn, ins, outs, note)
            continue
        struct, _, method = fn[len(PM):].rpartition("::")
        if method == "from_json":
            if len(ins) != 1 or not isinstance(ins[0], str) or not ins[0].startswith("s:"):
                fails.append(f"line {k}: from_json takes one s: document, the row gives {ins}")
                continue
            doc = unquote_to_bytes(ins[0][2:])
            want = serde_read(struct, doc)
            reads += 1
            if len(want) != len(outs) or not all(dc_same(a, b) for a, b in zip(want, outs)):
                fails.append(f"line {k}: {fn}({doc[:60]!r}) recorded {outs}, model 2 reads {want}")
            if want == ["E:Deserialize"]:
                seen[fn].add("refused")
                bayan = None
                m = SerdeModel(doc)
                try:
                    m.value(struct)
                    m.end()
                except SerdeRefusal as r:
                    if str(r) == "number out of range":
                        f32_range.add(struct)
            else:
                seen[fn].add("accepted")
                if doc.lstrip(JSON_WS)[:1] == b"[":
                    sequence_json.add(struct)
                bayan = bayan_refusal(doc)
            if (bayan is not None) != note.startswith("ADR 0002 row 16"):
                fails.append(f"line {k}: {fn}({doc[:60]!r}): bayan's refusal {bayan!r}, the note {note[:40]!r}")
            mapped += bayan is not None
            continue
        if note.startswith("ADR"):
            fails.append(f"line {k}: an ADR 0002 note on {fn}: {note[:40]!r}")
        if method == "to_json":
            seen[fn].add("ok")
            fails += struct_json_fails(k, fields[struct], ins, outs)
            if any(isinstance(x, float) and not is_finite_b(bits(x)) for x in ins):
                nonfinite_json.add(struct)
            continue
        args, why = pm_args(fn, ins, fields)
        if args is None:
            fails.append(f"line {k}: {fn}: the inputs {ins[:8]} are not its shape: {why}")
            continue
        if len(outs) != 1:
            fails.append(f"line {k}: {fn} has {len(outs)} outputs")
            continue
        row = ByRow()
        try:
            want = PM_FNS[fn][2](*args, row)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        except AssertionError as exc:
            fails.append(f"line {k}: {fn}{tuple(ins[:8])}: {exc}")
            continue
        if not dc_same(want, outs[0]):                          # bit for bit, a zero's sign too; any NaN for any NaN
            shown = ins if len(ins) <= 12 else ins[:12] + ["…"]
            tok = lambda x: f"f:{bits(x):016x} ({x!r})" if isinstance(x, float) else repr(x)    # noqa: E731
            fails.append(f"line {k}: {fn}{tuple(shown)} = {tok(outs[0])}, the model gives {tok(want)}")
        seen[fn].add(outcome)
        name = fn[len(PM):]
        edges.setdefault(name, set()).update(pm_edges(name, args, outcome, want, row))
    # Coverage: every fn, each outcome it can have, the edges of PM_EDGES, the structs' JSON and the enum's rows.
    for fn in list(PM_FNS) + list(PM_JSON) + list(dim.kind):
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn, (_c, _s, _m, errs) in PM_FNS.items():
        missing = ({"ok"} | errs) - seen.get(fn, set())
        extra = seen.get(fn, set()) - ({"ok"} | errs)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    for name, whats in PM_EDGES.items():
        for what in whats:
            if what not in edges.get(name, set()):
                fails.append(f"coverage: no {name} row with {what}")
    for s in PM_STRUCTS:
        if s not in nonfinite_json:
            fails.append(f"coverage: no {s}::to_json row with a non-finite field (written null)")
        for what in ("accepted", "refused"):
            if what not in seen.get(PM + f"{s}::from_json", set()):
                fails.append(f"coverage: {s}::from_json has no {what} row")
        if s not in sequence_json:
            fails.append(f"coverage: {s}::from_json accepts no sequence form")
    if "ItemResponse" not in f32_range:
        fails.append("coverage: ItemResponse::from_json refuses no number past f32's range")
    fails += dim.coverage()
    reached = sum(len(set(w) & edges.get(n, set())) for n, w in PM_EDGES.items())
    gaps = [f"{n}: {w}" for n, ws in PM_GAPS.items() for w in ws if w not in edges.get(n, set())]
    shown = "; ".join(f"{s} {', '.join(f'{n}: {t}' for n, t in fields[s])}" for s in PM_STRUCTS)
    read = (f"every fn's text, {shown}, BigFiveDimension's {len(variants)} variants, and the literals "
            f"{', '.join(f'`{lits[n]}`' for ns in PM_LITS.values() for n in ns)} read independently; {reached} of "
            f"{sum(len(w) for w in PM_EDGES.values())} branch points and check-order cases reached"
            + (f", {len(gaps)} known gaps not yet ({'; '.join(gaps)})" if gaps else "")
            + f"; {reads + dim.reads} documents re-read by model 2, {mapped + dim.mapped} of them bayan's "
              f"whole-document refusals")
    bfails, bread = bhava_coverage("psychometrics", bhava)
    fails += bfails
    return fails, read + "; " + bread


# emotion.rs, one fn each: comparisons by f_cmp on the bit patterns, every `+ − × ÷` exact and rounded once (no fused
# multiply-add: `dv * dv + da * da` rounds each square, then the sum), math::sqrt pm_sqrt (IEEE: NaN and x < 0 give NaN,
# ±0 and +∞ themselves, else irt_sqrt's candidate proved by bracketing), math::atan2(y, x) MPFR's correctly rounded
# atan2 with the arousal as y and the valence as x (math.rs: `atan2(y, x) => atan2 / atan2`, so `y.atan2(x)` or
# `libm::atan2(y, x)`). `f64::clamp` is rust_clamp_b (two comparisons: NaN passes, −0.0 stays against a 0.0 bound),
# `f64::max` / `min` rust_maxmin_safe (a NaN operand is ignored), `f64::MAX` and `SQRT_2` from STD (SQRT_2 checked to
# be the correctly rounded √2). emotion_from_source matches each fn's whole text, signature to closing brace, token for
# token against rust-old/src (strings blank), error.rs's validate_finite / validate_positive / invalid and math.rs's
# sqrt and atan2 shims likewise, and reads there, as EM_LIT placeholders, the twelve canonical-affect magnitudes (the
# signs are the transcription's) and appraise's four weights; RegulationStrategy's `effectiveness` table and both
# enums' variants by unit_enum_from_source, the structs' fields by struct_fields. classify_emotion's loop keeps the
# first strict minimum from f64::MAX, so a tie goes to the earlier emotion of its array and a NaN or +∞ distance never
# replaces Happiness. Facts of 1.1.0's text the model keeps: distance, intensity, angle and classify_emotion take any
# Affect (its fields are pub), blend validates only t and regulate only effort, so non-finite fields pass through;
# appraise validates norm_compatibility, which enters no output; yerkes_dodson's `perf.max(0.0)` maps a NaN perf (0/0
# when spread² underflows at the optimum, ∞/∞ when both squares overflow) to +0.0; mood_congruent_bias validates every
# field before the weight's sign, its `dist` is never NaN after that (finite fields: at worst +∞, capped by
# `.min(1.0)`), and its `.clamp(0.0, 1.0)` keeps a −0.0 base_probability's −0.0. appraise's weights pair to exactly 1 in
# binary64 (0.5 + 0.5, 0.6 + 0.4), so its sums of finite dimensions stay finite (at most f64::MAX): the clamp never
# meets ±∞.

EM = "emotion::"
EM_SRC = {}             # filled by check_emotion: "canonical" {variant: (valence, arousal)}, "weights", "effectiveness"
EM_LIT = ("id", "LITERAL")      # in an EM_SOURCE text, a placeholder for one float literal, read from the source
EM_ORDER = ("Happiness", "Sadness", "Anger", "Fear", "Disgust", "Surprise")    # classify_emotion's array, in its order
EM_SIGNS = {"Happiness": ("", ""), "Sadness": ("-", "-"), "Anger": ("-", ""), "Fear": ("-", ""),
            "Disgust": ("-", ""), "Surprise": ("", "")}         # canonical_affect's signs: (valence, arousal)
EM_AFFECT = ("valence", "arousal")                              # the model's order of Affect's fields
EM_DIMS = ("novelty", "pleasantness", "goal_conduciveness", "coping_potential", "norm_compatibility")   # appraise's
EM_WEIGHTS = ("w_pleasantness", "w_goal", "w_novelty", "w_coping")       # appraise's literals, in text order
EM_MOOD_FIELDS = ("current_affect.valence", "current_affect.arousal", "memory_affect.valence", "memory_affect.arousal")
EM_SOURCE = {  # fn: its whole text as 1.1.0 writes it (strings blank)
    "new": """pub fn new(valence: f64, arousal: f64) -> Result<Self> {
        validate_finite(valence, "")?;
        validate_finite(arousal, "")?;
        Ok(Self { valence: valence.clamp(-1.0, 1.0), arousal: arousal.clamp(-1.0, 1.0), }) }""",
    "distance": """pub fn distance(self, other: Self) -> f64 {
        let dv = self.valence - other.valence;
        let da = self.arousal - other.arousal;
        math::sqrt(dv * dv + da * da) }""",
    "intensity": """pub fn intensity(self) -> f64 {
        math::sqrt(self.valence * self.valence + self.arousal * self.arousal) }""",
    "angle": """pub fn angle(self) -> f64 { math::atan2(self.arousal, self.valence) }""",
    "blend": """pub fn blend(self, other: Self, t: f64) -> Result<Self> {
        validate_finite(t, "")?;
        let t = t.clamp(0.0, 1.0);
        Ok(Self { valence: self.valence + t * (other.valence - self.valence),
            arousal: self.arousal + t * (other.arousal - self.arousal), }) }""",
    "canonical_affect": "pub fn canonical_affect(self) -> Affect { match self {"
                        + "".join(f"Self::{e} => Affect {{ valence: {sv}LITERAL, arousal: {sa}LITERAL, }},"
                                  for e, (sv, sa) in EM_SIGNS.items()) + "} }",
    "classify_emotion": """pub fn classify_emotion(affect: Affect) -> BasicEmotion {
        use BasicEmotion::*;
        let emotions = [""" + ", ".join(EM_ORDER) + """];
        let mut best = Happiness;
        let mut best_dist = f64::MAX;
        for e in emotions {
            let d = affect.distance(e.canonical_affect());
            if d < best_dist { best_dist = d; best = e; } }
        best }""",
    "appraise": """pub fn appraise(dims: &AppraisalDimensions) -> Result<Affect> {
        validate_finite(dims.novelty, "")?;
        validate_finite(dims.pleasantness, "")?;
        validate_finite(dims.goal_conduciveness, "")?;
        validate_finite(dims.coping_potential, "")?;
        validate_finite(dims.norm_compatibility, "")?;
        let valence = (LITERAL * dims.pleasantness + LITERAL * dims.goal_conduciveness).clamp(-1.0, 1.0);
        let arousal = (LITERAL * dims.novelty - LITERAL * dims.coping_potential).clamp(-1.0, 1.0);
        Ok(Affect { valence, arousal }) }""",
    "regulate": """pub fn regulate(affect: Affect, strategy: RegulationStrategy, effort: f64) -> Result<Affect> {
        validate_finite(effort, "")?;
        let effort = effort.clamp(0.0, 1.0);
        let reduction = strategy.effectiveness() * effort;
        Ok(Affect { valence: affect.valence * (1.0 - reduction), arousal: affect.arousal * (1.0 - reduction), }) }""",
    "yerkes_dodson": """pub fn yerkes_dodson(arousal: f64, optimal: f64, spread: f64) -> Result<f64> {
        validate_finite(arousal, "")?;
        validate_finite(optimal, "")?;
        crate::error::validate_positive(spread, "")?;
        let deviation = arousal - optimal;
        let perf = 1.0 - (deviation * deviation) / (spread * spread);
        Ok(perf.max(0.0)) }""",
    "mood_congruent_bias": """pub fn mood_congruent_bias(base_probability: f64, current_affect: Affect,
            memory_affect: Affect, congruence_weight: f64,) -> Result<f64> {
        validate_finite(base_probability, "")?;
        validate_finite(congruence_weight, "")?;
        for (value, name) in [(current_affect.valence, ""), (current_affect.arousal, ""),
            (memory_affect.valence, ""), (memory_affect.arousal, ""),] { validate_finite(value, name)?; }
        if congruence_weight < 0.0 { return Err(BodhError::InvalidParameter("".into(),)); }
        let max_dist = core::f64::consts::SQRT_2 * 2.0;
        let dist = current_affect.distance(memory_affect);
        let similarity = 1.0 - (dist / max_dist).min(1.0);
        let biased = base_probability * (1.0 + congruence_weight * similarity);
        Ok(biased.clamp(0.0, 1.0)) }""",
}
EM_USE = "use crate::math; use serde::{Deserialize, Serialize}; use crate::error::{BodhError, Result, validate_finite};"
EM_ERROR_SOURCE = {  # error.rs's fns emotion calls, from `fn` (their `pub(crate)` aside) to the closing brace
    "invalid": """fn invalid(name: &str, requirement: &str, value: f64) -> BodhError {
        BodhError::InvalidParameter(format!("")) }""",
    "validate_finite": """fn validate_finite(value: f64, name: &str) -> Result<()> {
        if value.is_finite() { Ok(()) } else { Err(invalid(name, "", value)) } }""",
    "validate_positive": """fn validate_positive(value: f64, name: &str) -> Result<()> {
        validate_finite(value, name)?;
        if value > 0.0 { Ok(()) } else { Err(invalid(name, "", value)) } }""",
}
EM_MATH_SOURCE = (  # math.rs's shims emotion calls: sqrt (always libm's); atan2's invocation, the macro's 2-arg arms
    "fn sqrt(x: f64) -> f64 { libm::sqrt(x) }",
    "std_or_libm!( atan2(y, x) => atan2 / atan2 );",
    "(@std $method:ident $x:ident, $y:ident) => { $x.$method($y) };",
    "libm::$libm($($arg),+)",
)
EM_PUB = {"Affect::new", "Affect::distance", "Affect::intensity", "Affect::angle", "Affect::blend",
          "BasicEmotion::canonical_affect", "classify_emotion", "appraise", "RegulationStrategy::effectiveness",
          "regulate", "yerkes_dodson", "mood_congruent_bias"}


def em_match_text(toks, k, e, text, what):
    """toks[k:e + 1] equal token for token to lex(text), EM_LIT matching one number; returns the numbers' texts."""
    want = lex(text)
    got = toks[k:e + 1]
    assert len(got) == len(want) and all(w == g or w == EM_LIT and g[0] == "num" for w, g in zip(want, got)), \
        f"{what}: rust-old/src reads `{' '.join(v for _k, v in got)}`"
    return [g[1] for w, g in zip(want, got) if w == EM_LIT]


def emotion_from_source(root):
    """From rust-old/src/emotion.rs's library code, with lex: the `use` lines that open it (EM_USE); its items, which
    must be the structs Affect and AppraisalDimensions, the enums BasicEmotion and RegulationStrategy, one `impl` of
    Affect, BasicEmotion and RegulationStrategy, no const or static, and the fns of EM_SOURCE plus effectiveness; each
    EM_SOURCE fn found once and equal token for token to its text, EM_LIT matching one float literal, read there; the
    structs' fields (struct_fields), BasicEmotion's variants (no table) and RegulationStrategy's variants and
    `effectiveness` table (unit_enum_from_source). Also error.rs's validators and math.rs's shims, token for token.
    Returns (the pub fns, {fn: its literals' texts}, {struct: fields}, BasicEmotion's variants, RegulationStrategy's
    variants, its table)."""
    toks = library_tokens(root, "emotion")
    want = lex(EM_USE)
    assert toks[:len(want)] == want, f"the use lines: {' '.join(v for _k, v in toks[:len(want)])}"
    for item in ("const", "static", "trait", "macro_rules", "type", "mod", "unsafe"):
        assert ("id", item) not in toks, f"a `{item}` in emotion.rs"
    after = lambda kw: [toks[i + 1][1] for i in range(len(toks) - 1) if toks[i] == ("id", kw)]     # noqa: E731
    assert after("struct") == ["Affect", "AppraisalDimensions"], f"the structs {after('struct')}"
    assert after("enum") == ["BasicEmotion", "RegulationStrategy"], f"the enums {after('enum')}"
    assert after("impl") == ["Affect", "BasicEmotion", "RegulationStrategy"], f"the impl blocks {after('impl')}"
    assert sorted(after("fn")) == sorted(list(EM_SOURCE) + ["effectiveness"]), f"the fns {after('fn')}"
    pub, lits = pub_fns(toks), {}
    for name, text in EM_SOURCE.items():
        _b, e = fn_body(toks, name)
        k = next(i for i in range(len(toks) - 1) if toks[i] == ("id", "fn") and toks[i + 1] == ("id", name))
        k -= toks[k - 1] == ("id", "pub")
        lits[name] = em_match_text(toks, k, e, text, name)
    # error.rs: the validators emotion calls, and the one constructor of their refusals.
    etoks = library_tokens(root, "error")
    for name, text in EM_ERROR_SOURCE.items():
        _b, e = fn_body(etoks, name)
        k = next(i for i in range(len(etoks) - 1) if etoks[i] == ("id", "fn") and etoks[i + 1] == ("id", name))
        assert not em_match_text(etoks, k, e, text, f"error.rs's {name}")
    # math.rs: each shim text found exactly once.
    mtoks = library_tokens(root, "math")
    for text in EM_MATH_SOURCE:
        pat = lex(text)
        hits = [i for i in range(len(mtoks) - len(pat) + 1) if mtoks[i:i + len(pat)] == pat]
        assert len(hits) == 1, f"math.rs: `{text}` found {len(hits)} times"
    fields = {s: struct_fields(toks, s) for s in ("Affect", "AppraisalDimensions")}
    be, _none = unit_enum_from_source(root, "emotion", "BasicEmotion", None)
    rs, table = unit_enum_from_source(root, "emotion", "RegulationStrategy", "effectiveness")
    return pub, lits, fields, be, rs, table


def em_distance(sv, sa, ov, oa, info=None):
    """Affect::distance: `dv = self.valence - other.valence`, `da = self.arousal - other.arousal`, then
    `math::sqrt(dv * dv + da * da)`, each operation rounded once."""
    dv, da = ieee_sub(sv, ov), ieee_sub(sa, oa)
    qv, qa = ieee_mul(dv, dv), ieee_mul(da, da)
    s = ieee_add(qv, qa, F64)
    if info is not None:
        info.update(d=(dv, da), sq=(qv, qa), sum=s)
    return pm_sqrt(s)


def em_new(v, a, row):
    row.check("valence finite", v_finite, v)
    row.check("arousal finite", v_finite, a)
    row.step = "ok"
    return [rust_clamp_b(v, -1.0, 1.0), rust_clamp_b(a, -1.0, 1.0)]


def em_distance_row(sv, sa, ov, oa, row):
    return em_distance(sv, sa, ov, oa, row.info)


def em_intensity(v, a, row):
    """`math::sqrt(self.valence * self.valence + self.arousal * self.arousal)`."""
    qv, qa = ieee_mul(v, v), ieee_mul(a, a)
    s = ieee_add(qv, qa, F64)
    row.info.update(sq=(qv, qa), sum=s)
    return pm_sqrt(s)


def em_angle(v, a, row):
    """`math::atan2(self.arousal, self.valence)`: `arousal.atan2(valence)`, MPFR's correctly rounded value."""
    return mpfr_ref.cr2("atan2", a, v)


def em_blend(sv, sa, ov, oa, t, row):
    """validate_finite(t), `t.clamp(0.0, 1.0)`, then `self.x + t * (other.x - self.x)` for each field."""
    row.check("t finite", v_finite, t)
    tc = rust_clamp_b(t, 0.0, 1.0)
    row.step = "ok"
    diffs = (ieee_sub(ov, sv), ieee_sub(oa, sa))
    row.info.update(t=tc, diffs=diffs)
    return [ieee_add(sv, ieee_mul(tc, diffs[0]), F64), ieee_add(sa, ieee_mul(tc, diffs[1]), F64)]


def em_classify(v, a, row):
    """The first strict minimum of the six distances, from `best = Happiness`, `best_dist = f64::MAX`."""
    best, best_dist, ds = "Happiness", STD[("f64", "MAX")], []
    for e in EM_ORDER:
        d = em_distance(v, a, *EM_SRC["canonical"][e])
        ds.append(d)
        if f_cmp(d, "<", best_dist):
            best_dist, best = d, e
    row.info.update(ds=ds, best=best)
    return f"e:BasicEmotion.{best}"


def em_appraise(n, p, g, c, m, row):
    """validate_finite on each dimension in declaration order, then `(0.5 * p + 0.5 * g).clamp(-1.0, 1.0)` and
    `(0.6 * n - 0.4 * c).clamp(-1.0, 1.0)`, the weights read from the source."""
    for step, x in zip(EM_DIMS, (n, p, g, c, m)):
        row.check(step + " finite", v_finite, x)
    row.step = "ok"
    w = EM_SRC["weights"]
    val = ieee_add(ieee_mul(w["w_pleasantness"], p), ieee_mul(w["w_goal"], g), F64)
    aro = ieee_sub(ieee_mul(w["w_novelty"], n), ieee_mul(w["w_coping"], c))
    row.info.update(raw=(val, aro))
    return [rust_clamp_b(val, -1.0, 1.0), rust_clamp_b(aro, -1.0, 1.0)]


def em_regulate(v, a, strategy, effort, row):
    """validate_finite(effort), `effort.clamp(0.0, 1.0)`, `reduction = effectiveness * effort`, each field times
    `(1.0 - reduction)`."""
    row.check("effort finite", v_finite, effort)
    row.step = "ok"
    e = rust_clamp_b(effort, 0.0, 1.0)
    keep = ieee_sub(1.0, ieee_mul(EM_SRC["effectiveness"][strategy], e))
    row.info.update(effort=e, keep=keep)
    return [ieee_mul(v, keep), ieee_mul(a, keep)]


def em_yerkes_dodson(arousal, optimal, spread, row):
    """validate_finite(arousal), validate_finite(optimal), validate_positive(spread) (finite, then `> 0.0`), then
    `1.0 - (deviation * deviation) / (spread * spread)` and `perf.max(0.0)`."""
    row.check("arousal finite", v_finite, arousal)
    row.check("optimal finite", v_finite, optimal)
    row.check("spread finite", v_finite, spread)
    row.step = "spread positive"
    if not f_cmp(spread, ">", 0.0):
        raise Refusal(IP)
    row.step = "ok"
    dev = ieee_sub(arousal, optimal)
    num, den = ieee_mul(dev, dev), ieee_mul(spread, spread)
    perf = ieee_sub(1.0, ieee_div(num, den))
    row.info.update(dev=dev, num=num, den=den, perf=perf)
    return rust_maxmin_safe(True, perf, 0.0)


def em_mood(bp, cv, ca, mv, ma, w, row):
    """validate_finite on base_probability, congruence_weight, then the four affect fields; `congruence_weight < 0.0`
    refused; then `1.0 - (dist / (SQRT_2 * 2.0)).min(1.0)`, `bp * (1.0 + w * similarity)` and `.clamp(0.0, 1.0)`."""
    row.check("base_probability finite", v_finite, bp)
    row.check("congruence_weight finite", v_finite, w)
    for step, x in zip(EM_MOOD_FIELDS, (cv, ca, mv, ma)):
        row.check(step + " finite", v_finite, x)
    row.step = "congruence_weight sign"
    if f_cmp(w, "<", 0.0):
        raise Refusal(IP)
    row.step = "ok"
    max_dist = ieee_mul(STD[("consts", "SQRT_2")], 2.0)
    dist = em_distance(cv, ca, mv, ma, row.info)
    ratio = ieee_div(dist, max_dist)
    sim = ieee_sub(1.0, rust_maxmin_safe(False, ratio, 1.0))
    biased = ieee_mul(bp, ieee_add(1.0, ieee_mul(w, sim), F64))
    row.info.update(dist=dist, ratio=ratio, sim=sim, biased=biased)
    return rust_clamp_b(biased, 0.0, 1.0)


EM_FNS = {  # fn: (class, input shape, model, the error variants it can return); shapes: f an f64, A an Affect's two
    # fields, D AppraisalDimensions' five, r a RegulationStrategy, b a BasicEmotion
    EM + "Affect::new": ("A", "ff", em_new, {IP}),
    EM + "Affect::distance": ("B", "AA", em_distance_row, set()),
    EM + "Affect::intensity": ("B", "A", em_intensity, set()),
    EM + "Affect::angle": ("C", "A", em_angle, set()),
    EM + "Affect::blend": ("B", "AAf", em_blend, {IP}),
    EM + "classify_emotion": ("A", "A", em_classify, set()),
    EM + "appraise": ("B", "D", em_appraise, {IP}),
    EM + "regulate": ("B", "Arf", em_regulate, {IP}),
    EM + "yerkes_dodson": ("B", "fff", em_yerkes_dodson, {IP}),
    EM + "mood_congruent_bias": ("B", "fAAf", em_mood, {IP}),
}
EM_AFFECT_OUT = {EM + "Affect::new", EM + "Affect::blend", EM + "appraise", EM + "regulate"}   # Ok is an Affect
EM_CANON = EM + "BasicEmotion::canonical_affect"
EM_JSON = {EM + f"{s}::{m}": "A" for s in ("Affect", "AppraisalDimensions") for m in ("to_json", "from_json")}
EM_BHAVA = {  # a `bhava: <call>; ` note: bhava's call shape → the fn it reaches
    "affect_from_mood": EM + "Affect::new", "classify_mood": EM + "classify_emotion",
    "affect_from_appraisal": EM + "appraise", "yerkes_dodson_performance": EM + "yerkes_dodson",
    "mood_congruent_bias": EM + "mood_congruent_bias"}
EM_KINDS = ("NaN", "+inf", "-inf")


def em_pairs():
    """The pairs of canonical emotions whose Voronoi cells share an edge in the plane (the Affect's fields are pub, so
    classify_emotion sees the whole plane), from the canonical positions read: X and Y are adjacent when some point of
    their bisector is strictly nearer to both than to every other emotion, in exact arithmetic (the bisector is
    parametrised, each other emotion cuts it to a half-line, and the intersection must be a proper interval). Also the
    Voronoi vertices: the triples whose three pairs are adjacent and whose circumcentre is nearer to none of the
    others."""
    P = {e: tuple(Fraction(x) for x in EM_SRC["canonical"][e]) for e in EM_ORDER}
    d2 = lambda p, q: (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2                    # noqa: E731
    pairs = []
    for i, x in enumerate(EM_ORDER):
        for y in EM_ORDER[i + 1:]:
            X, Y = P[x], P[y]
            mid = ((X[0] + Y[0]) / 2, (X[1] + Y[1]) / 2)
            dirv = (X[1] - Y[1], Y[0] - X[0])
            lo = hi = None
            empty = False
            for z in EM_ORDER:
                if z in (x, y):
                    continue
                Z = P[z]
                # |p − X|² < |p − Z|² at p = mid + s·dirv is linear in s: a·s < b.
                a = 2 * (dirv[0] * (Z[0] - X[0]) + dirv[1] * (Z[1] - X[1]))
                b = (d2(Z, (0, 0)) - d2(X, (0, 0))) - 2 * (mid[0] * (Z[0] - X[0]) + mid[1] * (Z[1] - X[1]))
                if a > 0:
                    hi = b / a if hi is None else min(hi, b / a)
                elif a < 0:
                    lo = b / a if lo is None else max(lo, b / a)
                elif b <= 0:
                    empty = True
            if not empty and (lo is None or hi is None or lo < hi):
                pairs.append((x, y))
    vertices = []
    adj = set(pairs)
    for i, x in enumerate(EM_ORDER):
        for j, y in enumerate(EM_ORDER[i + 1:], i + 1):
            for z in EM_ORDER[j + 1:]:
                if not {(x, y), (x, z), (y, z)} <= adj:
                    continue
                (ax, ay), (bx, by), (cx, cy) = P[x], P[y], P[z]
                den = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
                if den == 0:
                    continue
                ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay)
                      + (cx * cx + cy * cy) * (ay - by)) / den
                uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx)
                      + (cx * cx + cy * cy) * (bx - ax)) / den
                r2 = d2((ux, uy), P[x])
                if all(d2((ux, uy), P[w]) > r2 for w in EM_ORDER if w not in (x, y, z)):
                    vertices.append((x, y, z))
    return pairs, vertices


EM_NEAR = Fraction(1, 1 << 50)  # a classify row is at a boundary when the exact squared distances differ by this


def em_classify_edge_names(pairs, vertices):
    names = [f"canonical {e}: itself" for e in EM_ORDER]
    for x, y in pairs:
        names += [f"{x}|{y} boundary, {x} side", f"{x}|{y} boundary, {y} side",
                  f"{x}|{y} tie (equal f64 distances): {x}, the earlier"]
    names += [f"near the {x}|{y}|{z} vertex" for x, y, z in vertices]
    names += ["the origin (+0.0, +0.0): Disgust", "an exact tie (equal real distances): the earlier",
              "rounding picks the earlier emotion (exact arithmetic: the later)",
              "rounding picks the later emotion (exact arithmetic: the earlier)",
              "a three-way f64 tie: the earliest", "a far finite affect, all six distances equal: Happiness",
              "a finite affect whose every distance overflows to +inf: Happiness",
              "a NaN field: Happiness", "an infinite field (every distance +inf): Happiness",
              "an affect outside [-1, 1]^2 (no clamp)"]
    return names


def em_field_kind(x):
    w = bits(x)
    if is_nan_b(w):
        return "NaN"
    if not is_finite_b(w):
        return "+inf" if w >> 63 == 0 else "-inf"
    if w & ~SIGN == 0:
        return "-0.0" if w >> 63 else "+0.0"
    return "-finite" if w >> 63 else "+finite"


def em_subnormal(x):
    """x is a nonzero subnormal: its exponent bits zero, its significand not."""
    w = bits(x)
    return (w >> 52) & 0x7FF == 0 and w & ((1 << 52) - 1) != 0


def em_clamp_names(what, lo, hi):
    """The names one `.clamp(lo, hi)` reaches (em_clamp_edges)."""
    return [f"{what} < {lo} clamped", f"{what} > {hi} clamped", f"{what} exactly {lo} kept",
            f"{what} exactly {hi} kept",
            f"{what} one ulp below {lo} clamped", f"{what} one ulp above {hi} clamped",
            f"{what} one ulp inside {lo} kept", f"{what} one ulp inside {hi} kept"]


def em_clamp_edges(what, x, lo, hi):
    """Which side of `.clamp(lo, hi)` x falls on, with its closest neighbours (lo and hi are 0.0 or ±1.0)."""
    e = set()
    if x != x:
        return e
    lo_v, hi_v = float(lo), float(hi)
    down = lambda y: from_bits(bits(y) - 1) if y > 0 else from_bits(bits(y) + 1) if y < 0 else -from_bits(1)  # noqa
    up = lambda y: from_bits(bits(y) + 1) if y > 0 else from_bits(bits(y) - 1) if y < 0 else from_bits(1)    # noqa
    if f_cmp(x, "<", lo_v):
        e.add(f"{what} < {lo} clamped")
        if bits(x) == bits(down(lo_v)):
            e.add(f"{what} one ulp below {lo} clamped")
    elif f_cmp(x, ">", hi_v):
        e.add(f"{what} > {hi} clamped")
        if bits(x) == bits(up(hi_v)):
            e.add(f"{what} one ulp above {hi} clamped")
    else:
        if bits(x) == bits(lo_v):
            e.add(f"{what} exactly {lo} kept")
        if bits(x) == bits(hi_v):
            e.add(f"{what} exactly {hi} kept")
        if bits(x) == bits(up(lo_v)):
            e.add(f"{what} one ulp inside {lo} kept")
        if bits(x) == bits(down(hi_v)):
            e.add(f"{what} one ulp inside {hi} kept")
    return e


EM_ATAN2 = [f"valence {kv}, arousal {ka}" for kv in ("+0.0", "-0.0", "+finite", "-finite", "+inf", "-inf", "NaN")
            for ka in ("+0.0", "-0.0", "+finite", "-finite", "+inf", "-inf", "NaN")]
EM_EDGES = {  # fn: the branch points and check-order cases the rows must reach (em_edges' names); classify_emotion's
    # are added by check_emotion from the canonical positions read (em_classify_edge_names)
    "Affect::new": [f"{f} {k} refused" for f in EM_AFFECT for k in EM_KINDS]
                   + ["a valence refusal with a non-finite arousal"]
                   + [n for f in EM_AFFECT for n in em_clamp_names(f, "-1", "1")]
                   + [f"{f} -0.0 kept" for f in EM_AFFECT] + [f"{f} ±f64::MAX clamped" for f in EM_AFFECT],
    "Affect::distance": ["identical affects: +0.0", "a -0.0 difference (squared +0.0)", "a NaN field: NaN",
                         "an infinite field: +inf", "same-signed infinities (inf - inf): NaN",
                         "a NaN with an infinite difference: NaN (no hypot)",
                         "a difference of finite fields that overflows: +inf",
                         "a finite difference whose square overflows: +inf (no hypot)",
                         "two finite squares whose sum overflows: +inf",
                         "a nonzero difference whose square underflows (no hypot)",
                         "opposite corners of [-1, 1]^2: SQRT_2 * 2.0"],
    "Affect::intensity": ["the origin: +0.0", "-0.0 fields: +0.0", "a NaN field: NaN", "an infinite field: +inf",
                          "a NaN with an infinite field: NaN (no hypot)",
                          "a finite field whose square overflows: +inf (no hypot)",
                          "two finite squares whose sum overflows: +inf",
                          "a nonzero field whose square underflows (no hypot)", "a unit axis point: 1"],
    "Affect::angle": EM_ATAN2 + ["(0, 1): pi/2", "(-1, 0): pi", "(0, -1): -pi/2", "a result that underflows",
                                 "quadrant I", "quadrant II", "quadrant III", "quadrant IV"],
    "Affect::blend": [f"t {k} refused" for k in EM_KINDS]
                     + em_clamp_names("t", "0", "1")
                     + ["t -0.0 kept by the clamp",
                        "t -0.0 gives a -0.0 field where +0.0 gives +0.0", "t 0 with an infinite difference: NaN",
                        "t 1 misses other by rounding", "t 1 gives other exactly", "0 < t < 1",
                        "a NaN field passes (only t is validated)", "an infinite field passes",
                        "a refusal with a non-finite field (only t is validated)",
                        "a difference of finite fields that overflows"],
    "appraise": [f"{d} {k} refused" for d in EM_DIMS for k in EM_KINDS]
                + [f"a {d} refusal with a later non-finite dimension" for d in EM_DIMS[:-1]]
                + [n for f in EM_AFFECT for n in em_clamp_names(f, "-1", "1")]
                + ["valence -0.0", "arousal -0.0", "valence +0.0", "arousal +0.0", "all zeros: (+0.0, +0.0)",
                   "a huge norm_compatibility ignored"],
    "regulate": [f"effort {k} refused" for k in EM_KINDS]
                + ["a refusal with a non-finite affect field"] + em_clamp_names("effort", "0", "1")
                + ["effort -0.0 kept by the clamp", "effort 0: the affect unchanged", "a NaN affect field passes",
                   "an infinite affect field passes", "a -0.0 affect field stays -0.0",
                   "a product that underflows to a subnormal"],
    "yerkes_dodson": [f"{a} {k} refused" for a in ("arousal", "optimal", "spread") for k in EM_KINDS]
                     + ["spread +0.0 refused", "spread -0.0 refused", "spread < 0 refused",
                        "an arousal refusal with a non-finite optimal", "an arousal refusal with an invalid spread",
                        "an optimal refusal with an invalid spread", "spread the least subnormal accepted",
                        "perf 1 at the optimum", "0 < perf < 1 kept", "perf exactly +0.0 (deviation = ±spread)",
                        "perf < 0 floored to +0.0", "perf in (0, 2^-40] kept", "perf in [-2^-40, 0) floored",
                        "perf -inf floored (the deviation's square overflows)",
                        "perf -inf floored (spread² underflows to 0)",
                        "perf NaN floored: 0/0 (deviation 0, spread² underflows)",
                        "perf NaN floored: inf/inf (both squares overflow)",
                        "the deviation of finite inputs overflows", "spread² overflows: perf 1",
                        "a nonzero deviation whose square underflows: perf 1"],
    "mood_congruent_bias": [f"{a} {k} refused" for a in ("base_probability", "congruence_weight") + EM_MOOD_FIELDS
                            for k in EM_KINDS]
                           + ["congruence_weight < 0 refused", "congruence_weight -0.0 accepted",
                              "a base_probability refusal with a non-finite congruence_weight",
                              "a congruence_weight refusal with a non-finite affect field",
                              "a negative congruence_weight with a non-finite affect field (finiteness first)",
                              "a negative congruence_weight with a non-finite base_probability",
                              "an affect field refusal with a later non-finite field",
                              "identical affects: similarity 1", "ratio < 1 kept", "ratio exactly 1 (opposite corners)",
                              "ratio > 1 capped", "ratio in [1 - 2^-40, 1) kept", "ratio in (1, 1 + 2^-40] capped",
                              "ratio +inf capped (a squared difference overflows)",
                              "congruence_weight 0: base_probability"]
                           + em_clamp_names("biased", "0", "1")
                           + ["biased -0.0 kept (base_probability -0.0)", "biased overflows to +inf: 1",
                              "biased overflows to -inf: +0.0"],
}
_EM_MAX, _EM_TINY = STD[("f64", "MAX")], from_bits(1)
_EM_SAME = (0.3, 0.3, 0.3, 0.3)                                 # two identical affects: similarity 1
EM_GAPS = {}  # fn: [(a branch point worth a row that the corpus does not reach yet, a witness: the model's
# arguments, its outputs)]; reported, not failed; check_emotion runs each witness through the model. None now:
# the 19 it listed are rows of the corpus, and required.


def em_args(fn, ins, fields, be, rs):
    """(the row's inputs as the model's arguments, None) or (None, why they are not the fn's shape): `f` one f64, `A` an
    Affect's fields in declaration order (read from the source), handed on in EM_AFFECT's order, `D` the five
    AppraisalDimensions fields likewise in EM_DIMS' order, `r` an `e:RegulationStrategy.<V>`, `b` an
    `e:BasicEmotion.<V>`."""
    shape = EM_FNS[fn][1] if fn in EM_FNS else "b"
    args, c = [], 0
    for s in shape:
        if s in "AD":
            decl = [n for n, _t in fields["Affect" if s == "A" else "AppraisalDimensions"]]
            vals = ins[c:c + len(decl)]
            if len(vals) != len(decl) or not all(isinstance(x, float) for x in vals):
                return None, f"not {len(decl)} f64 fields at {c}"
            got = dict(zip(decl, vals))
            args += [got[n] for n in (EM_AFFECT if s == "A" else EM_DIMS)]
            c += len(decl)
        elif s == "f":
            if c >= len(ins) or not isinstance(ins[c], float):
                return None, f"no f64 at {c}"
            args.append(ins[c])
            c += 1
        else:
            enum, names = ("RegulationStrategy", rs) if s == "r" else ("BasicEmotion", be)
            pre = f"e:{enum}."
            if c >= len(ins) or not isinstance(ins[c], str) or not ins[c].startswith(pre) \
                    or ins[c][len(pre):] not in names:
                return None, f"no {enum} variant of rust-old/src at {c}"
            args.append(ins[c][len(pre):])
            c += 1
    return (args, None) if c == len(ins) else (None, "tokens past the last argument")


def em_edges(name, args, outcome, want, row, pairs):
    """The EM_EDGES names one row reaches, from the model's trace (`row.step`, `row.info`)."""
    e, ok, info = set(), outcome == "ok", row.info
    nonfinite = lambda x: not is_finite_b(bits(x))                                  # noqa: E731
    kind = em_field_kind
    if name == "Affect::new":
        v, a = args
        if not ok:
            label = row.step[:-len(" finite")]
            e.add(f"{label} {kind(v if label == 'valence' else a)} refused")
            if label == "valence" and nonfinite(a):
                e.add("a valence refusal with a non-finite arousal")
            return e
        for f, x in zip(EM_AFFECT, args):
            e |= em_clamp_edges(f, x, "-1", "1")
            if bits(x) == SIGN:
                e.add(f"{f} -0.0 kept")
            if f_abs(x) == STD[("f64", "MAX")]:
                e.add(f"{f} ±f64::MAX clamped")
    elif name == "Affect::distance":
        sv, sa, ov, oa = args
        (dv, da), (qv, qa), s = info["d"], info["sq"], info["sum"]
        fields = (sv, sa, ov, oa)
        if all(x == x for x in fields) and bits(sv) == bits(ov) and bits(sa) == bits(oa) and bits(want) == 0:
            e.add("identical affects: +0.0")
        if any(bits(x) == SIGN for x in (dv, da)):
            e.add("a -0.0 difference (squared +0.0)")
        if any(x != x for x in fields):
            e.add("a NaN field: NaN")
        if any(math.isinf(x) for x in fields) and want == math.inf:
            e.add("an infinite field: +inf")
        for x, y in ((sv, ov), (sa, oa)):
            if math.isinf(x) and math.isinf(y) and (x > 0) == (y > 0):
                e.add("same-signed infinities (inf - inf): NaN")
            if math.isfinite(x) and math.isfinite(y) and not math.isfinite(ieee_sub(x, y)):
                e.add("a difference of finite fields that overflows: +inf")
        if (dv != dv and math.isinf(da)) or (da != da and math.isinf(dv)):
            e.add("a NaN with an infinite difference: NaN (no hypot)")
        for d, q in ((dv, qv), (da, qa)):
            if math.isfinite(d) and math.isinf(q):
                e.add("a finite difference whose square overflows: +inf (no hypot)")
            if math.isfinite(d) and d != 0.0 and math.isfinite(q) and Fraction(q) < MIN_POSITIVE_Q:
                e.add("a nonzero difference whose square underflows (no hypot)")
        if math.isfinite(qv) and math.isfinite(qa) and math.isinf(s):
            e.add("two finite squares whose sum overflows: +inf")
        if {bits(sv), bits(sa)} == {bits(1.0)} and {bits(ov), bits(oa)} == {bits(-1.0)} or \
                {bits(sv), bits(sa)} == {bits(-1.0)} and {bits(ov), bits(oa)} == {bits(1.0)}:
            if bits(want) == bits(ieee_mul(STD[("consts", "SQRT_2")], 2.0)):
                e.add("opposite corners of [-1, 1]^2: SQRT_2 * 2.0")
    elif name == "Affect::intensity":
        v, a = args
        (qv, qa), s = info["sq"], info["sum"]
        if bits(v) == 0 and bits(a) == 0:
            e.add("the origin: +0.0")
        if bits(v) == SIGN or bits(a) == SIGN:
            if f_cmp(v, "==", 0.0) and f_cmp(a, "==", 0.0) and bits(want) == 0:
                e.add("-0.0 fields: +0.0")
        if v != v or a != a:
            e.add("a NaN field: NaN")
            if math.isinf(v) or math.isinf(a):
                e.add("a NaN with an infinite field: NaN (no hypot)")
        elif math.isinf(v) or math.isinf(a):
            e.add("an infinite field: +inf")
        for x, q in ((v, qv), (a, qa)):
            if math.isfinite(x) and math.isinf(q):
                e.add("a finite field whose square overflows: +inf (no hypot)")
            if math.isfinite(x) and x != 0.0 and math.isfinite(q) and Fraction(q) < MIN_POSITIVE_Q:
                e.add("a nonzero field whose square underflows (no hypot)")
        if math.isfinite(qv) and math.isfinite(qa) and math.isinf(s):
            e.add("two finite squares whose sum overflows: +inf")
        if sorted([f_abs(v), f_abs(a)]) == [0.0, 1.0] and want == 1.0:
            e.add("a unit axis point: 1")
    elif name == "Affect::angle":
        v, a = args
        e.add(f"valence {kind(v)}, arousal {kind(a)}")
        named = {(0.0, 1.0): "(0, 1): pi/2", (-1.0, 0.0): "(-1, 0): pi", (0.0, -1.0): "(0, -1): -pi/2"}
        if bits(v) in (0, bits(1.0), bits(-1.0)) and bits(a) in (0, bits(1.0), bits(-1.0)):
            e.add(named.get((v, a), ""))
        if em_subnormal(want):
            e.add("a result that underflows")
        if math.isfinite(v) and math.isfinite(a) and v != 0.0 and a != 0.0:
            e.add({(True, True): "quadrant I", (False, True): "quadrant II", (False, False): "quadrant III",
                   (True, False): "quadrant IV"}[(v > 0, a > 0)])
    elif name == "Affect::blend":
        sv, sa, ov, oa, t = args
        fields = (sv, sa, ov, oa)
        if not ok:
            e.add(f"t {kind(t)} refused")
            if any(nonfinite(x) for x in fields):
                e.add("a refusal with a non-finite field (only t is validated)")
            return e
        tc, diffs = info["t"], info["diffs"]
        e |= em_clamp_edges("t", t, "0", "1")
        if f_cmp(t, ">", 0.0) and f_cmp(t, "<", 1.0):
            e.add("0 < t < 1")
        if bits(t) == SIGN and bits(tc) == SIGN:
            e.add("t -0.0 kept by the clamp")
            alt = em_blend(sv, sa, ov, oa, 0.0, ByRow())
            if any(bits(x) == SIGN and bits(y) == 0 for x, y in zip(want, alt)):
                e.add("t -0.0 gives a -0.0 field where +0.0 gives +0.0")
        if f_cmp(tc, "==", 0.0) and any(math.isinf(d) for d in diffs) and any(x != x for x in want):
            e.add("t 0 with an infinite difference: NaN")
        if bits(tc) == bits(1.0) and all(math.isfinite(x) for x in fields):
            e.add("t 1 gives other exactly" if bits(want[0]) == bits(ov) and bits(want[1]) == bits(oa)
                  else "t 1 misses other by rounding")
        if any(x != x for x in fields):
            e.add("a NaN field passes (only t is validated)")
        if any(math.isinf(x) for x in fields):
            e.add("an infinite field passes")
        for (x, y), d in zip(((sv, ov), (sa, oa)), diffs):
            if math.isfinite(x) and math.isfinite(y) and math.isinf(d):
                e.add("a difference of finite fields that overflows")
    elif name == "classify_emotion":
        v, a = args
        ds, best = info["ds"], info["best"]
        if all(math.isfinite(x) for x in (v, a)):
            P = {x: tuple(Fraction(y) for y in EM_SRC["canonical"][x]) for x in EM_ORDER}
            D = {x: (Fraction(v) - P[x][0]) ** 2 + (Fraction(a) - P[x][1]) ** 2 for x in EM_ORDER}
            near = sorted(EM_ORDER, key=lambda x: (D[x], EM_ORDER.index(x)))
            x0, x1, x2 = near[:3]
            if (bits(v), bits(a)) == tuple(bits(y) for y in EM_SRC["canonical"][best]):
                e.add(f"canonical {best}: itself")
            if bits(v) == 0 and bits(a) == 0:
                e.add(f"the origin (+0.0, +0.0): {best}")
            if D[x1] - D[x0] <= EM_NEAR:
                pair = tuple(sorted((x0, x1), key=EM_ORDER.index))
                if best in pair:
                    e.add(f"{pair[0]}|{pair[1]} boundary, {best} side")
                if D[x1] == D[x0] and best == pair[0]:
                    e.add("an exact tie (equal real distances): the earlier")
            if D[x2] - D[x0] <= EM_NEAR:
                tri = tuple(sorted((x0, x1, x2), key=EM_ORDER.index))
                e.add(f"near the {tri[0]}|{tri[1]}|{tri[2]} vertex")
            exact_best = min(EM_ORDER, key=lambda x: (D[x], EM_ORDER.index(x)))
            if D[exact_best] < D[best]:
                e.add("rounding picks the earlier emotion (exact arithmetic: the later)"
                      if EM_ORDER.index(best) < EM_ORDER.index(exact_best)
                      else "rounding picks the later emotion (exact arithmetic: the earlier)")
            m = min(ds)
            tied = [x for x, d in zip(EM_ORDER, ds) if d == m]
            if len(tied) == 2 and tuple(tied) in pairs:
                e.add(f"{tied[0]}|{tied[1]} tie (equal f64 distances): {best}, the earlier")
            elif len(tied) == 3:
                e.add("a three-way f64 tie: the earliest")
            elif len(tied) == 6:
                e.add("a far finite affect, all six distances equal: Happiness" if math.isfinite(m)
                      else "a finite affect whose every distance overflows to +inf: Happiness")
            if not (f_cmp(f_abs(v), "<=", 1.0) and f_cmp(f_abs(a), "<=", 1.0)):
                e.add("an affect outside [-1, 1]^2 (no clamp)")
        elif v != v or a != a:
            e.add(f"a NaN field: {best}")
        else:
            e.add(f"an infinite field (every distance +inf): {best}")
    elif name == "appraise":
        if not ok:
            label = row.step[:-len(" finite")]
            at = EM_DIMS.index(label)
            e.add(f"{label} {kind(args[at])} refused")
            if any(nonfinite(x) for x in args[at + 1:]):
                e.add(f"a {label} refusal with a later non-finite dimension")
            return e
        raw = info["raw"]
        for f, x, y in zip(EM_AFFECT, raw, want):
            e |= em_clamp_edges(f, x, "-1", "1")
            e.add({0: f"{f} +0.0", SIGN: f"{f} -0.0"}.get(bits(y), ""))
        if all(bits(x) == 0 for x in args) and [bits(y) for y in want] == [0, 0]:
            e.add("all zeros: (+0.0, +0.0)")
        if not (math.isfinite(raw[0]) and math.isfinite(raw[1])):
            raise AssertionError(f"appraise's sums of finite dimensions are finite, got {raw}")
        if f_cmp(f_abs(args[4]), ">", 1e300):
            e.add("a huge norm_compatibility ignored")
    elif name == "regulate":
        v, a, _s, effort = args
        if not ok:
            e.add(f"effort {kind(effort)} refused")
            if nonfinite(v) or nonfinite(a):
                e.add("a refusal with a non-finite affect field")
            return e
        e |= em_clamp_edges("effort", effort, "0", "1")
        if bits(effort) == SIGN and bits(info["effort"]) == SIGN:
            e.add("effort -0.0 kept by the clamp")
        if f_cmp(info["effort"], "==", 0.0) and all(bits(x) == bits(y) for x, y in zip((v, a), want)):
            e.add("effort 0: the affect unchanged")
        if v != v or a != a:
            e.add("a NaN affect field passes")
        if math.isinf(v) or math.isinf(a):
            e.add("an infinite affect field passes")
        if any(bits(x) == SIGN and bits(y) == SIGN for x, y in zip((v, a), want)):
            e.add("a -0.0 affect field stays -0.0")
        if any(em_subnormal(y) for y in want):
            e.add("a product that underflows to a subnormal")
    elif name == "yerkes_dodson":
        ar, op, sp = args
        bad_spread = nonfinite(sp) or not f_cmp(sp, ">", 0.0)
        if not ok:
            if row.step == "spread positive":
                e.add({0: "spread +0.0 refused", SIGN: "spread -0.0 refused"}.get(bits(sp), "spread < 0 refused"))
                return e
            label = row.step[:-len(" finite")]
            e.add(f"{label} {kind(dict(zip(('arousal', 'optimal', 'spread'), args))[label])} refused")
            if label == "arousal" and nonfinite(op):
                e.add("an arousal refusal with a non-finite optimal")
            if label in ("arousal", "optimal") and bad_spread:
                e.add(f"an {label} refusal with an invalid spread")
            return e
        dev, num, den, perf = info["dev"], info["num"], info["den"], info["perf"]
        if bits(sp) == 1:
            e.add("spread the least subnormal accepted")
        if perf != perf:
            e.add("perf NaN floored: 0/0 (deviation 0, spread² underflows)" if num == 0.0
                  else "perf NaN floored: inf/inf (both squares overflow)")
        elif perf == -math.inf:
            e.add("perf -inf floored (the deviation's square overflows)" if math.isinf(num)
                  else "perf -inf floored (spread² underflows to 0)" if den == 0.0 else "")
        elif bits(perf) == bits(1.0):
            if bits(dev) in (0, SIGN):
                e.add("perf 1 at the optimum")
            elif math.isinf(den):
                e.add("spread² overflows: perf 1")
            elif num == 0.0:
                e.add("a nonzero deviation whose square underflows: perf 1")
        elif bits(perf) == 0:
            e.add("perf exactly +0.0 (deviation = ±spread)")
        elif f_cmp(perf, ">", 0.0):
            e.add("0 < perf < 1 kept")
            if Fraction(perf) <= Fraction(1, 1 << 40):
                e.add("perf in (0, 2^-40] kept")
        else:
            e.add("perf < 0 floored to +0.0")
            if -Fraction(perf) <= Fraction(1, 1 << 40):
                e.add("perf in [-2^-40, 0) floored")
        if math.isfinite(ar) and math.isfinite(op) and math.isinf(dev):
            e.add("the deviation of finite inputs overflows")
    elif name == "mood_congruent_bias":
        bp, cv, ca, mv, ma, w = args
        labels = ("base_probability", "current_affect.valence", "current_affect.arousal", "memory_affect.valence",
                  "memory_affect.arousal", "congruence_weight")
        vals = dict(zip(labels, args))
        fields = (cv, ca, mv, ma)
        if not ok:
            if row.step == "congruence_weight sign":
                e.add("congruence_weight < 0 refused")
                return e
            label = row.step[:-len(" finite")]
            e.add(f"{label} {kind(vals[label])} refused")
            if label == "base_probability" and nonfinite(w):
                e.add("a base_probability refusal with a non-finite congruence_weight")
            if label == "base_probability" and f_cmp(w, "<", 0.0):
                e.add("a negative congruence_weight with a non-finite base_probability")
            if label == "congruence_weight" and any(nonfinite(x) for x in fields):
                e.add("a congruence_weight refusal with a non-finite affect field")
            if label in EM_MOOD_FIELDS:
                if f_cmp(w, "<", 0.0):
                    e.add("a negative congruence_weight with a non-finite affect field (finiteness first)")
                if any(nonfinite(x) for x in fields[EM_MOOD_FIELDS.index(label) + 1:]):
                    e.add("an affect field refusal with a later non-finite field")
            return e
        ratio, sim, biased = info["ratio"], info["sim"], info["biased"]
        if bits(w) == SIGN:
            e.add("congruence_weight -0.0 accepted")
        if f_cmp(w, "==", 0.0) and bits(want) == bits(rust_clamp_b(bp, 0.0, 1.0)):
            e.add("congruence_weight 0: base_probability")
        if bits(sim) == bits(1.0):
            e.add("identical affects: similarity 1")
        if math.isinf(ratio):
            e.add("ratio +inf capped (a squared difference overflows)")
        elif f_cmp(ratio, "<", 1.0):
            e.add("ratio < 1 kept")
            if 1 - Fraction(ratio) <= Fraction(1, 1 << 40):
                e.add("ratio in [1 - 2^-40, 1) kept")
        elif bits(ratio) == bits(1.0):
            e.add("ratio exactly 1 (opposite corners)")
        else:
            e.add("ratio > 1 capped")
            if Fraction(ratio) - 1 <= Fraction(1, 1 << 40):
                e.add("ratio in (1, 1 + 2^-40] capped")
        e |= em_clamp_edges("biased", biased, "0", "1")
        if bits(bp) == SIGN and bits(want) == SIGN:
            e.add("biased -0.0 kept (base_probability -0.0)")
        if biased == math.inf:
            e.add("biased overflows to +inf: 1")
        if biased == -math.inf:
            e.add("biased overflows to -inf: +0.0")
    e.discard("")
    return e


def check_emotion(root, rows, notes):
    """Every emotion row re-derived bit for bit (class C too: Affect::angle at 0 ulp against MPFR's atan2; zeros' signs
    included, any NaN for any NaN), the ADR 0002 row 16 notes placed exactly (no row 8: emotion has no usize), the
    `bhava: <call>; ` notes on their fns, every other note a description of its call, and the grid's coverage. Returns
    (fails, the source read and the edges reached: a description)."""
    from urllib.parse import unquote_to_bytes
    fails = []
    try:
        pub, lits, fields, be, rs, table = emotion_from_source(root)
    except AssertionError as exc:
        return [f"emotion.rs (or error.rs / math.rs) differs from the transcription: {exc}"], "-"
    if len(lits["canonical_affect"]) != 2 * len(EM_ORDER) or len(lits["appraise"]) != len(EM_WEIGHTS) \
            or any(lits[n] for n in EM_SOURCE if n not in ("canonical_affect", "appraise")):
        return [f"emotion.rs's modelled text holds the literals {lits}"], "-"
    ca = [lit_f64(t) for t in lits["canonical_affect"]]
    EM_SRC["canonical"] = {e: (neg(ca[2 * j]) if sv else ca[2 * j], neg(ca[2 * j + 1]) if sa else ca[2 * j + 1])
                           for j, (e, (sv, sa)) in enumerate(EM_SIGNS.items())}
    EM_SRC["weights"] = dict(zip(EM_WEIGHTS, (lit_f64(t) for t in lits["appraise"])))
    EM_SRC["effectiveness"] = table
    if STD[("consts", "SQRT_2")] != irt_sqrt(2.0):
        fails.append("STD's SQRT_2 is not the correctly rounded √2")
    if set(pub) != EM_PUB:
        fails.append(f"emotion.rs's pub fns {sorted(pub)} differ from the modelled {sorted(EM_PUB)}")
    if list(be) != list(EM_ORDER) or set(EM_SIGNS) != set(be):
        fails.append(f"BasicEmotion's variants {be} differ from classify_emotion's array {EM_ORDER}")
    for s, want_names in (("Affect", EM_AFFECT), ("AppraisalDimensions", EM_DIMS)):
        if sorted(n for n, _t in fields[s]) != sorted(want_names) or any(t != "f64" for _n, t in fields[s]):
            return fails + [f"{s}'s fields {fields[s]}: the model takes the f64s {want_names}"], "-"
        STRUCTS[s] = fields[s]
    if [n for n, _t in fields["AppraisalDimensions"]] != list(EM_DIMS):
        fails.append("AppraisalDimensions' declaration order is not appraise's validation order")
    vnames = [n for n, _ in error_variants(root)]
    if IP[2:] not in vnames:
        fails.append(f"{IP[2:]} is no BodhError variant in rust-old/src/error.rs")
    pairs, vertices = em_pairs()
    edges_want = dict(EM_EDGES)
    edges_want["classify_emotion"] = em_classify_edge_names(pairs, vertices)
    bem = UnitEnumRows(EM, "BasicEmotion", be, {}, None)
    rsm = UnitEnumRows(EM, "RegulationStrategy", rs, table, "effectiveness")
    seen = {}                         # fn → its outcomes ("ok", an E: token; "row", "accepted", "refused" for JSON)
    edges = {}                        # fn's short name → the EM_EDGES names reached
    canon_rows, bhava, strategies = [], {}, set()
    nonfinite_json, sequence_json = set(), set()
    reads = mapped = 0
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if "ADR 0002 row 8" in note:
            fails.append(f"line {k}: an ADR 0002 row 8 note, and emotion has no usize: {note[:50]!r}")
        if fn in EM_FNS:
            want_cls = EM_FNS[fn][0]
        elif fn in EM_JSON or fn in bem.kind or fn in rsm.kind or fn == EM_CANON:
            want_cls = "A"
        else:
            fails.append(f"line {k}: {fn} is not an emotion fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        call = note
        if note.startswith("bhava: ") and "; " in note:
            shape, call = note[len("bhava: "):].split("; ", 1)
            if EM_BHAVA.get(shape) != fn:
                fails.append(f"line {k}: the note's bhava call {shape!r} does not reach {fn}")
            bhava[shape] = bhava.get(shape, 0) + 1
            if not all(isinstance(x, float) and f_cmp(f_abs(x), "<=", 1.0) for x in ins if not isinstance(x, str)):
                fails.append(f"line {k}: a bhava row ({shape}) with an input outside [-1, 1]: {ins}")
        if not (call.startswith(fn + "(") or note.startswith("ADR 0002 row 16: ")):
            fails.append(f"line {k}: the note {note[:50]!r} is not a description of the {fn} call")
        seen.setdefault(fn, set())
        if fn in bem.kind or fn in rsm.kind:
            if len(outs) != 1:
                fails.append(f"line {k}: {fn} has {len(outs)} outputs")
                continue
            seen[fn].add("row")
            fails += (bem if fn in bem.kind else rsm).check(k, fn, ins, outs, note)
            continue
        struct, _, method = fn[len(EM):].rpartition("::")
        if method == "from_json":
            if len(ins) != 1 or not isinstance(ins[0], str) or not ins[0].startswith("s:"):
                fails.append(f"line {k}: from_json takes one s: document, the row gives {ins}")
                continue
            doc = unquote_to_bytes(ins[0][2:])
            want = serde_read(struct, doc)
            reads += 1
            if len(want) != len(outs) or not all(dc_same(a, b) for a, b in zip(want, outs)):
                fails.append(f"line {k}: {fn}({doc[:60]!r}) recorded {outs}, model 2 reads {want}")
            if want == ["E:Deserialize"]:
                seen[fn].add("refused")
                bayan = None
            else:
                seen[fn].add("accepted")
                if doc.lstrip(JSON_WS)[:1] == b"[":
                    sequence_json.add(struct)
                bayan = bayan_refusal(doc)
            if (bayan is not None) != note.startswith("ADR 0002 row 16"):
                fails.append(f"line {k}: {fn}({doc[:60]!r}): bayan's refusal {bayan!r}, the note {note[:40]!r}")
            mapped += bayan is not None
            continue
        if note.startswith("ADR"):
            fails.append(f"line {k}: an ADR 0002 note on {fn}: {note[:40]!r}")
        if method == "to_json":
            seen[fn].add("ok")
            fails += struct_json_fails(k, fields[struct], ins, outs)
            if any(isinstance(x, float) and not is_finite_b(bits(x)) for x in ins):
                nonfinite_json.add(struct)
            continue
        args, why = em_args(fn, ins, fields, be, rs)
        if args is None:
            fails.append(f"line {k}: {fn}: the inputs {ins[:8]} are not its shape: {why}")
            continue
        if fn == EM_CANON:
            canon_rows.append(args[0])
            seen[fn].add("ok")
            cv, cav = EM_SRC["canonical"][args[0]]
            want = [dict(zip(EM_AFFECT, (cv, cav)))[n] for n, _t in fields["Affect"]]
            if not same_tokens(want, outs):
                fails.append(f"line {k}: {args[0]}: {outs}, rust-old/src's arm gives {want}")
            continue
        row = ByRow()
        try:
            want = EM_FNS[fn][2](*args, row)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        except AssertionError as exc:
            fails.append(f"line {k}: {fn}{tuple(ins[:8])}: {exc}")
            continue
        if outcome == "ok" and fn in EM_AFFECT_OUT:
            got = [dict(zip(EM_AFFECT, want))[n] for n, _t in fields["Affect"]]     # the fields, in declaration order
        else:
            got = [want]
        if fn == EM + "regulate" and outcome == "ok":
            strategies.add(args[2])
        if len(got) != len(outs) or not all(dc_same(a, b) for a, b in zip(got, outs)):
            tok = lambda x: f"f:{bits(x):016x} ({x!r})" if isinstance(x, float) else repr(x)    # noqa: E731
            fails.append(f"line {k}: {fn}{tuple(ins)} = {[tok(x) for x in outs]}, the model gives "
                         f"{[tok(x) for x in got]}")
        seen[fn].add(outcome)
        name = fn[len(EM):]
        edges.setdefault(name, set()).update(em_edges(name, args, outcome, want, row, pairs))
    # Coverage: every fn, each outcome it can have, the edges, the structs' JSON and the enums' rows.
    for fn in list(EM_FNS) + list(EM_JSON) + list(bem.kind) + list(rsm.kind) + [EM_CANON]:
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn, (_c, _s, _m, errs) in EM_FNS.items():
        missing = ({"ok"} | errs) - seen.get(fn, set())
        extra = seen.get(fn, set()) - ({"ok"} | errs)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    if sorted(canon_rows) != sorted(be):
        fails.append(f"coverage: canonical_affect's rows cover {canon_rows}, not each of {be} once")
    if strategies != set(rs):
        fails.append(f"coverage: regulate is Ok under {sorted(strategies)}, not every one of {rs}")
    for shape in EM_BHAVA:
        if shape not in bhava:
            fails.append(f"coverage: no `bhava: {shape}` row")
    gap_names = {name: [w for w, _a, _o in items] for name, items in EM_GAPS.items()}
    for name, items in EM_GAPS.items():
        for what, args, outs in items:
            row = ByRow()
            try:
                got, oc = EM_FNS[EM + name][2](*args, row), "ok"
            except Refusal as r:
                got = oc = str(r)
            reached = em_edges(name, list(args), oc, got, row, pairs)
            if what not in edges_want.get(name, ()) or what not in reached or not same_tokens(
                    outs, got if isinstance(got, list) else [got]):
                fails.append(f"EM_GAPS' {name}: {what}: the witness {args} gives {got}, reaching {sorted(reached)}")
    for name, whats in edges_want.items():
        for what in whats:
            if what not in edges.get(name, set()) and what not in gap_names.get(name, ()):
                fails.append(f"coverage: no {name} row with {what}")
    for s in ("Affect", "AppraisalDimensions"):
        if s not in nonfinite_json:
            fails.append(f"coverage: no {s}::to_json row with a non-finite field (written null)")
        for what in ("accepted", "refused"):
            if what not in seen.get(EM + f"{s}::from_json", set()):
                fails.append(f"coverage: {s}::from_json has no {what} row")
        if s not in sequence_json:
            fails.append(f"coverage: {s}::from_json accepts no sequence form")
    fails += bem.coverage() + rsm.coverage()
    total = sum(len(w) for w in edges_want.values())
    reached = sum(len(set(w) & edges.get(n, set())) for n, w in edges_want.items())
    gaps = [f"{n}: {w}" for n, ws in gap_names.items() for w in ws if w not in edges.get(n, set())]
    read = (f"every fn's text, error.rs's validators and math.rs's sqrt and atan2(y, x) shims, Affect's and "
            f"AppraisalDimensions' fields, BasicEmotion's {len(be)} variants and canonical positions "
            f"({', '.join(f'{e} ({v!r}, {a!r})' for e, (v, a) in EM_SRC['canonical'].items())}), RegulationStrategy's "
            f"{len(rs)} variants and table, appraise's `{'`, `'.join(lits['appraise'])}` read independently; "
            f"{len(pairs)} adjacent pairs and {len(vertices)} vertices of the canonical Voronoi diagram; {reached} of "
            f"{total} branch points and check-order cases reached"
            + (f", {len(gaps)} known gaps not yet ({'; '.join(gaps)})" if gaps else "")
            + f"; {', '.join(f'{n} bhava {s}' for s, n in bhava.items())}; {reads + bem.reads + rsm.reads} documents "
              f"re-read by model 2, {mapped + bem.mapped + rsm.mapped} of them bayan's whole-document refusals")
    return fails, read



# stress.rs, one fn each: comparisons by f_cmp on the bit patterns, every `+ − × ÷` exact and rounded once (no fused
# multiply-add), Rust's unary `-x` a sign flip (neg) that binds tighter than `*`, so `-effective_rate * duration` is
# `(-effective_rate) * duration`; `math::exp` MPFR's correctly rounded exp of its binary64 argument (ADR 0003);
# `math::powi(x, 2)` the correctly rounded x², which is x · x rounded once (ieee_mul), and each row's square is also
# checked against MPFR's pow(x, 2). `f64::clamp` is rust_clamp_b (two comparisons: NaN passes, −0.0 stays against a 0.0
# bound), `f64::max` rust_maxmin_safe (a NaN operand is ignored; ±0 ties give the second operand), the range check
# `!(0.0..=1.0).contains(&c)` is `!(0.0 <= c && c <= 1.0)` by f_cmp (−0.0 inside). stress_from_source matches each fn's
# whole text, signature to closing brace, token for token against rust-old/src (strings blank), error.rs's validators,
# `invalid`, `not_finite` and `finite_result` and math.rs's exp and powi shims likewise, and reads there, as LITERAL
# placeholders, every float literal the arithmetic uses: stress_intensity's five `match primary` threat levels (each arm
# named, so the table is the source's), its divisor and its `1.0`, coping_effectiveness' nine fit literals, and
# stress_performance's and burnout_risk's `1.0`; CopingStrategy's `average_effectiveness` table and both enums'
# variants by unit_enum_from_source, SecondaryAppraisal's fields by struct_fields. Each fn's validator calls, in order,
# are parsed from the transcription (ST_CHECKS), so the model's check order is the text's; every refusal is
# InvalidParameter, so no row can tell two check orders apart, and the check-order edges only make the grid reach them.
# Facts of 1.1.0's text the model keeps (asserted on every row, each a reason a branch is absent from ST_EDGES):
# stress_intensity's inputs are finite after its checks, so the clamps give [0, 1] and nothing is NaN;
# coping_effectiveness' `(peak * fit).clamp(0.0, 1.0)` never moves a value (every product lies in [0.09, 0.8] for c in
# [0, 1]); resource_depletion's finite_result never fires (initial_resources is finite and positive and exp of a
# non-positive, non-NaN argument lies in [0, 1], so the product lies in [0, initial_resources]: no ComputationError row
# can exist); burnout_risk's exposure is never NaN (a finite non-negative product, at worst +inf, over a finite positive
# resilience), its `.clamp(0.0, 1.0)` never moves a value (1.0 - [0, 1] lies in [0, 1]), and its `max(0.0)` on a −0.0
# intensity gives +0.0 whichever zero f64::max returns (±0 × duration ÷ resilience is ±0, and exp(∓0) = 1);
# stress_performance has no finite_result, so a negative peak times a -inf factor is Ok(+inf), and `perf.max(0.0)` maps
# a NaN perf (±0.0 × -inf) to +0.0 and a −0.0 perf to +0.0 (f64::max leaves the ±0 tie open; the second operand, as
# everywhere in this file, and IEEE 754-2019's maximumNumber agree).
ST = "stress::"
ST_SRC = {}             # filled by check_stress: "threat" {variant: level}, "effectiveness" {variant: value}, ST_LITS'
ST_SECONDARY = ("perceived_control", "coping_resources", "self_efficacy")  # stress_intensity's validation order
ST_THREAT_ARMS = ("Irrelevant", "BenignPositive", "Challenge", "Threat", "HarmLoss")   # `match primary`, in text order
ST_COPING_ARMS = ("ProblemFocused", "EmotionFocused", "SocialSupport", "Avoidance")    # `match strategy`, in text order
ST_SOURCE = {  # fn: its whole text as 1.1.0 writes it (strings blank)
    "stress_intensity": """pub fn stress_intensity(primary: PrimaryAppraisal, secondary: &SecondaryAppraisal)
            -> Result<f64> {
        validate_finite(secondary.perceived_control, "")?;
        validate_finite(secondary.coping_resources, "")?;
        validate_finite(secondary.self_efficacy, "")?;
        let threat_level = match primary {""" + "".join(f"PrimaryAppraisal::{v} => LITERAL," for v in ST_THREAT_ARMS)
                        + """};
        let coping = (secondary.perceived_control.clamp(0.0, 1.0) + secondary.coping_resources.clamp(0.0, 1.0)
            + secondary.self_efficacy.clamp(0.0, 1.0)) / LITERAL;
        Ok(threat_level * (LITERAL - coping)) }""",
    "coping_effectiveness": """pub fn coping_effectiveness(strategy: CopingStrategy, controllability: f64)
            -> Result<f64> {
        validate_finite(controllability, "")?;
        if !(0.0..=1.0).contains(&controllability) { return Err(BodhError::InvalidParameter("".into(),)); }
        let fit_peak = CopingStrategy::ProblemFocused.average_effectiveness();
        let (peak, fit) = match strategy {
            CopingStrategy::ProblemFocused => (fit_peak, LITERAL + LITERAL * controllability),
            CopingStrategy::EmotionFocused => (fit_peak, LITERAL + LITERAL * (LITERAL - controllability)),
            CopingStrategy::SocialSupport => (strategy.average_effectiveness(), LITERAL),
            CopingStrategy::Avoidance => (strategy.average_effectiveness(),
                LITERAL + LITERAL * (LITERAL - controllability),), };
        Ok((peak * fit).clamp(0.0, 1.0)) }""",
    "resource_depletion": """pub fn resource_depletion(initial_resources: f64, stress_level: f64, duration: f64,
            depletion_rate: f64,) -> Result<f64> {
        validate_positive(initial_resources, "")?;
        validate_finite(stress_level, "")?;
        crate::error::validate_non_negative(duration, "")?;
        validate_positive(depletion_rate, "")?;
        let effective_rate = depletion_rate * stress_level.clamp(0.0, 1.0);
        crate::error::finite_result(initial_resources * math::exp(-effective_rate * duration), "",) }""",
    "stress_performance": """pub fn stress_performance(stress: f64, optimal_stress: f64, spread: f64,
            peak_performance: f64,) -> Result<f64> {
        validate_finite(stress, "")?;
        validate_finite(optimal_stress, "")?;
        validate_positive(spread, "")?;
        validate_finite(peak_performance, "")?;
        let deviation = stress - optimal_stress;
        let perf = peak_performance * (LITERAL - math::powi(deviation / spread, 2));
        Ok(perf.max(0.0)) }""",
    "burnout_risk": """pub fn burnout_risk(stress_intensity: f64, duration: f64, resilience: f64) -> Result<f64> {
        validate_finite(stress_intensity, "")?;
        crate::error::validate_non_negative(duration, "")?;
        validate_positive(resilience, "")?;
        let exposure = stress_intensity.max(0.0) * duration / resilience;
        Ok((LITERAL - math::exp(-exposure)).clamp(0.0, 1.0)) }""",
}
ST_LITS = {  # fn: the names of its LITERAL placeholders, in text order
    "stress_intensity": tuple(f"threat {v}" for v in ST_THREAT_ARMS) + ("coping_divisor", "si_one"),
    "coping_effectiveness": ("pf_base", "pf_slope", "ef_base", "ef_slope", "ef_one", "ss_fit", "av_base", "av_slope",
                             "av_one"),
    "resource_depletion": (), "stress_performance": ("sp_one",), "burnout_risk": ("br_one",),
}
ST_USE = ("use crate::math; use serde::{Deserialize, Serialize}; "
          "use crate::error::{BodhError, Result, validate_finite, validate_positive};")
ST_ERROR_SOURCE = dict(EM_ERROR_SOURCE, **{  # error.rs's fns stress calls, from `fn` to the closing brace
    "validate_non_negative": """fn validate_non_negative(value: f64, name: &str) -> Result<()> {
        validate_finite(value, name)?;
        if value >= 0.0 { Ok(()) } else { Err(invalid(name, "", value)) } }""",
    "not_finite": """fn not_finite(name: &str, value: f64) -> BodhError {
        BodhError::ComputationError(format!("")) }""",
    "finite_result": """fn finite_result(value: f64, name: &str) -> Result<f64> {
        if value.is_finite() { Ok(value) } else { Err(not_finite(name, value)) } }""",
})
ST_MATH_SOURCE = (  # math.rs's shims stress calls: exp's invocation, the macro's fn and its 1-arg arm; powi
    "std_or_libm!( exp(x) => exp / exp );",
    """pub(crate) fn $name($($arg: f64),+) -> f64 { #[cfg(feature = "")] { std_or_libm!(@std $method $($arg),+) }
        #[cfg(not(feature = ""))] { libm::$libm($($arg),+) } }""",
    "(@std $method:ident $x:ident) => { $x.$method() };",
    """pub(crate) fn powi(x: f64, n: i32) -> f64 { #[cfg(feature = "")] { x.powi(n) }
        #[cfg(not(feature = ""))] { libm::pow(x, f64::from(n)) } }""",
)
ST_PUB = {"stress_intensity", "CopingStrategy::average_effectiveness", "coping_effectiveness", "resource_depletion",
          "stress_performance", "burnout_risk"}
ST_VALIDATORS = {"validate_finite": "finite", "validate_positive": "positive", "validate_non_negative": "non-negative"}
ST_CHECKS = {}          # fn: [(argument, "finite" | "positive" | "non-negative")], parsed from its ST_SOURCE text


def st_checks(text):
    """The validator calls of a transcription, in text order: `<validator>(<arg>, "")?;`, the argument the last
    identifier before the comma (`secondary.perceived_control` → perceived_control)."""
    toks, out = lex(text), []
    for i in range(len(toks) - 1):
        if toks[i][0] == "id" and toks[i][1] in ST_VALIDATORS and toks[i + 1] == ("p", "("):
            j = next(m for m in range(i + 2, len(toks)) if toks[m] == ("p", ","))
            assert toks[j - 1][0] == "id" and toks[j + 1:j + 5] == [("str", ""), ("p", ")"), ("p", "?"), ("p", ";")], \
                toks[i:j + 5]
            out.append((toks[j - 1][1], ST_VALIDATORS[toks[i][1]]))
    return out


def stress_from_source(root):
    """From rust-old/src/stress.rs's library code, with lex: the `use` lines that open it (ST_USE); its items, which
    must be the struct SecondaryAppraisal, the enums PrimaryAppraisal and CopingStrategy, one `impl CopingStrategy`, no
    const or static, and the fns of ST_SOURCE plus average_effectiveness; each ST_SOURCE fn found once and equal token
    for token to its text, LITERAL matching one float literal, read there; SecondaryAppraisal's fields (struct_fields),
    PrimaryAppraisal's variants (no table) and CopingStrategy's variants and `average_effectiveness` table
    (unit_enum_from_source). Also error.rs's validators and finite_result and math.rs's exp and powi shims, token for
    token. Returns (the pub fns, {ST_LITS name: the literal's text}, the fields, PrimaryAppraisal's variants,
    CopingStrategy's variants, its table)."""
    toks = library_tokens(root, "stress")
    want = lex(ST_USE)
    assert toks[:len(want)] == want, f"the use lines: {' '.join(v for _k, v in toks[:len(want)])}"
    for item in ("const", "static", "trait", "macro_rules", "type", "mod", "unsafe"):
        assert ("id", item) not in toks, f"a `{item}` in stress.rs"
    after = lambda kw: [toks[i + 1][1] for i in range(len(toks) - 1) if toks[i] == ("id", kw)]     # noqa: E731
    assert after("struct") == ["SecondaryAppraisal"], f"the structs {after('struct')}"
    assert after("enum") == ["PrimaryAppraisal", "CopingStrategy"], f"the enums {after('enum')}"
    assert after("impl") == ["CopingStrategy"], f"the impl blocks {after('impl')}"
    assert sorted(after("fn")) == sorted(list(ST_SOURCE) + ["average_effectiveness"]), f"the fns {after('fn')}"
    pub, lits = pub_fns(toks), {}
    for name, text in ST_SOURCE.items():
        _b, e = fn_body(toks, name)
        k = next(i for i in range(len(toks) - 1) if toks[i] == ("id", "fn") and toks[i + 1] == ("id", name))
        k -= toks[k - 1] == ("id", "pub")
        texts = em_match_text(toks, k, e, text, name)
        assert len(texts) == len(ST_LITS[name]), f"{name}: {len(texts)} literals"
        lits.update(zip(ST_LITS[name], texts))
        ST_CHECKS[name] = st_checks(text)
    etoks = library_tokens(root, "error")
    for name, text in ST_ERROR_SOURCE.items():
        _b, e = fn_body(etoks, name)
        k = next(i for i in range(len(etoks) - 1) if etoks[i] == ("id", "fn") and etoks[i + 1] == ("id", name))
        assert not em_match_text(etoks, k, e, text, f"error.rs's {name}")
    mtoks = library_tokens(root, "math")
    for text in ST_MATH_SOURCE:
        pat = lex(text)
        hits = [i for i in range(len(mtoks) - len(pat) + 1) if mtoks[i:i + len(pat)] == pat]
        assert len(hits) == 1, f"math.rs: `{text}` found {len(hits)} times"
    fields = struct_fields(toks, "SecondaryAppraisal")
    pa, _none = unit_enum_from_source(root, "stress", "PrimaryAppraisal", None)
    cs, table = unit_enum_from_source(root, "stress", "CopingStrategy", "average_effectiveness")
    return pub, lits, fields, pa, cs, table


def st_validate(fn, vals, row):
    """The fn's validator calls in the text's order (ST_CHECKS): validate_finite; validate_positive (finite, then
    `value > 0.0`); validate_non_negative (finite, then `value >= 0.0`, so −0.0 passes). `row.step` names the check."""
    for name, kind in ST_CHECKS[fn]:
        x = vals[name]
        row.check(name + " finite", v_finite, x)
        if kind == "positive":
            row.step = name + " positive"
            if not f_cmp(x, ">", 0.0):
                raise Refusal(IP)
        elif kind == "non-negative":
            row.step = name + " non-negative"
            if not f_cmp(x, ">=", 0.0):
                raise Refusal(IP)


def st_stress_intensity(primary, pc, cr, se, row):
    """The three validate_finite, the threat level of the `match primary`, `coping = (pc.clamp(0.0, 1.0) +
    cr.clamp(0.0, 1.0) + se.clamp(0.0, 1.0)) / 3.0` (left to right), then `threat_level * (1.0 - coping)`."""
    st_validate("stress_intensity", dict(zip(ST_SECONDARY, (pc, cr, se))), row)
    row.step = "ok"
    L = ST_SRC
    threat = L["threat"][primary]
    cl = [rust_clamp_b(x, 0.0, 1.0) for x in (pc, cr, se)]
    total = ieee_add(ieee_add(cl[0], cl[1], F64), cl[2], F64)
    coping = ieee_div(total, L["coping_divisor"])
    keep = ieee_sub(L["si_one"], coping)
    row.info.update(clamped=cl, total=total, coping=coping, keep=keep, threat=threat)
    return ieee_mul(threat, keep)


def st_coping_effectiveness(strategy, c, row):
    """validate_finite(c), `!(0.0..=1.0).contains(&c)` refused, then each arm's (peak, fit), fit_peak the
    ProblemFocused table value, and `(peak * fit).clamp(0.0, 1.0)`."""
    st_validate("coping_effectiveness", {"controllability": c}, row)
    row.step = "controllability range"
    if not (f_cmp(0.0, "<=", c) and f_cmp(c, "<=", 1.0)):
        raise Refusal(IP)
    row.step = "ok"
    L, eff = ST_SRC, ST_SRC["effectiveness"]
    fit_peak = eff["ProblemFocused"]
    if strategy == "ProblemFocused":
        peak, fit = fit_peak, ieee_add(L["pf_base"], ieee_mul(L["pf_slope"], c), F64)
    elif strategy == "EmotionFocused":
        peak, fit = fit_peak, ieee_add(L["ef_base"], ieee_mul(L["ef_slope"], ieee_sub(L["ef_one"], c)), F64)
    elif strategy == "SocialSupport":
        peak, fit = eff[strategy], L["ss_fit"]
    elif strategy == "Avoidance":
        peak, fit = eff[strategy], ieee_add(L["av_base"], ieee_mul(L["av_slope"], ieee_sub(L["av_one"], c)), F64)
    else:
        raise AssertionError(f"no arm for {strategy}")
    prod = ieee_mul(peak, fit)
    row.info.update(peak=peak, fit=fit, prod=prod)
    out = rust_clamp_b(prod, 0.0, 1.0)
    if bits(out) != bits(prod):
        raise AssertionError(f"coping_effectiveness' clamp moved {prod!r} (c in [0, 1] keeps peak · fit inside)")
    return out


def st_resource_depletion(init, s, d, r, row):
    """validate_positive(initial_resources), validate_finite(stress_level), validate_non_negative(duration),
    validate_positive(depletion_rate); `effective_rate = depletion_rate * stress_level.clamp(0.0, 1.0)`, then
    finite_result(`initial_resources * math::exp((-effective_rate) * duration)`)."""
    st_validate("resource_depletion", {"initial_resources": init, "stress_level": s, "duration": d,
                                       "depletion_rate": r}, row)
    row.step = "ok"
    sc = rust_clamp_b(s, 0.0, 1.0)
    rate = ieee_mul(r, sc)
    arg = ieee_mul(neg(rate), d)
    ex = exp(arg)
    rem = ieee_mul(init, ex)
    row.info.update(sc=sc, rate=rate, arg=arg, ex=ex, rem=rem)
    if arg != arg or f_cmp(arg, ">", 0.0) or not (f_cmp(0.0, "<=", rem) and f_cmp(rem, "<=", init)):
        raise AssertionError(f"resource_depletion: the exponent {arg!r} or the remainder {rem!r} left its range")
    return finite_result(rem)


def st_stress_performance(s, o, sp, pk, row):
    """validate_finite(stress), validate_finite(optimal_stress), validate_positive(spread),
    validate_finite(peak_performance); `deviation = stress - optimal_stress`, `perf = peak * (1.0 - powi(deviation /
    spread, 2))`, `perf.max(0.0)`."""
    st_validate("stress_performance", {"stress": s, "optimal_stress": o, "spread": sp, "peak_performance": pk}, row)
    row.step = "ok"
    dev = ieee_sub(s, o)
    q = ieee_div(dev, sp)
    sq = ieee_mul(q, q)
    if not same(sq, mpfr_ref.cr2("powf", q, 2.0)):
        raise AssertionError(f"powi({q!r}, 2): x · x {sq!r} is not MPFR's pow(x, 2)")
    factor = ieee_sub(ST_SRC["sp_one"], sq)
    perf = ieee_mul(pk, factor)
    row.info.update(dev=dev, q=q, sq=sq, factor=factor, perf=perf)
    return rust_maxmin_safe(True, perf, 0.0)


def st_burnout_risk(si, d, res, row):
    """validate_finite(stress_intensity), validate_non_negative(duration), validate_positive(resilience);
    `exposure = stress_intensity.max(0.0) * duration / resilience` (left to right), then 1.1.0's
    `(1.0 - math::exp(-exposure)).clamp(0.0, 1.0)` with the difference rounded once (ADR 0002 row 23)."""
    st_validate("burnout_risk", {"stress_intensity": si, "duration": d, "resilience": res}, row)
    row.step = "ok"
    floor = rust_maxmin_safe(True, si, 0.0)
    num = ieee_mul(floor, d)
    exposure = ieee_div(num, res)
    ex = exp(neg(exposure))
    risk = one_minus_exp(neg(exposure))
    row.info.update(floor=floor, num=num, exposure=exposure, ex=ex, risk=risk)
    out = rust_clamp_b(risk, 0.0, 1.0)
    if exposure != exposure or bits(out) != bits(risk):
        raise AssertionError(f"burnout_risk: exposure {exposure!r}, the clamp moved {risk!r}")
    return out


ST_FNS = {  # fn: (class, input shape, model, the error variants it can return); shapes: f an f64, p a PrimaryAppraisal,
    # S SecondaryAppraisal's three fields, c a CopingStrategy. resource_depletion's finite_result cannot fire.
    ST + "stress_intensity": ("B", "pS", st_stress_intensity, {IP}),
    ST + "coping_effectiveness": ("B", "cf", st_coping_effectiveness, {IP}),
    ST + "resource_depletion": ("C", "ffff", st_resource_depletion, {IP}),
    ST + "stress_performance": ("B", "ffff", st_stress_performance, {IP}),
    ST + "burnout_risk": ("C", "fff", st_burnout_risk, {IP}),
}
ST_JSON = {ST + "SecondaryAppraisal::to_json": "A", ST + "SecondaryAppraisal::from_json": "A"}
ST_ARGS = {  # fn: its arguments' names in the row's order (stress_intensity's secondary in ST_SECONDARY's order)
    "stress_intensity": ("primary",) + ST_SECONDARY, "coping_effectiveness": ("strategy", "controllability"),
    "resource_depletion": ("initial_resources", "stress_level", "duration", "depletion_rate"),
    "stress_performance": ("stress", "optimal_stress", "spread", "peak_performance"),
    "burnout_risk": ("stress_intensity", "duration", "resilience"),
}


def st_bad(kind, x):
    """Whether validator `kind` refuses x."""
    return not is_finite_b(bits(x)) or kind == "positive" and not f_cmp(x, ">", 0.0) \
        or kind == "non-negative" and not f_cmp(x, ">=", 0.0)


def st_check_names(name):
    """The refusal and check-order names of a fn's validator calls (ST_CHECKS)."""
    out, checks = [], ST_CHECKS[name]
    for i, (x, kind) in enumerate(checks):
        out += [f"{x} {k} refused" for k in EM_KINDS]
        if kind == "positive":
            out += [f"{x} +0.0 refused", f"{x} -0.0 refused", f"{x} < 0 refused", f"{x} the least subnormal accepted"]
        elif kind == "non-negative":
            out += [f"{x} < 0 refused", f"{x} the greatest negative subnormal refused", f"{x} -0.0 accepted"]
        if i + 1 < len(checks):
            out.append(f"a {x} refusal with a later invalid argument")
    return out


def st_check_edges(name, vals, outcome, row):
    """The st_check_names one row reaches."""
    e, checks = set(), ST_CHECKS[name]
    if outcome == "ok":
        for x, kind in checks:
            if kind == "positive" and bits(vals[x]) == 1:
                e.add(f"{x} the least subnormal accepted")
            if kind == "non-negative" and bits(vals[x]) == SIGN:
                e.add(f"{x} -0.0 accepted")
        return e
    x, what = row.step.rsplit(" ", 1)
    if x not in vals or what not in ("finite", "positive", "non-negative"):
        return e
    v = vals[x]
    if what == "finite":
        e.add(f"{x} {em_field_kind(v)} refused")
    elif what == "positive":
        e.add({0: f"{x} +0.0 refused", SIGN: f"{x} -0.0 refused"}.get(bits(v), f"{x} < 0 refused"))
    else:
        e.add(f"{x} < 0 refused")
        if bits(v) == SIGN | 1:
            e.add(f"{x} the greatest negative subnormal refused")
    at = [n for n, _k in checks].index(x)
    if any(st_bad(kind, vals[n]) for n, kind in checks[at + 1:]):
        e.add(f"a {x} refusal with a later invalid argument")
    return e


ST_TINY = Fraction(1, 1 << 40)
ST_EDGES = {  # fn: the branch points and check-order cases the rows must reach (st_edges' names); stress_intensity's
    # `Ok under <variant>` names and the crossover's are added by check_stress from the source read
    "stress_intensity": [n for f in ST_SECONDARY for n in em_clamp_names(f, "0", "1")]
                        + [f"{f} -0.0 kept" for f in ST_SECONDARY]
                        + ["coping 1 under a nonzero threat: +0.0", "coping 0: the threat level",
                           "all fields -0.0: coping -0.0, the threat level",
                           "a field above 1 clamped beside one below 1 (no cancelling)",
                           "a zero threat level: +0.0 with coping < 1",
                           "coping inexact (the clamped sum ÷ the divisor rounds)",
                           "the order matters: (pc + cr) + se differs from pc + (cr + se)",
                           "the order matters: ÷ 3.0 differs from × (1.0 / 3.0)",
                           "the known value 0.49 at (Threat, 0.3, 0.3, 0.3)",
                           "the regression (HarmLoss, 3, 0, 0): within 1e-12 of 2/3, not +0.0"],
    "coping_effectiveness": ["controllability > 1 refused", "controllability < 0 refused",
                             "controllability one ulp above 1 refused",
                             "controllability the greatest negative subnormal refused",
                             "controllability ±f64::MAX refused",
                             "controllability -0.0 accepted", "controllability +0.0 accepted",
                             "controllability 1 accepted", "controllability one ulp below 1 accepted",
                             "controllability the least subnormal accepted"]
                            + [f"{v} at controllability {c}" for v in ST_COPING_ARMS for c in ("0", "1")]
                            + [f"{v}: 0 < c < 1" for v in ST_COPING_ARMS]
                            + ["a refusal under every strategy",
                               "the order matters: EmotionFocused's fit differs from ef_base + ef_slope·ef_one - "
                               "ef_slope·c",
                               "the order matters: Avoidance's fit differs from av_base + av_slope·av_one - "
                               "av_slope·c"],
    "resource_depletion": em_clamp_names("stress_level", "0", "1")
                          + ["stress_level -0.0 kept", "stress_level clamped to 0: initial_resources exactly",
                             "duration 0: initial_resources exactly", "duration -0.0: initial_resources exactly",
                             "a nonzero exponent whose exp rounds to 1: initial_resources", "0 < exp < 1 (normal)",
                             "exp underflows to a subnormal", "exp underflows to +0.0: remaining +0.0",
                             "the exponent overflows to -inf: remaining +0.0",
                             "effective_rate underflows to +0.0 (a nonzero rate and stress_level)",
                             "the exponent underflows to -0.0 (a nonzero rate and duration): initial_resources",
                             "remaining underflows to a subnormal", "remaining underflows to +0.0 with exp > 0",
                             "initial_resources f64::MAX: remaining finite",
                             "the known value e^-1 at (1, 1, 1, 1)",
                             "the order matters: (rate × stress_level) × duration differs from rate × (stress_level × "
                             "duration)"],
    "stress_performance": ["deviation ±0: perf the peak", "a -0.0 deviation (squared +0.0)",
                           "perf > 0 kept", "perf in (0, 2^-40] kept", "perf < 0 floored to +0.0",
                           "perf in [-2^-40, 0) floored", "perf +0.0 kept (deviation = ±spread)",
                           "a +0.0 peak: +0.0", "perf -0.0 floored to +0.0 (a -0.0 peak)",
                           "perf -0.0 floored to +0.0 (a negative peak, deviation = ±spread)",
                           "perf -0.0 floored to +0.0 (a +0.0 peak beyond the spread)",
                           "perf NaN floored to +0.0 (a ±0.0 peak × -inf)",
                           "perf -inf floored (a positive peak, the square overflows)",
                           "perf +inf kept (a negative peak, the square overflows)",
                           "a negative peak within the spread: floored",
                           "a negative peak beyond the spread: perf > 0 kept",
                           "the deviation of finite inputs overflows", "deviation / spread overflows (a tiny spread)",
                           "the square of a finite ratio overflows",
                           "a nonzero ratio whose square underflows: the peak",
                           "the square underflows to a subnormal",
                           "a nonzero normal square that 1.0 - sq absorbs: the peak",
                           "the known value 0.84 at (0.3, 0.5, 0.5, 1)",
                           "the order matters: (deviation / spread)² differs from deviation² / spread²"],
    "burnout_risk": ["a negative intensity floored by max(0.0): +0.0", "a -0.0 intensity: +0.0",
                     "intensity +0.0: +0.0", "duration 0 with a positive intensity: +0.0",
                     "duration -0.0 with a positive intensity (exposure -0.0): +0.0",
                     "a nonzero exposure whose exp rounds to 1: the exposure itself", "0 < risk < 1",
                     "risk in (0, 2^-40]", "cancellation: 1.0 - exp differs from -expm1, by more than 2^20 ulp",
                     "risk rounds to 1 (0 < exp <= 2^-54)", "exp underflows to a subnormal: 1",
                     "exp underflows to +0.0: 1", "exposure overflows to +inf (intensity × duration): 1",
                     "exposure overflows to +inf (÷ a small resilience): 1",
                     "exposure underflows to +0.0 (÷ a large resilience): +0.0",
                     "intensity × duration underflows to +0.0: +0.0",
                     "the known value 1 - e^-1 at (1, 1, 1)",
                     "the order matters: (intensity × duration) / resilience differs from intensity × (duration / "
                     "resilience)"],
}
ST_CROSS = ["below the crossover: EmotionFocused > ProblemFocused",
            "above the crossover: ProblemFocused > EmotionFocused", "at the crossover: equal",
            "below the crossover: an f64 tie (rounding)", "above the crossover: an f64 tie (rounding)"]
ST_GAPS = {}  # fn: [(a branch point worth a row that the corpus does not reach yet, a witness: the model's
# arguments, its outputs)]; reported, not failed; check_stress runs each witness through the model. None now:
# the eight it listed are rows of the corpus, and required.


def st_args(fn, ins, fields, pa, cs):
    """(the row's inputs as the model's arguments, None) or (None, why they are not the fn's shape): `f` one f64, `p` an
    `e:PrimaryAppraisal.<V>`, `c` an `e:CopingStrategy.<V>`, `S` SecondaryAppraisal's fields in declaration order (read
    from the source), handed on in ST_SECONDARY's order."""
    args, c = [], 0
    for s in ST_FNS[fn][1]:
        if s == "S":
            decl = [n for n, _t in fields]
            vals = ins[c:c + len(decl)]
            if len(vals) != len(decl) or not all(isinstance(x, float) for x in vals):
                return None, f"not {len(decl)} f64 fields at {c}"
            got = dict(zip(decl, vals))
            args += [got[n] for n in ST_SECONDARY]
            c += len(decl)
        elif s == "f":
            if c >= len(ins) or not isinstance(ins[c], float):
                return None, f"no f64 at {c}"
            args.append(ins[c])
            c += 1
        else:
            enum, names = ("PrimaryAppraisal", pa) if s == "p" else ("CopingStrategy", cs)
            pre = f"e:{enum}."
            if c >= len(ins) or not isinstance(ins[c], str) or not ins[c].startswith(pre) \
                    or ins[c][len(pre):] not in names:
                return None, f"no {enum} variant of rust-old/src at {c}"
            args.append(ins[c][len(pre):])
            c += 1
    return (args, None) if c == len(ins) else (None, "tokens past the last argument")


def st_edges(name, args, outcome, want, row):
    """The ST_EDGES names one row reaches, from the model's trace (`row.step`, `row.info`)."""
    vals = dict(zip(ST_ARGS[name], args))
    e = st_check_edges(name, vals, outcome, row)
    info, MAX = row.info, STD[("f64", "MAX")]
    if name == "coping_effectiveness":
        c = args[1]
        if outcome != "ok":
            if row.step == "controllability range":
                e.add("controllability < 0 refused" if f_cmp(c, "<", 0.0) else "controllability > 1 refused")
                if bits(c) == SIGN | 1:
                    e.add("controllability the greatest negative subnormal refused")
                if bits(c) == bits(1.0) + 1:
                    e.add("controllability one ulp above 1 refused")
                if f_abs(c) == MAX:
                    e.add("controllability ±f64::MAX refused")
            return e
        e.add({0: "controllability +0.0 accepted", SIGN: "controllability -0.0 accepted",
               bits(1.0): "controllability 1 accepted", bits(1.0) - 1: "controllability one ulp below 1 accepted",
               1: "controllability the least subnormal accepted"}.get(bits(c), ""))
        s = args[0]
        for arm, pre in (("EmotionFocused", "ef"), ("Avoidance", "av")):
            if s == arm:
                L = ST_SRC
                flat = ieee_sub(ieee_add(L[pre + "_base"], ieee_mul(L[pre + "_slope"], L[pre + "_one"]), F64),
                                ieee_mul(L[pre + "_slope"], c))
                if bits(ieee_mul(info["peak"], flat)) != bits(want):
                    e.add(f"the order matters: {arm}'s fit differs from {pre}_base + {pre}_slope·{pre}_one - "
                          f"{pre}_slope·c")
        if f_cmp(c, "==", 0.0):
            e.add(f"{s} at controllability 0")
        elif f_cmp(c, "==", 1.0):
            e.add(f"{s} at controllability 1")
        else:
            e.add(f"{s}: 0 < c < 1")
    elif outcome != "ok":
        return e
    elif name == "stress_intensity":
        primary = args[0]
        e.add(f"Ok under {primary}")
        cl, coping, keep, threat = info["clamped"], info["coping"], info["keep"], info["threat"]
        for f, x in zip(ST_SECONDARY, args[1:]):
            e |= em_clamp_edges(f, x, "0", "1")
            if bits(x) == SIGN:
                e.add(f"{f} -0.0 kept")
        if f_cmp(threat, ">", 0.0):
            if bits(keep) == 0:
                e.add("coping 1 under a nonzero threat: +0.0")
            if f_cmp(coping, "==", 0.0) and bits(want) == bits(threat):
                e.add("coping 0: the threat level")
            if any(f_cmp(x, ">", 1.0) for x in args[1:]) and any(f_cmp(x, "<", 1.0) for x in cl):
                e.add("a field above 1 clamped beside one below 1 (no cancelling)")
        elif f_cmp(coping, "<", 1.0) and bits(want) == 0:
            e.add("a zero threat level: +0.0 with coping < 1")
        if bits(coping) == SIGN and bits(want) == bits(threat):
            e.add("all fields -0.0: coping -0.0, the threat level")
        if Fraction(coping) != Fraction(info["total"]) / Fraction(ST_SRC["coping_divisor"]):
            e.add("coping inexact (the clamped sum ÷ the divisor rounds)")
        right = ieee_div(ieee_add(cl[0], ieee_add(cl[1], cl[2], F64), F64), ST_SRC["coping_divisor"])
        if bits(ieee_mul(threat, ieee_sub(ST_SRC["si_one"], right))) != bits(want):
            e.add("the order matters: (pc + cr) + se differs from pc + (cr + se)")
        recip = ieee_mul(info["total"], ieee_div(1.0, ST_SRC["coping_divisor"]))
        if bits(ieee_mul(threat, ieee_sub(ST_SRC["si_one"], recip))) != bits(want):
            e.add("the order matters: ÷ 3.0 differs from × (1.0 / 3.0)")
        if primary == "Threat" and args[1:] == [0.3, 0.3, 0.3]:
            e.add("the known value 0.49 at (Threat, 0.3, 0.3, 0.3)")
        if primary == "HarmLoss" and args[1:] == [3.0, 0.0, 0.0] and abs(Fraction(want) - Fraction(2, 3)) < 1e-12:
            e.add("the regression (HarmLoss, 3, 0, 0): within 1e-12 of 2/3, not +0.0")
        if any(math.isnan(x) for x in (coping, keep, want)):
            raise AssertionError(f"stress_intensity: a NaN from finite fields: {coping!r}, {keep!r}, {want!r}")
    elif name == "resource_depletion":
        init, s, d, r = args
        sc, rate, arg, ex, rem = (info[k] for k in ("sc", "rate", "arg", "ex", "rem"))
        e |= em_clamp_edges("stress_level", s, "0", "1")
        if bits(s) == SIGN:
            e.add("stress_level -0.0 kept")
        if f_cmp(s, "<", 0.0) and bits(rem) == bits(init):
            e.add("stress_level clamped to 0: initial_resources exactly")
        if bits(d) == 0 and bits(rem) == bits(init):
            e.add("duration 0: initial_resources exactly")
        if bits(d) == SIGN and bits(rem) == bits(init):
            e.add("duration -0.0: initial_resources exactly")
        if f_cmp(arg, "<", 0.0) and bits(ex) == bits(1.0):
            e.add("a nonzero exponent whose exp rounds to 1: initial_resources")
        if f_cmp(ex, "<", 1.0) and is_normal_b(bits(ex)):
            e.add("0 < exp < 1 (normal)")
        if em_subnormal(ex):
            e.add("exp underflows to a subnormal")
        if ex == 0.0 and math.isfinite(arg):
            e.add("exp underflows to +0.0: remaining +0.0")
        if arg == -math.inf:
            e.add("the exponent overflows to -inf: remaining +0.0")
        if f_cmp(sc, ">", 0.0) and rate == 0.0:
            e.add("effective_rate underflows to +0.0 (a nonzero rate and stress_level)")
        if f_cmp(rate, ">", 0.0) and f_cmp(d, ">", 0.0) and bits(arg) == SIGN and bits(rem) == bits(init):
            e.add("the exponent underflows to -0.0 (a nonzero rate and duration): initial_resources")
        if em_subnormal(rem):
            e.add("remaining underflows to a subnormal")
        if rem == 0.0 and f_cmp(ex, ">", 0.0):
            e.add("remaining underflows to +0.0 with exp > 0")
        if init == MAX:
            e.add("initial_resources f64::MAX: remaining finite")
        if args == [1.0, 1.0, 1.0, 1.0]:
            e.add("the known value e^-1 at (1, 1, 1, 1)")
        if bits(ieee_mul(init, exp(neg(ieee_mul(r, ieee_mul(sc, d)))))) != bits(want):
            e.add("the order matters: (rate × stress_level) × duration differs from rate × (stress_level × duration)")
    elif name == "stress_performance":
        s, o, sp, pk = args
        dev, q, sq, factor, perf = (info[k] for k in ("dev", "q", "sq", "factor", "perf"))
        if dev == 0.0:
            e.add("deviation ±0: perf the peak" if bits(want) == bits(rust_maxmin_safe(True, pk, 0.0)) else "")
        if bits(dev) == SIGN and bits(sq) == 0:
            e.add("a -0.0 deviation (squared +0.0)")
        if perf != perf:
            e.add("perf NaN floored to +0.0 (a ±0.0 peak × -inf)" if pk == 0.0 and factor == -math.inf else "")
        elif perf == -math.inf:
            e.add("perf -inf floored (a positive peak, the square overflows)" if f_cmp(pk, ">", 0.0) else "")
        elif perf == math.inf:
            e.add("perf +inf kept (a negative peak, the square overflows)" if f_cmp(pk, "<", 0.0) else "")
        elif bits(perf) == 0:
            if bits(pk) == 0:
                e.add("a +0.0 peak: +0.0")
            elif bits(factor) == 0:
                e.add("perf +0.0 kept (deviation = ±spread)")
        elif bits(perf) == SIGN:
            if bits(pk) == SIGN:
                e.add("perf -0.0 floored to +0.0 (a -0.0 peak)")
            elif f_cmp(pk, "<", 0.0) and bits(factor) == 0:
                e.add("perf -0.0 floored to +0.0 (a negative peak, deviation = ±spread)")
            elif bits(pk) == 0 and f_cmp(factor, "<", 0.0):
                e.add("perf -0.0 floored to +0.0 (a +0.0 peak beyond the spread)")
        elif f_cmp(perf, ">", 0.0):
            e.add("perf > 0 kept")
            if Fraction(perf) <= ST_TINY:
                e.add("perf in (0, 2^-40] kept")
            if f_cmp(pk, "<", 0.0):
                e.add("a negative peak beyond the spread: perf > 0 kept")
        else:
            e.add("perf < 0 floored to +0.0")
            if -Fraction(perf) <= ST_TINY:
                e.add("perf in [-2^-40, 0) floored")
            if f_cmp(pk, "<", 0.0):
                e.add("a negative peak within the spread: floored")
        if math.isinf(dev):
            e.add("the deviation of finite inputs overflows")
        elif math.isinf(q):
            e.add("deviation / spread overflows (a tiny spread)")
        elif math.isinf(sq):
            e.add("the square of a finite ratio overflows")
        if q != 0.0 and sq == 0.0:
            e.add("a nonzero ratio whose square underflows: the peak")
        if em_subnormal(sq):
            e.add("the square underflows to a subnormal")
        if is_normal_b(bits(sq)) and bits(factor) == bits(ST_SRC["sp_one"]):
            e.add("a nonzero normal square that 1.0 - sq absorbs: the peak")
        if args == [0.3, 0.5, 0.5, 1.0]:
            e.add("the known value 0.84 at (0.3, 0.5, 0.5, 1)")
        alt = ieee_mul(pk, ieee_sub(ST_SRC["sp_one"], ieee_div(ieee_mul(dev, dev), ieee_mul(sp, sp))))
        if not same(rust_maxmin_safe(True, alt, 0.0), want):
            e.add("the order matters: (deviation / spread)² differs from deviation² / spread²")
    elif name == "burnout_risk":
        si, d, res = args
        floor, num, exposure, ex, risk = (info[k] for k in ("floor", "num", "exposure", "ex", "risk"))
        if f_cmp(si, "<", 0.0):
            e.add("a negative intensity floored by max(0.0): +0.0" if bits(want) == 0 else "")
        if bits(si) == SIGN:
            e.add("a -0.0 intensity: +0.0" if bits(want) == 0 else "")
        if bits(si) == 0:
            e.add("intensity +0.0: +0.0" if bits(want) == 0 else "")
        if f_cmp(si, ">", 0.0) and bits(d) == 0:
            e.add("duration 0 with a positive intensity: +0.0")
        if f_cmp(si, ">", 0.0) and bits(d) == SIGN and bits(exposure) == SIGN and bits(want) == 0:
            e.add("duration -0.0 with a positive intensity (exposure -0.0): +0.0")
        if f_cmp(exposure, ">", 0.0) and bits(ex) == bits(1.0) and bits(want) == bits(exposure):
            e.add("a nonzero exposure whose exp rounds to 1: the exposure itself")
        if abs(bits(ieee_sub(ST_SRC["br_one"], ex)) - bits(risk)) > 1 << 20:
            e.add("cancellation: 1.0 - exp differs from -expm1, by more than 2^20 ulp")
        if f_cmp(want, ">", 0.0) and f_cmp(want, "<", 1.0):
            e.add("0 < risk < 1")
            if Fraction(want) <= ST_TINY:
                e.add("risk in (0, 2^-40]")
        if bits(want) == bits(1.0) and f_cmp(ex, ">", 0.0):
            e.add("risk rounds to 1 (0 < exp <= 2^-54)")
        if em_subnormal(ex):
            e.add("exp underflows to a subnormal: 1")
        if ex == 0.0 and math.isfinite(exposure):
            e.add("exp underflows to +0.0: 1")
        if math.isinf(num):
            e.add("exposure overflows to +inf (intensity × duration): 1")
        elif math.isinf(exposure):
            e.add("exposure overflows to +inf (÷ a small resilience): 1")
        if f_cmp(num, ">", 0.0) and exposure == 0.0:
            e.add("exposure underflows to +0.0 (÷ a large resilience): +0.0")
        if f_cmp(floor, ">", 0.0) and f_cmp(d, ">", 0.0) and bits(num) == 0 and bits(want) == 0:
            e.add("intensity × duration underflows to +0.0: +0.0")
        if args == [1.0, 1.0, 1.0]:
            e.add("the known value 1 - e^-1 at (1, 1, 1)")
        if not same(one_minus_exp(neg(ieee_mul(floor, ieee_div(d, res)))), want):
            e.add("the order matters: (intensity × duration) / resilience differs from intensity × (duration / "
                  "resilience)")
    e.discard("")
    return e


def st_crossover():
    """The controllability c* where ProblemFocused's and EmotionFocused's exact fits meet (they share fit_peak), from
    the literals read: pf_base + pf_slope · c = ef_base + ef_slope · (ef_one − c); both slopes must be positive, so
    EmotionFocused's exact fit is the greater below c* and ProblemFocused's above."""
    L = {k: Fraction(ST_SRC[k]) for k in ("pf_base", "pf_slope", "ef_base", "ef_slope", "ef_one")}
    assert L["pf_slope"] > 0 and L["ef_slope"] > 0, "a fit slope that is not positive"
    return (L["ef_base"] + L["ef_slope"] * L["ef_one"] - L["pf_base"]) / (L["pf_slope"] + L["ef_slope"])


def st_cross_edges(cope, cstar):
    """The ST_CROSS names reached by the controllabilities with both a ProblemFocused and an EmotionFocused Ok row."""
    e = set()
    for cb, by in cope.items():
        if "ProblemFocused" not in by or "EmotionFocused" not in by:
            continue
        c, pf, ef = Fraction(from_bits(cb)), by["ProblemFocused"], by["EmotionFocused"]
        side = "below" if c < cstar else "above" if c > cstar else "at"
        if side == "at":
            if f_cmp(pf, "==", ef):
                e.add("at the crossover: equal")
        elif f_cmp(pf, "==", ef):
            e.add(f"{side} the crossover: an f64 tie (rounding)")
        elif side == "below" and f_cmp(ef, ">", pf):
            e.add("below the crossover: EmotionFocused > ProblemFocused")
        elif side == "above" and f_cmp(pf, ">", ef):
            e.add("above the crossover: ProblemFocused > EmotionFocused")
        else:
            raise AssertionError(f"coping_effectiveness at {from_bits(cb)!r}: rounding inverts the order ({pf!r}, "
                                 f"{ef!r})")
    return e


def check_stress(root, rows, notes):
    """Every stress row re-derived bit for bit (class C too: resource_depletion and burnout_risk at 0 ulp against MPFR's
    exp; zeros' signs included, any NaN for any NaN), the ADR 0002 row 16 notes placed exactly (no row 8: stress has no
    usize), every other note a description of its call, and the grid's coverage. Returns (fails, the source read and
    the edges reached: a description)."""
    from urllib.parse import unquote_to_bytes
    fails = []
    try:
        pub, lits, fields, pa, cs, table = stress_from_source(root)
    except AssertionError as exc:
        return [f"stress.rs (or error.rs / math.rs) differs from the transcription: {exc}"], "-"
    ST_SRC.clear()
    ST_SRC.update({name: lit_f64(text) for name, text in lits.items()})
    ST_SRC["threat"] = {v: ST_SRC[f"threat {v}"] for v in ST_THREAT_ARMS}
    ST_SRC["effectiveness"] = table
    if set(pub) != ST_PUB:
        fails.append(f"stress.rs's pub fns {sorted(pub)} differ from the modelled {sorted(ST_PUB)}")
    if sorted(ST_THREAT_ARMS) != sorted(pa):
        return fails + [f"PrimaryAppraisal's variants {pa}: stress_intensity's arms are {ST_THREAT_ARMS}"], "-"
    if sorted(ST_COPING_ARMS) != sorted(cs):
        return fails + [f"CopingStrategy's variants {cs}: coping_effectiveness' arms are {ST_COPING_ARMS}"], "-"
    if sorted(n for n, _t in fields) != sorted(ST_SECONDARY) or any(t != "f64" for _n, t in fields):
        return fails + [f"SecondaryAppraisal's fields {fields}: the model takes the f64s {ST_SECONDARY}"], "-"
    if [n for n, _k in ST_CHECKS["stress_intensity"]] != list(ST_SECONDARY):
        return fails + [f"stress_intensity validates {ST_CHECKS['stress_intensity']}, not {ST_SECONDARY}"], "-"
    for name in ST_SOURCE:
        if [n for n, _k in ST_CHECKS[name]] != [n for n in ST_ARGS[name] if n not in ("primary", "strategy")]:
            fails.append(f"{name} validates {ST_CHECKS[name]}, not each argument of {ST_ARGS[name]} once in order")
    STRUCTS["SecondaryAppraisal"] = fields
    vnames = [n for n, _ in error_variants(root)]
    for code in (IP, CE):
        if code[2:] not in vnames:
            fails.append(f"{code[2:]} is no BodhError variant in rust-old/src/error.rs")
    try:
        cstar = st_crossover()
    except AssertionError as exc:
        return fails + [f"coping_effectiveness: {exc}"], "-"
    edges_want = {n: list(w) for n, w in ST_EDGES.items()}
    edges_want["stress_intensity"] = ([f"Ok under {v}" for v in pa] + st_check_names("stress_intensity")
                                      + edges_want["stress_intensity"])
    edges_want["coping_effectiveness"] = (st_check_names("coping_effectiveness") + edges_want["coping_effectiveness"]
                                          + ST_CROSS)
    for name in ("resource_depletion", "stress_performance", "burnout_risk"):
        edges_want[name] = st_check_names(name) + edges_want[name]
    pam = UnitEnumRows(ST, "PrimaryAppraisal", pa, {}, None)
    csm = UnitEnumRows(ST, "CopingStrategy", cs, table, "average_effectiveness")
    seen = {}                         # fn → its outcomes ("ok", an E: token; "row", "accepted", "refused" for JSON)
    edges = {}                        # fn's short name → the ST_EDGES names reached
    cope = {}                         # controllability's bits → {strategy: Ok value}
    refused_under, ok_under = set(), set()
    nonfinite_json, sequence_json = set(), set()
    reads = mapped = 0
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if "ADR 0002 row 8" in note:
            fails.append(f"line {k}: an ADR 0002 row 8 note, and stress has no usize: {note[:50]!r}")
        if fn in ST_FNS:
            want_cls = ST_FNS[fn][0]
        elif fn in ST_JSON or fn in pam.kind or fn in csm.kind:
            want_cls = "A"
        else:
            fails.append(f"line {k}: {fn} is not a stress fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        if not (note.startswith(fn + "(") or note.startswith("ADR 0002 row 16: ")):
            fails.append(f"line {k}: the note {note[:50]!r} is not a description of the {fn} call")
        seen.setdefault(fn, set())
        if fn in pam.kind or fn in csm.kind:
            if len(outs) != 1:
                fails.append(f"line {k}: {fn} has {len(outs)} outputs")
                continue
            seen[fn].add("row")
            fails += (pam if fn in pam.kind else csm).check(k, fn, ins, outs, note)
            continue
        struct, _, method = fn[len(ST):].rpartition("::")
        if method == "from_json":
            if len(ins) != 1 or not isinstance(ins[0], str) or not ins[0].startswith("s:"):
                fails.append(f"line {k}: from_json takes one s: document, the row gives {ins}")
                continue
            doc = unquote_to_bytes(ins[0][2:])
            want = serde_read(struct, doc)
            reads += 1
            if len(want) != len(outs) or not all(dc_same(a, b) for a, b in zip(want, outs)):
                fails.append(f"line {k}: {fn}({doc[:60]!r}) recorded {outs}, model 2 reads {want}")
            if want == ["E:Deserialize"]:
                seen[fn].add("refused")
                bayan = None
            else:
                seen[fn].add("accepted")
                if doc.lstrip(JSON_WS)[:1] == b"[":
                    sequence_json.add(struct)
                bayan = bayan_refusal(doc)
            if (bayan is not None) != note.startswith("ADR 0002 row 16"):
                fails.append(f"line {k}: {fn}({doc[:60]!r}): bayan's refusal {bayan!r}, the note {note[:40]!r}")
            mapped += bayan is not None
            continue
        if note.startswith("ADR"):
            fails.append(f"line {k}: an ADR 0002 note on {fn}: {note[:40]!r}")
        if method == "to_json":
            seen[fn].add("ok")
            fails += struct_json_fails(k, fields, ins, outs)
            if any(isinstance(x, float) and not is_finite_b(bits(x)) for x in ins):
                nonfinite_json.add(struct)
            continue
        args, why = st_args(fn, ins, fields, pa, cs)
        if args is None:
            fails.append(f"line {k}: {fn}: the inputs {ins[:8]} are not its shape: {why}")
            continue
        if len(outs) != 1:
            fails.append(f"line {k}: {fn} has {len(outs)} outputs")
            continue
        row = ByRow()
        try:
            want = ST_FNS[fn][2](*args, row)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        except AssertionError as exc:
            fails.append(f"line {k}: {fn}{tuple(ins)}: {exc}")
            continue
        if not dc_same(want, outs[0]):                          # bit for bit, a zero's sign too; any NaN for any NaN
            tok = lambda x: f"f:{bits(x):016x} ({x!r})" if isinstance(x, float) else repr(x)    # noqa: E731
            fails.append(f"line {k}: {fn}{tuple(ins)} = {tok(outs[0])}, the model gives {tok(want)}")
        seen[fn].add(outcome)
        name = fn[len(ST):]
        if name == "coping_effectiveness":
            (refused_under if outcome != "ok" else ok_under).add(args[0])
            if outcome == "ok":
                cope.setdefault(bits(args[1]), {})[args[0]] = want
        try:
            edges.setdefault(name, set()).update(st_edges(name, args, outcome, want, row))
        except AssertionError as exc:
            fails.append(f"line {k}: {fn}{tuple(ins)}: {exc}")
    if refused_under == set(cs):
        edges.setdefault("coping_effectiveness", set()).add("a refusal under every strategy")
    try:
        edges.setdefault("coping_effectiveness", set()).update(st_cross_edges(cope, cstar))
    except AssertionError as exc:
        fails.append(str(exc))
    # Coverage: every fn, each outcome it can have, the edges, the struct's JSON and the enums' rows.
    for fn in list(ST_FNS) + list(ST_JSON) + list(pam.kind) + list(csm.kind):
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn, (_c, _s, _m, errs) in ST_FNS.items():
        missing = ({"ok"} | errs) - seen.get(fn, set())
        extra = seen.get(fn, set()) - ({"ok"} | errs)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    if ok_under != set(cs):
        fails.append(f"coverage: coping_effectiveness is Ok under {sorted(ok_under)}, not every one of {cs}")
    gap_names = {name: [w for w, _a, _o in items] for name, items in ST_GAPS.items()}
    for name, items in ST_GAPS.items():
        for what, args, outs in items:
            row = ByRow()
            try:
                got, oc = ST_FNS[ST + name][2](*args, row), "ok"
            except Refusal as r:
                got = oc = str(r)
            reached = st_edges(name, list(args), oc, got, row)
            if name == "coping_effectiveness" and what in ST_CROSS:
                other = "EmotionFocused" if args[0] == "ProblemFocused" else "ProblemFocused"
                got2 = ST_FNS[ST + name][2](other, args[1], ByRow())
                reached |= st_cross_edges({bits(args[1]): {args[0]: got, other: got2}}, cstar)
            if what not in edges_want.get(name, ()) or what not in reached or not same_tokens(outs, [got]):
                fails.append(f"ST_GAPS' {name}: {what}: the witness {args} gives {got}, reaching {sorted(reached)}")
    for name, whats in edges_want.items():
        for what in whats:
            if what not in edges.get(name, set()) and what not in gap_names.get(name, ()):
                fails.append(f"coverage: no {name} row with {what}")
    if "SecondaryAppraisal" not in nonfinite_json:
        fails.append("coverage: no SecondaryAppraisal::to_json row with a non-finite field (written null)")
    for what in ("accepted", "refused"):
        if what not in seen.get(ST + "SecondaryAppraisal::from_json", set()):
            fails.append(f"coverage: SecondaryAppraisal::from_json has no {what} row")
    if "SecondaryAppraisal" not in sequence_json:
        fails.append("coverage: SecondaryAppraisal::from_json accepts no sequence form")
    fails += pam.coverage() + csm.coverage()
    total = sum(len(w) for w in edges_want.values())
    reached = sum(len(set(w) & edges.get(n, set())) for n, w in edges_want.items())
    gaps = [f"{n}: {w}" for n, ws in gap_names.items() for w in ws if w not in edges.get(n, set())]
    lit = lambda n: lits[n]                                                             # noqa: E731
    read = (f"every fn's text, error.rs's validators and finite_result and math.rs's exp and powi shims, "
            f"SecondaryAppraisal's fields, PrimaryAppraisal's {len(pa)} variants and stress_intensity's threat levels "
            f"({', '.join(f'{v} {lit(f'threat {v}')}' for v in ST_THREAT_ARMS)}), CopingStrategy's {len(cs)} variants "
            f"and table ({', '.join(f'{v} {table[v]!r}' for v in cs)}), coping's ÷ `{lit('coping_divisor')}` and "
            f"coping_effectiveness' fits `{lit('pf_base')} + {lit('pf_slope')}c`, `{lit('ef_base')} + "
            f"{lit('ef_slope')}({lit('ef_one')} - c)`, `{lit('ss_fit')}`, `{lit('av_base')} + {lit('av_slope')}"
            f"({lit('av_one')} - c)` read independently (crossover c* = {cstar}); {reached} of {total} branch points "
            f"and check-order cases reached"
            + (f", {len(gaps)} known gaps not yet ({'; '.join(gaps)})" if gaps else "")
            + f"; {reads + pam.reads + csm.reads} documents re-read by model 2, {mapped + pam.mapped + csm.mapped} of "
              f"them bayan's whole-document refusals")
    return fails, read



# motivation.rs, one fn each: comparisons by f_cmp on the bit patterns (IEEE 754's: false when either side is NaN, −0.0
# equal to +0.0), every `+ − × ÷` exact and rounded once in the source's association (Rust's `*` and `/` bind tighter
# than `+` and `-`, each level left to right: `2.0 * intrinsic + identified - introjected - 2.0 * external` is
# `((2.0·intrinsic + identified) − introjected) − 2.0·external`, `(a + c + r) / 3.0` is `((a + c) + r) ÷ 3.0`, and
# `gradient * progress / (1.0 - progress + 1e-6)` is `(gradient·progress) ÷ ((1.0 − progress) + 1e-6)`); `f64::abs` a
# cleared sign bit (f_abs); `RangeInclusive::contains` `lo <= x && x <= hi` and `Range::contains` `lo <= x && x < hi`
# (RangeBounds' default contains, by f_cmp: −0.0 lies inside both). A float literal is its exact decimal rounded once
# (lit_f64), as rustc reads it, `1e-6` included. motivation_from_source matches each fn's whole text, signature to
# closing brace, token for token against rust-old/src (strings blank), and error.rs's `invalid`, validate_finite,
# validate_non_negative and validate_unit likewise, reading there, as LITERAL placeholders, every float literal the
# model uses: satisfaction's and net_value's divisors, predict_motivation's five cut-offs (each arm named, so the
# bands are the source's), relative_autonomy_index's two weights, flow_state's range bounds, `1.0` and `2.0`,
# classify_flow_channel's two thresholds, goal_gradient's range bounds, its `1.0`s and ε, and the validators' bounds.
# Each fn's checks, validator calls and `if !(lo..hi).contains(&x)` tests alike, are parsed in text order from the
# transcription (MV_CHECKS) into atomic tests (finite, non-negative, range), so the model's check order is the text's:
# expectancy_value tests expectancy's range before value's finiteness, flow_state both finitenesses before either
# range, goal_gradient progress's range after both signs. Every refusal is InvalidParameter, so no row tells two
# orders apart; the check-order edges only make the grid reach them.
# Facts of 1.1.0's text the model keeps: no motivation fn calls finite_result, so relative_autonomy_index returns
# Ok(±inf) and Ok(NaN) when finite scores overflow (2.0 · f64::MAX; +inf − +inf), and goal_gradient Ok(+inf) or
# Ok(NaN) when the boost overflows (a ±0.0 base times +inf); BasicNeeds' and TaskValue's methods and predict_motivation
# validate nothing, so NaN and ±inf fields flow through: a NaN mean passes no `sat < cut-off` and is the last band, a
# NaN need fails every `<=` it meets, so a NaN competence or relatedness gives Relatedness whatever the others are.
# The needs' mean is fl(fl(fl(a + c) + r) ÷ 3.0), and any binary64 sum s is reachable (s, +0.0, +0.0), so the reachable
# means are exactly {fl(s ÷ 3.0)}: mv_band_points finds, for each cut-off read, the greatest reachable mean below it and
# the least at or above it, and whether the cut-off itself is reachable. 0.8's binary64 value T is not: fl(s ÷ 3.0) = T
# needs |s − 3T| ≤ 3 · 2^-54 (half an ulp of T, times 3), but 3T is an odd multiple of 2^-52 and the sums near 2.4 are
# multiples of 2^-51, so the nearest lies 2^-52 away; the means either side are T ∓ 1 ulp. The other four cut-offs are
# reachable means.
MV = "motivation::"
MV_SRC = {}             # filled by check_motivation: MV_LITS' and MV_ERROR_LITS' names → their values; "bands"
MV_LIT = ("id", "LITERAL")      # in an MV_SOURCE text, a placeholder for one float literal, read from the source
MV_NEEDS = ("autonomy", "competence", "relatedness")                            # BasicNeeds' fields, the texts' order
MV_TASK = ("intrinsic_value", "attainment_value", "utility_value", "cost")      # TaskValue's fields, the text's order
MV_DEPRIVED = ("Autonomy", "Competence", "Relatedness")                         # most_deprived's arms, in text order
MV_BANDS = ("Amotivation", "ExternalRegulation", "IntrojectedRegulation", "IdentifiedRegulation",
            "IntegratedRegulation", "IntrinsicMotivation")      # predict_motivation's arms, in text order (last: else)
MV_CHANNELS = ((True, True, "Flow"), (True, False, "Anxiety"), (False, True, "Boredom"), (False, False, "Apathy"))
MV_RAISE = 'return Err(BodhError::InvalidParameter("".into(),));'
MV_SOURCE = {  # fn: its whole text as 1.1.0 writes it (strings blank)
    "satisfaction": """pub fn satisfaction(&self) -> f64 {
        (self.autonomy + self.competence + self.relatedness) / LITERAL }""",
    "most_deprived": """pub fn most_deprived(&self) -> NeedType {
        if self.autonomy <= self.competence && self.autonomy <= self.relatedness { NeedType::Autonomy }
        else if self.competence <= self.relatedness { NeedType::Competence } else { NeedType::Relatedness } }""",
    "predict_motivation": """pub fn predict_motivation(needs: &BasicNeeds) -> MotivationType {
        let sat = needs.satisfaction();"""
                          + " else".join(f" if sat < LITERAL {{ MotivationType::{v} }}" for v in MV_BANDS[:-1])
                          + f" else {{ MotivationType::{MV_BANDS[-1]} }} }}",
    "relative_autonomy_index": """pub fn relative_autonomy_index(intrinsic: f64, identified: f64, introjected: f64,
            external: f64,) -> Result<f64> {
        validate_finite(intrinsic, "")?;
        validate_finite(identified, "")?;
        validate_finite(introjected, "")?;
        validate_finite(external, "")?;
        Ok(LITERAL * intrinsic + identified - introjected - LITERAL * external) }""",
    "expectancy_value": """pub fn expectancy_value(expectancy: f64, value: f64) -> Result<f64> {
        crate::error::validate_unit(expectancy, "")?;
        validate_finite(value, "")?;
        Ok(expectancy * value) }""",
    "net_value": """pub fn net_value(&self) -> f64 {
        (self.intrinsic_value + self.attainment_value + self.utility_value) / LITERAL - self.cost }""",
    "flow_state": """pub fn flow_state(challenge: f64, skill: f64) -> Result<f64> {
        validate_finite(challenge, "")?;
        validate_finite(skill, "")?;
        if !(LITERAL..=LITERAL).contains(&challenge) { """ + MV_RAISE + """ }
        if !(LITERAL..=LITERAL).contains(&skill) { """ + MV_RAISE + """ }
        let match_factor = LITERAL - (challenge - skill).abs();
        let intensity = (challenge + skill) / LITERAL;
        Ok(match_factor * intensity) }""",
    "classify_flow_channel": """pub fn classify_flow_channel(challenge: f64, skill: f64) -> FlowChannel {
        let high_challenge = challenge >= LITERAL;
        let high_skill = skill >= LITERAL;
        match (high_challenge, high_skill) {"""
                             + "".join(f"({str(c).lower()}, {str(s).lower()}) => FlowChannel::{v}, "
                                       for c, s, v in MV_CHANNELS) + "} }",
    "goal_gradient": """pub fn goal_gradient(progress: f64, base_motivation: f64, gradient: f64) -> Result<f64> {
        validate_finite(progress, "")?;
        crate::error::validate_non_negative(base_motivation, "")?;
        crate::error::validate_non_negative(gradient, "")?;
        if !(LITERAL..LITERAL).contains(&progress) { """ + MV_RAISE + """ }
        let boost = gradient * progress / (LITERAL - progress + LITERAL);
        Ok(base_motivation * (LITERAL + boost)) }""",
}
MV_LITS = {  # fn: the names of its LITERAL placeholders, in text order
    "satisfaction": ("sat_div",), "most_deprived": (),
    "predict_motivation": tuple(f"cut {v}" for v in MV_BANDS[:-1]),        # `sat < cut` → that band
    "relative_autonomy_index": ("w_intrinsic", "w_external"), "expectancy_value": (), "net_value": ("net_div",),
    "flow_state": ("challenge_lo", "challenge_hi", "skill_lo", "skill_hi", "fs_one", "fs_two"),
    "classify_flow_channel": ("high_challenge", "high_skill"),
    "goal_gradient": ("progress_lo", "progress_hi", "gg_one", "gg_eps", "gg_base_one"),
}
MV_USE = "use serde::{Deserialize, Serialize}; use crate::error::{BodhError, Result, validate_finite};"
MV_ERROR_SOURCE = {  # error.rs's fns motivation calls, from `fn` (their `pub(crate)` aside) to the closing brace
    "invalid": """fn invalid(name: &str, requirement: &str, value: f64) -> BodhError {
        BodhError::InvalidParameter(format!("")) }""",
    "validate_finite": """fn validate_finite(value: f64, name: &str) -> Result<()> {
        if value.is_finite() { Ok(()) } else { Err(invalid(name, "", value)) } }""",
    "validate_non_negative": """fn validate_non_negative(value: f64, name: &str) -> Result<()> {
        validate_finite(value, name)?;
        if value >= LITERAL { Ok(()) } else { Err(invalid(name, "", value)) } }""",
    "validate_unit": """fn validate_unit(value: f64, name: &str) -> Result<()> {
        validate_finite(value, name)?;
        if (LITERAL..=LITERAL).contains(&value) { Ok(()) } else { Err(invalid(name, "", value)) } }""",
}
MV_ERROR_LITS = {"invalid": (), "validate_finite": (), "validate_non_negative": ("nn_lo",),
                 "validate_unit": ("unit_lo", "unit_hi")}
MV_PUB = {"BasicNeeds::satisfaction", "BasicNeeds::most_deprived", "predict_motivation", "relative_autonomy_index",
          "expectancy_value", "TaskValue::net_value", "flow_state", "classify_flow_channel", "goal_gradient"}
MV_VALIDATORS = {  # a validator call → its atomic tests: (test, the bound literals' names) in error.rs's order
    "validate_finite": [("finite", None)],
    "validate_non_negative": [("finite", None), ("non-negative", ("nn_lo", None, None))],
    "validate_unit": [("finite", None), ("range", ("unit_lo", "unit_hi", True))],
}
MV_CHECKS = {}          # fn: [(argument, "finite" | "non-negative" | "range", (lo, hi, inclusive) names)], text order


def mv_checks(text, names):
    """The atomic tests of a transcription, in text order: each `<validator>(<arg>, "")?;` expanded by MV_VALIDATORS,
    and each `if !(LITERAL..LITERAL).contains(&<arg>)` (`..=` inclusive) a range test whose bounds are the fn's
    LITERALs at those places (`names`, MV_LITS')."""
    toks, out = lex(text), []
    for i in range(len(toks) - 1):
        if toks[i][0] == "id" and toks[i][1] in MV_VALIDATORS and toks[i + 1] == ("p", "("):
            assert toks[i + 2][0] == "id" and toks[i + 3:i + 8] == [("p", ","), ("str", ""), ("p", ")"), ("p", "?"),
                                                                    ("p", ";")], toks[i:i + 8]
            out += [(toks[i + 2][1], test, b) for test, b in MV_VALIDATORS[toks[i][1]]]
        elif toks[i:i + 4] == [("id", "if"), ("p", "!"), ("p", "("), MV_LIT]:
            incl = toks[i + 6] == ("p", "=")
            j = i + 6 + incl
            assert toks[i + 4:i + 6] == [("p", "."), ("p", ".")] and toks[j] == MV_LIT, toks[i:j + 1]
            assert toks[j + 1:j + 6] == [("p", ")"), ("p", "."), ("id", "contains"), ("p", "("), ("p", "&")] \
                and toks[j + 6][0] == "id" and toks[j + 7] == ("p", ")"), toks[j:j + 8]
            n = sum(1 for t in toks[:i] if t == MV_LIT)
            out.append((toks[j + 6][1], "range", (names[n], names[n + 1], incl)))
    return out


def motivation_from_source(root):
    """From rust-old/src/motivation.rs's library code, with lex: the `use` lines that open it (MV_USE); its items, which
    must be the structs BasicNeeds and TaskValue, the enums NeedType, MotivationType and FlowChannel, one `impl` of each
    struct, no const or static, and exactly the fns of MV_SOURCE; each found once and equal token for token to its
    text, MV_LIT matching one float literal, read there; the structs' fields (struct_fields) and the enums' variants
    (unit_enum_from_source, no table). Also error.rs's `invalid` and the validators, token for token, their bounds
    read. Returns (the pub fns, {MV_LITS / MV_ERROR_LITS name: the literal's text}, {struct: fields},
    {enum: variants})."""
    toks = library_tokens(root, "motivation")
    want = lex(MV_USE)
    assert toks[:len(want)] == want, f"the use lines: {' '.join(v for _k, v in toks[:len(want)])}"
    for item in ("const", "static", "trait", "macro_rules", "type", "mod", "unsafe", "math"):
        assert ("id", item) not in toks, f"a `{item}` in motivation.rs"
    after = lambda kw: [toks[i + 1][1] for i in range(len(toks) - 1) if toks[i] == ("id", kw)]     # noqa: E731
    assert after("struct") == ["BasicNeeds", "TaskValue"], f"the structs {after('struct')}"
    assert after("enum") == ["NeedType", "MotivationType", "FlowChannel"], f"the enums {after('enum')}"
    assert after("impl") == ["BasicNeeds", "TaskValue"], f"the impl blocks {after('impl')}"
    assert sorted(after("fn")) == sorted(MV_SOURCE), f"the fns {after('fn')}"
    pub, lits = pub_fns(toks), {}
    for name, text in MV_SOURCE.items():
        _b, e = fn_body(toks, name)
        k = next(i for i in range(len(toks) - 1) if toks[i] == ("id", "fn") and toks[i + 1] == ("id", name))
        k -= toks[k - 1] == ("id", "pub")
        texts = em_match_text(toks, k, e, text, name)
        assert len(texts) == len(MV_LITS[name]), f"{name}: {len(texts)} literals"
        lits.update(zip(MV_LITS[name], texts))
        MV_CHECKS[name] = mv_checks(text, MV_LITS[name])
    etoks = library_tokens(root, "error")
    for name, text in MV_ERROR_SOURCE.items():
        _b, e = fn_body(etoks, name)
        k = next(i for i in range(len(etoks) - 1) if etoks[i] == ("id", "fn") and etoks[i + 1] == ("id", name))
        texts = em_match_text(etoks, k, e, text, f"error.rs's {name}")
        assert len(texts) == len(MV_ERROR_LITS[name]), f"error.rs's {name}: {len(texts)} literals"
        lits.update(zip(MV_ERROR_LITS[name], texts))
    fields = {s: struct_fields(toks, s) for s in ("BasicNeeds", "TaskValue")}
    enums = {n: unit_enum_from_source(root, "motivation", n, None)[0]
             for n in ("NeedType", "MotivationType", "FlowChannel")}
    return pub, lits, fields, enums


def mv_validate(fn, vals, row):
    """The fn's atomic tests in the text's order (MV_CHECKS): finiteness; `value >= nn_lo` (validate_non_negative:
    −0.0 passes); `lo <= x && x <= hi` or `lo <= x && x < hi` (validate_unit and the fns' own contains). `row.step`
    names the test, `<argument> <test>`."""
    L = MV_SRC
    for x, test, b in MV_CHECKS[fn]:
        v = vals[x]
        row.step = f"{x} {test}"
        if test == "finite":
            v_finite(v)
        elif test == "non-negative":
            if not f_cmp(v, ">=", L[b[0]]):
                raise Refusal(IP)
        elif not (f_cmp(L[b[0]], "<=", v) and f_cmp(v, "<=" if b[2] else "<", L[b[1]])):
            raise Refusal(IP)


def mv_sum3(a, b, c):
    return ieee_add(ieee_add(a, b, F64), c, F64)


def mv_satisfaction(a, c, r, row):
    """`(self.autonomy + self.competence + self.relatedness) / 3.0`: ((a + c) + r) ÷ 3.0, each rounded once."""
    s = mv_sum3(a, c, r)
    sat = ieee_div(s, MV_SRC["sat_div"])
    row.info.update(sum=s, sat=sat)
    return sat


def mv_most_deprived(a, c, r, row):
    """`if a <= c && a <= r { Autonomy } else if c <= r { Competence } else { Relatedness }`, by f_cmp."""
    if f_cmp(a, "<=", c) and f_cmp(a, "<=", r):
        v = MV_DEPRIVED[0]
    elif f_cmp(c, "<=", r):
        v = MV_DEPRIVED[1]
    else:
        v = MV_DEPRIVED[2]
    return f"e:NeedType.{v}"


def mv_predict_motivation(a, c, r, row):
    """`let sat = needs.satisfaction();` then `if sat < cut_i { band_i }` in text order, else the last band."""
    sat = mv_satisfaction(a, c, r, row)
    for cut, v in MV_SRC["bands"]:
        if f_cmp(sat, "<", cut):
            return f"e:MotivationType.{v}"
    return f"e:MotivationType.{MV_BANDS[-1]}"


def mv_rai(i, d, j, x, row):
    """Four validate_finite, then `((2.0 * intrinsic + identified) - introjected) - 2.0 * external`; no
    finite_result."""
    mv_validate("relative_autonomy_index", {"intrinsic": i, "identified": d, "introjected": j, "external": x}, row)
    row.step = "ok"
    L = MV_SRC
    ti = ieee_mul(L["w_intrinsic"], i)
    t1 = ieee_add(ti, d, F64)
    t2 = ieee_sub(t1, j)
    te = ieee_mul(L["w_external"], x)
    out = ieee_sub(t2, te)
    row.info.update(ti=ti, t1=t1, t2=t2, te=te)
    return out


def mv_expectancy_value(e, v, row):
    """validate_unit(expectancy), validate_finite(value), then `expectancy * value`."""
    mv_validate("expectancy_value", {"expectancy": e, "value": v}, row)
    row.step = "ok"
    return ieee_mul(e, v)


def mv_net_value(iv, av, uv, cost, row):
    """`((intrinsic_value + attainment_value) + utility_value) / 3.0 - cost`, each rounded once."""
    s = mv_sum3(iv, av, uv)
    mean = ieee_div(s, MV_SRC["net_div"])
    row.info.update(sum=s, mean=mean)
    return ieee_sub(mean, cost)


def mv_flow_state(c, s, row):
    """validate_finite(challenge), validate_finite(skill), the two range tests; `match_factor = 1.0 - |challenge -
    skill|`, `intensity = (challenge + skill) / 2.0`, `match_factor * intensity`."""
    mv_validate("flow_state", {"challenge": c, "skill": s}, row)
    row.step = "ok"
    L = MV_SRC
    diff = ieee_sub(c, s)
    m = ieee_sub(L["fs_one"], f_abs(diff))
    tot = ieee_add(c, s, F64)
    inten = ieee_div(tot, L["fs_two"])
    row.info.update(diff=diff, m=m, tot=tot, inten=inten)
    return ieee_mul(m, inten)


def mv_classify_flow_channel(c, s, row):
    """`challenge >= 0.5`, `skill >= 0.5` (a NaN is low), then the match on the pair."""
    hc, hs = f_cmp(c, ">=", MV_SRC["high_challenge"]), f_cmp(s, ">=", MV_SRC["high_skill"])
    row.info.update(hc=hc, hs=hs)
    return "e:FlowChannel." + next(v for a, b, v in MV_CHANNELS if (a, b) == (hc, hs))


def mv_goal_gradient(p, b, g, row):
    """validate_finite(progress), validate_non_negative(base_motivation), validate_non_negative(gradient), then
    `!(0.0..1.0).contains(&progress)`; `boost = (gradient * progress) / ((1.0 - progress) + 1e-6)`,
    `base_motivation * (1.0 + boost)`; no finite_result."""
    mv_validate("goal_gradient", {"progress": p, "base_motivation": b, "gradient": g}, row)
    row.step = "ok"
    L = MV_SRC
    num = ieee_mul(g, p)
    rest = ieee_sub(L["gg_one"], p)
    den = ieee_add(rest, L["gg_eps"], F64)
    boost = ieee_div(num, den)
    factor = ieee_add(L["gg_base_one"], boost, F64)
    row.info.update(num=num, rest=rest, den=den, boost=boost, factor=factor)
    return ieee_mul(b, factor)


MV_FNS = {  # fn: (class, input shape, model, the error variants it can return); shapes: f an f64, N BasicNeeds' three
    # fields, T TaskValue's four, each in declaration order (read from the source)
    MV + "BasicNeeds::satisfaction": ("B", "N", mv_satisfaction, set()),
    MV + "BasicNeeds::most_deprived": ("A", "N", mv_most_deprived, set()),
    MV + "predict_motivation": ("A", "N", mv_predict_motivation, set()),
    MV + "relative_autonomy_index": ("B", "ffff", mv_rai, {IP}),
    MV + "expectancy_value": ("B", "ff", mv_expectancy_value, {IP}),
    MV + "TaskValue::net_value": ("B", "T", mv_net_value, set()),
    MV + "flow_state": ("B", "ff", mv_flow_state, {IP}),
    MV + "classify_flow_channel": ("A", "ff", mv_classify_flow_channel, set()),
    MV + "goal_gradient": ("B", "fff", mv_goal_gradient, {IP}),
}
MV_STRUCTS = ("BasicNeeds", "TaskValue")
MV_JSON = {MV + f"{s}::{m}": "A" for s in MV_STRUCTS for m in ("to_json", "from_json")}
MV_ENUMS = ("NeedType", "MotivationType", "FlowChannel")
MV_ARGS = {  # fn: its arguments' names, in the model's order
    "BasicNeeds::satisfaction": MV_NEEDS, "BasicNeeds::most_deprived": MV_NEEDS, "predict_motivation": MV_NEEDS,
    "relative_autonomy_index": ("intrinsic", "identified", "introjected", "external"),
    "expectancy_value": ("expectancy", "value"), "TaskValue::net_value": MV_TASK,
    "flow_state": ("challenge", "skill"), "classify_flow_channel": ("challenge", "skill"),
    "goal_gradient": ("progress", "base_motivation", "gradient"),
}
MV_CHECKED = ("relative_autonomy_index", "expectancy_value", "flow_state", "goal_gradient")   # the fns with checks
MV_TESTS = {  # fn: 1.1.0's own test calls (motivation.rs's mod tests), each with its assertion on the result
    "BasicNeeds::satisfaction": [(("0.8", "0.6", "0.7"), lambda o: abs(o - 0.7) < 1e-10)],
    "BasicNeeds::most_deprived": [(("0.9", "0.2", "0.5"), lambda o: o == "e:NeedType.Competence")],
    "predict_motivation": [((t,) * 3, lambda o, v=v: o == f"e:MotivationType.{v}") for t, v in
                           (("0.9", "IntrinsicMotivation"), ("0.05", "Amotivation"), ("0.14", "Amotivation"),
                            ("0.15", "ExternalRegulation"), ("0.30", "IntrojectedRegulation"),
                            ("0.45", "IdentifiedRegulation"), ("0.60", "IntegratedRegulation"),
                            ("0.80", "IntrinsicMotivation"))],
    "relative_autonomy_index": [(("5.0", "4.0", "2.0", "1.0"), lambda o: o > 0.0),
                                (("1.0", "2.0", "4.0", "5.0"), lambda o: o < 0.0),
                                (("3.0", "2.0", "1.0", "0.0"), lambda o: abs(o - 7.0) < 1e-10)],
    "expectancy_value": [(("0.8", "10.0"), lambda o: abs(o - 8.0) < 1e-10), (("0.0", "10.0"), lambda o: abs(o) < 1e-10),
                         (("0.7", "8.0"), lambda o: abs(o - 5.6) < 1e-10), (("-0.5", "-2.0"), lambda o: o == IP),
                         (("0.5", "-2.0"), lambda o: abs(o + 1.0) < 1e-12)],
    "TaskValue::net_value": [(("0.8", "0.6", "0.4", "0.3"), lambda o: abs(o - 0.3) < 1e-10),
                             (("0.3", "0.3", "0.3", "0.8"), lambda o: o < 0.0)],
    "flow_state": [(("0.9", "0.9"), lambda o: o > 0.8),
                   (("0.8", "0.8"), lambda o: o > mv_call("flow_state", ("0.8", "0.2"))),
                   (("0.8", "0.2"), lambda o: o < mv_call("flow_state", ("0.8", "0.8"))),
                   (("0.1", "0.1"), lambda o: o < 0.2),
                   (("-0.1", "0.5"), lambda o: o == IP), (("0.5", "1.5"), lambda o: o == IP),
                   (("0.8", "0.6"), lambda o: abs(o - 0.56) < 1e-10)],
    "classify_flow_channel": [(("0.8", "0.8"), lambda o: o == "e:FlowChannel.Flow"),
                              (("0.8", "0.2"), lambda o: o == "e:FlowChannel.Anxiety"),
                              (("0.2", "0.8"), lambda o: o == "e:FlowChannel.Boredom"),
                              (("0.2", "0.2"), lambda o: o == "e:FlowChannel.Apathy")],
    "goal_gradient": [(("0.2", "1.0", "1.0"), lambda o: o < mv_call("goal_gradient", ("0.8", "1.0", "1.0"))),
                      (("0.8", "1.0", "1.0"), lambda o: o > mv_call("goal_gradient", ("0.2", "1.0", "1.0"))),
                      (("0.0", "1.0", "1.0"), lambda o: abs(o - 1.0) < 0.01),
                      (("1.0", "1.0", "1.0"), lambda o: o == IP),
                      (("-0.1", "1.0", "1.0"), lambda o: o == IP), (("0.9", "1.0", "-1.0"), lambda o: o == IP),
                      (("0.5", "-1.0", "1.0"), lambda o: o == IP),
                      (("0.5", "1.0", "1.0"), lambda o: abs(o - (1.0 + 0.5 / (0.5 + 1e-6))) < 1e-12)],
}


def mv_call(name, texts):
    """The model's result (or refusal token) on literal texts, each read as rustc reads a float literal (a leading `-`
    is unary negation)."""
    args = [neg(lit_f64(t[1:])) if t.startswith("-") else lit_f64(t) for t in texts]
    try:
        return MV_FNS[MV + name][2](*args, ByRow())
    except Refusal as r:
        return str(r)


def mv_next(x, up):
    """The binary64 neighbour of a finite x toward +inf (up) or −inf; both zeros step to ±2^-1074."""
    if f_cmp(x, "==", 0.0):
        return from_bits(1 if up else SIGN | 1)
    return from_bits(bits(x) + 1 if (bits(x) >> 63 == 0) == up else bits(x) - 1)


def mv_band_points():
    """For each cut-off read (in text order): (its literal's text, the value, the band below, the band at and above,
    the greatest reachable mean below it, the least reachable mean at or above it, whether the cut-off itself is a
    reachable mean). The reachable means are {fl(s ÷ D) : s binary64} (D satisfaction's divisor), and fl(s ÷ D) is
    monotone in s, so the scan runs over the sums around fl(cut · D)."""
    D, out = MV_SRC["sat_div"], []
    assert f_cmp(D, ">", 0.0), "satisfaction's divisor is not positive"
    bands = MV_SRC["bands"]
    for i, (cut, lower) in enumerate(bands):
        upper = bands[i + 1][1] if i + 1 < len(bands) else MV_BANDS[-1]
        s0 = round_rational(Fraction(cut) * Fraction(D), F64)
        means = [ieee_div(from_bits(bits(s0) + d), D) for d in range(-16, 17)]
        below = [q for q in means if f_cmp(q, "<", cut)]
        above = [q for q in means if f_cmp(q, ">=", cut)]
        assert below and above and means == sorted(means), f"the means around {cut!r} are not monotone"
        pred, succ = max(below), min(above)
        assert f_cmp(means[0], "<", pred) and f_cmp(succ, "<", means[-1]), f"the scan around {cut!r} is too narrow"
        out.append((MV_SRC["texts"][f"cut {lower}"], cut, lower, upper, pred, succ, bits(succ) == bits(cut)))
    return out


def mv_order(names, vals):
    """A weak order of non-NaN values as text: the names grouped by equal values (−0.0 = +0.0), ascending, `=` within
    a group in field order, `<` between groups."""
    keyed = sorted(zip(names, vals), key=lambda nv: order_key(nv[1]))
    groups = []
    for n, v in keyed:
        if groups and order_key(groups[-1][1]) == order_key(v):
            groups[-1][0].append(n)
        else:
            groups.append(([n], v))
    return " < ".join(" = ".join(sorted(g, key=names.index)) for g, _v in groups)


def mv_deprived_names(n, vals, want):
    """most_deprived's edges for one row."""
    e, v = set(), want[len("e:NeedType."):]
    isnan = [x != x for x in vals]
    rest = [(m, x) for m, x, bad in zip(n, vals, isnan) if not bad]
    if not any(isnan):
        e.add(f"{mv_order(list(n), list(vals))}: {v}")
        for i in range(3):
            for j in range(i + 1, 3):
                k = 3 - i - j
                x, y = vals[i], vals[j]
                if f_cmp(x, "==", 0.0) and f_cmp(y, "==", 0.0) and bits(x) != bits(y) and f_cmp(vals[k], ">", 0.0):
                    sx, sy = ("-" if bits(x) else "+"), ("-" if bits(y) else "+")
                    e.add(f"{n[i]} {sx}0.0 and {n[j]} {sy}0.0 tie for the least: {v}")
        if any(math.isinf(x) for x in vals):
            e.add(f"an infinite need: {v}")
    else:
        nn = " and ".join(m for m, bad in zip(n, isnan) if bad)
        tail = f", {mv_order([m for m, _x in rest], [x for _m, x in rest])}" if len(rest) > 1 else ""
        e.add(f"{nn} NaN{tail}: {v}")
    return e


def mv_check_names(fn):
    """The refusal, boundary and check-order names of a fn's atomic tests (MV_CHECKS): each test refusing with a later
    test of another argument failing too, and each such pair whose argument comes earlier in the signature (the text's
    order, not the arguments')."""
    out, checks, T = [], MV_CHECKS[fn], MV_SRC["texts"]
    for x, test, b in checks:
        if test == "finite":
            out += [f"{x} {k} refused" for k in EM_KINDS]
        elif test == "non-negative":
            out += [f"{x} < 0 refused", f"{x} the greatest negative subnormal refused", f"{x} -0.0 accepted"]
        else:
            lo, hi, incl = b
            lt, ht = T[lo], T[hi]
            out += [f"{x} < {lt} refused", f"{x} one ulp below {lt} refused", f"{x} exactly {lt} accepted",
                    f"{x} one ulp above {lt} accepted", f"{x} one ulp below {ht} accepted", f"{x} > {ht} refused",
                    f"{x} -f64::MAX refused", f"{x} f64::MAX refused"]
            out += [f"{x} exactly {ht} accepted", f"{x} one ulp above {ht} refused"] if incl \
                else [f"{x} exactly {ht} refused"]
            if bits(MV_SRC[lo]) == 0:
                out.append(f"{x} -0.0 accepted")
    order = MV_ARGS[fn]
    for i, (x, t, _b) in enumerate(checks):
        later = [(y, u) for y, u, _c in checks[i + 1:] if y != x]
        out += [f"refused by {x} {t} with a later check failing"] if later else []
        out += [f"refused by {x} {t} before {y} {u}, which fails too" for y, u in later
                if order.index(y) < order.index(x)]
    return out


def mv_fails(test, b, v):
    """Whether atomic test `test` refuses v on its own (a non-negative or range test: a finite v outside)."""
    if test == "finite":
        return not is_finite_b(bits(v))
    if not is_finite_b(bits(v)):
        return False
    if test == "non-negative":
        return not f_cmp(v, ">=", MV_SRC[b[0]])
    lo, hi, incl = MV_SRC[b[0]], MV_SRC[b[1]], b[2]
    return not (f_cmp(lo, "<=", v) and f_cmp(v, "<=" if incl else "<", hi))


def mv_check_edges(fn, vals, outcome, row):
    """The mv_check_names one row reaches."""
    e, checks, T, L = set(), MV_CHECKS[fn], MV_SRC["texts"], MV_SRC
    if outcome == "ok":
        for x, test, b in checks:
            v = vals[x]
            if test == "non-negative" and bits(v) == SIGN:
                e.add(f"{x} -0.0 accepted")
            elif test == "range":
                lo, hi, incl = b
                lt, ht = T[lo], T[hi]
                e.add({bits(L[lo]): f"{x} exactly {lt} accepted", bits(mv_next(L[lo], True)): f"{x} one ulp above {lt} "
                       f"accepted", bits(mv_next(L[hi], False)): f"{x} one ulp below {ht} accepted"}.get(bits(v), ""))
                if incl and bits(v) == bits(L[hi]):
                    e.add(f"{x} exactly {ht} accepted")
                if bits(L[lo]) == 0 and bits(v) == SIGN:
                    e.add(f"{x} -0.0 accepted")
        e.discard("")
        return e
    if row.step not in [f"{y} {u}" for y, u, _b in checks]:     # a refusal past the checks: none in 1.1.0's text
        raise AssertionError(f"{fn} refused {outcome} after its checks")
    x, test = row.step.split(" ", 1)
    v = vals[x]
    if test == "finite":
        e.add(f"{x} {em_field_kind(v)} refused")
    elif test == "non-negative":
        e.add(f"{x} < 0 refused")
        if bits(v) == SIGN | 1:
            e.add(f"{x} the greatest negative subnormal refused")
    else:
        lo, hi, incl = next(b for y, t, b in checks if (y, t) == (x, test))
        lt, ht = T[lo], T[hi]
        if f_cmp(v, "<", L[lo]):
            e.add(f"{x} < {lt} refused")
            if bits(v) == bits(mv_next(L[lo], False)):
                e.add(f"{x} one ulp below {lt} refused")
        else:
            e.add(f"{x} > {ht} refused" if f_cmp(v, ">", L[hi]) else f"{x} exactly {ht} refused")
            if incl and bits(v) == bits(mv_next(L[hi], True)):
                e.add(f"{x} one ulp above {ht} refused")
        if f_abs(v) == STD[("f64", "MAX")]:
            e.add(f"{x} {'-' if bits(v) >> 63 else ''}f64::MAX refused")
    at, order = [(y, t) for y, t, _b in checks].index((x, test)), MV_ARGS[fn]
    for y, u, c in checks[at + 1:]:
        if y != x and mv_fails(u, c, vals[y]):
            e.add(f"refused by {x} {test} with a later check failing")
            if order.index(y) < order.index(x):
                e.add(f"refused by {x} {test} before {y} {u}, which fails too")
    return e


def mv_rounds(q, x):
    """The binary64 result x is not the exact value q (a Fraction), for a finite x."""
    return is_finite_b(bits(x)) and Fraction(x) != q


def mv_once(q):
    """The exact value q (a Fraction) rounded once to binary64 (+0.0 for zero)."""
    return 0.0 if q == 0 else round_rational(q, F64)


def mv_edges(name, args, outcome, want, row):
    """The MV_EDGES names one row reaches, from the model's trace (`row.step`, `row.info`)."""
    vals = dict(zip(MV_ARGS[name], args))
    e = mv_check_edges(name, vals, outcome, row) if name in MV_CHECKED else set()
    for texts, _pred in MV_TESTS.get(name, ()):
        tv = [neg(lit_f64(t[1:])) if t.startswith("-") else lit_f64(t) for t in texts]
        if [bits(x) for x in tv] == [bits(x) for x in args]:
            e.add(f"the 1.1.0 test call ({', '.join(texts)})")
    if outcome != "ok":
        return e
    info, L, MAX = row.info, MV_SRC, STD[("f64", "MAX")]
    finite = lambda *xs: all(is_finite_b(bits(x)) for x in xs)                     # noqa: E731
    isnan = lambda x: x != x                                                        # noqa: E731
    sub = lambda x: x != 0.0 and is_finite_b(bits(x)) and Fraction(f_abs(x)) < MIN_POSITIVE_Q     # noqa: E731
    if name == "BasicNeeds::satisfaction":
        a, c, r = args
        s, D = info["sum"], L["sat_div"]
        if all(bits(x) == SIGN for x in args) and bits(want) == SIGN:
            e.add("all needs -0.0: -0.0")
        if all(f_cmp(x, "==", 0.0) for x in args) and any(bits(x) == 0 for x in args) \
                and any(bits(x) == SIGN for x in args) and bits(want) == 0:
            e.add("±0.0 needs, at least one +0.0 and one -0.0: +0.0")
        if finite(a, c, r) and any(x != 0.0 for x in args) and bits(s) == 0 and bits(want) == 0:
            e.add("nonzero needs that cancel: +0.0")
        if any(isnan(x) for x in args):
            e.add("a NaN need: NaN")
        if math.inf in args and -math.inf in args:
            e.add("+inf and -inf needs: NaN")
        if any(math.isinf(x) for x in args) and math.isinf(want):
            e.add("an infinite need: ±inf")
        if finite(a, c, r) and math.isinf(s):
            e.add("finite needs whose sum overflows: ±inf")
        if not same(ieee_div(ieee_add(a, ieee_add(c, r, F64), F64), D), want):
            e.add("the order matters: (a + c) + r differs from a + (c + r)")
            if finite(want) != finite(ieee_div(ieee_add(a, ieee_add(c, r, F64), F64), D)):
                e.add("the order matters: (a + c) + r overflows where a + (c + r) does not")
        if not same(ieee_mul(s, ieee_div(1.0, D)), want):
            e.add("÷ 3.0 differs from × (1.0 / 3.0)")
        q = (Fraction(a) + Fraction(c) + Fraction(r)) / Fraction(D) if finite(a, c, r, s) else 0
        if q != 0 and not same(mv_once(q), want):
            e.add("rounded twice: differs from the exact mean rounded once")
        if not same(mv_sum3(*(ieee_div(x, D) for x in args)), want):
            e.add("the order matters: ((a + c) + r) ÷ 3.0 differs from a ÷ 3.0 + c ÷ 3.0 + r ÷ 3.0")
        if finite(s) and s != 0.0 and want == 0.0:
            e.add(f"a nonzero sum whose ÷ 3.0 underflows to {'-' if bits(want) else '+'}0.0")
        if sub(want):
            e.add("a subnormal mean")
        if finite(want) and f_cmp(want, ">", 1.0):
            e.add("a mean above 1 (no clamp)")
        if finite(want) and f_cmp(want, "<", 0.0):
            e.add("a negative mean (no clamp)")
    elif name == "BasicNeeds::most_deprived":
        e |= mv_deprived_names(MV_NEEDS, args, want)
    elif name == "predict_motivation":
        sat, v, top = info["sat"], want[len("e:MotivationType."):], MV_BANDS[-1]
        e.add(f"Ok under {v}")
        for ct, _cut, lower, upper, pred, succ, reach in L["points"]:
            if bits(sat) == bits(pred):
                e.add(f"the greatest reachable mean below {ct}: {lower}")
            if bits(sat) == bits(succ):
                e.add(f"the least reachable mean at or above {ct}{' (the cut-off itself)' if reach else ''}: {upper}")
        if isnan(sat):
            e.add(f"a NaN mean from +inf and -inf needs: {v}" if math.inf in args and -math.inf in args
                  else f"a NaN need: {v}")
        elif math.isinf(sat):
            e.add(f"an infinite mean ({'-' if sat < 0 else '+'}inf): {v}")
            if finite(*args):
                e.add(f"finite needs whose sum overflows: {v}")
        elif f_cmp(sat, "==", 0.0):
            e.add(f"a {'-' if bits(sat) else '+'}0.0 mean: {v}")
        elif f_cmp(sat, "<", 0.0):
            e.add(f"a negative mean: {v}")
        elif f_cmp(sat, ">", 1.0):
            e.add(f"a mean above 1 (no clamp): {v}")
        a, c, r = args
        band = lambda q: next((b for cut, b in L["bands"] if f_cmp(q, "<", cut)), top)          # noqa: E731
        if band(ieee_div(ieee_add(a, ieee_add(c, r, F64), F64), L["sat_div"])) != v:
            e.add("the order matters: a + (c + r) would change the band")
        if band(ieee_mul(info["sum"], ieee_div(1.0, L["sat_div"]))) != v:
            e.add("× (1.0 / 3.0) would change the band")
        if finite(*args) and finite(sat):
            exact = (Fraction(args[0]) + Fraction(args[1]) + Fraction(args[2])) / Fraction(L["sat_div"])
            for _ct, cut, *_rest in L["points"]:
                if exact < Fraction(cut) <= Fraction(sat):
                    e.add("the exact mean below a cut-off, the rounded mean at or above it")
                if Fraction(sat) < Fraction(cut) <= exact:
                    e.add("the exact mean at or above a cut-off, the rounded mean below it")
    elif name == "relative_autonomy_index":
        i, d, j, x = args
        ti, t1, t2, te = info["ti"], info["t1"], info["t2"], info["te"]
        if all(bits(y) == 0 for y in args):
            e.add("all +0.0: +0.0")
        if bits(want) == SIGN:
            e.add("a -0.0 index")
        if bits(want) == 0 and any(y != 0.0 for y in args):
            e.add("nonzero scores that cancel: +0.0")
        if math.isinf(ti):
            e.add("2.0 × intrinsic overflows")
        if math.isinf(te):
            e.add("2.0 × external overflows")
        if isnan(want):
            e.add("Ok(NaN): +inf − +inf, no finite_result")
        elif math.isinf(want):
            e.add(f"Ok({'-' if want < 0 else '+'}inf): no finite_result")
            if finite(ti, te):
                e.add("the sum of finite terms overflows: Ok(±inf)")
        elif f_cmp(want, ">", 0.0):
            e.add("a positive index (autonomous)")
        elif f_cmp(want, "<", 0.0):
            e.add("a negative index (controlled)")
        w_i, w_e = L["w_intrinsic"], L["w_external"]
        if not same(ieee_add(ieee_sub(ti, te), ieee_sub(d, j), F64), want):
            e.add("the order matters: ((2i + id) − intro) − 2e differs from (2i − 2e) + (id − intro)")
        if not same(ieee_sub(t1, ieee_add(j, te, F64)), want):
            e.add("the order matters: ((2i + id) − intro) − 2e differs from (2i + id) − (intro + 2e)")
        if bits(w_i) == bits(w_e) and not same(ieee_sub(ieee_add(ieee_mul(w_i, ieee_sub(i, x)), d, F64), j), want):
            e.add("the order matters: ((2i + id) − intro) − 2e differs from (2(i − e) + id) − intro")
        if finite(ti, te, want):
            q = Fraction(w_i) * Fraction(i) + Fraction(d) - Fraction(j) - Fraction(w_e) * Fraction(x)
            if q != 0 and not same(mv_once(q), want):
                e.add("rounded thrice: differs from the exact index rounded once")
    elif name == "expectancy_value":
        ex, v = args
        if f_cmp(ex, "==", 0.0) or f_cmp(v, "==", 0.0):
            sx = "-" if bits(ex) >> 63 else "+"
            sv = "-" if bits(v) >> 63 else "+"
            e.add(f"expectancy {sx}{'0.0' if ex == 0.0 else 'nonzero'} × a {sv}{'0.0' if v == 0.0 else 'nonzero'} "
                  f"value: {'-' if bits(want) else '+'}0.0")
        if bits(ex) == bits(1.0):
            e.add("expectancy 1: the value exactly")
        if f_cmp(want, "<", 0.0):
            e.add("a negative value: a negative product (avoidance)")
        if ex != 0.0 and v != 0.0:
            if want == 0.0:
                e.add("nonzero factors whose product underflows to ±0.0")
            elif sub(want):
                e.add("the product underflows to a subnormal")
            elif mv_rounds(Fraction(ex) * Fraction(v), want):
                e.add("the product rounds")
        if f_abs(v) == MAX:
            e.add("value ±f64::MAX")
    elif name == "TaskValue::net_value":
        iv, av, uv, cost = args
        s, mean, D = info["sum"], info["mean"], L["net_div"]
        if bits(want) == SIGN:
            e.add("a -0.0 net value")
        if bits(want) == 0 and finite(*args) and any(y != 0.0 for y in args):
            e.add("a mean equal to the cost: +0.0")
        if any(isnan(y) for y in args):
            e.add("a NaN field: NaN")
        if math.isinf(mean) and math.isinf(cost) and (mean > 0) == (cost > 0):
            e.add("an infinite mean less a like-signed infinite cost: NaN")
        if finite(mean) and math.isinf(cost):
            e.add(f"cost {'-' if cost < 0 else '+'}inf: {'+' if cost < 0 else '-'}inf")
        if any(math.isinf(y) for y in (iv, av, uv)) and math.isinf(want):
            e.add("an infinite benefit: ±inf")
        if finite(iv, av, uv) and math.isinf(s):
            e.add("finite benefits whose sum overflows: ±inf")
        alt = ieee_sub(ieee_div(ieee_add(iv, ieee_add(av, uv, F64), F64), D), cost)
        if not same(alt, want):
            e.add("the order matters: (iv + av) + uv differs from iv + (av + uv)")
        if not same(ieee_sub(ieee_mul(s, ieee_div(1.0, D)), cost), want):
            e.add("÷ 3.0 differs from × (1.0 / 3.0)")
        if not same(ieee_div(ieee_sub(s, ieee_mul(D, cost)), D), want):
            e.add("the order matters: sum ÷ 3.0 − cost differs from (sum − 3.0 × cost) ÷ 3.0")
        if finite(*args) and finite(s, want):
            q = (Fraction(iv) + Fraction(av) + Fraction(uv)) / Fraction(D) - Fraction(cost)
            if q != 0 and not same(mv_once(q), want):
                e.add("rounded thrice: differs from the exact net value rounded once")
        if finite(want) and f_cmp(want, "<", 0.0):
            e.add("a negative net value (cost outweighs)")
        if finite(want) and f_cmp(want, ">", 0.0):
            e.add("a positive net value")
        if finite(s) and s != 0.0 and mean == 0.0:
            e.add("a nonzero sum whose ÷ 3.0 underflows")
    elif name == "flow_state":
        c, s = args
        diff, m, tot, inten = info["diff"], info["m"], info["tot"], info["inten"]
        if bits(c) == bits(s) and f_cmp(c, ">", 0.0) and bits(want) == bits(c):
            e.add("matched (challenge = skill > 0): challenge")
        if f_cmp(c, "==", 0.0) and f_cmp(s, "==", 0.0):
            e.add({(0, 0): "both +0.0: +0.0", (SIGN, SIGN): "both -0.0: -0.0"}.get((bits(c), bits(s)),
                                                                                 "-0.0 and +0.0: +0.0"))
            if bits(want) != (SIGN if bits(c) == bits(s) == SIGN else 0):
                raise AssertionError(f"flow_state's zero sign: {want!r}")
        if f_cmp(f_abs(diff), "==", 1.0):
            e.add("a full mismatch (|challenge − skill| = 1): +0.0")
        if bits(c) == bits(s) == bits(1.0):
            e.add("(1, 1): 1")
        if f_cmp(c, ">", s):
            e.add("challenge > skill")
        if f_cmp(c, "<", s):
            e.add("challenge < skill")
        if mv_rounds(Fraction(c) - Fraction(s), diff):
            e.add("challenge − skill rounds")
        if mv_rounds(Fraction(L["fs_one"]) - Fraction(f_abs(diff)), m):
            e.add("1.0 − |challenge − skill| rounds")
        if mv_rounds(Fraction(c) + Fraction(s), tot):
            e.add("challenge + skill rounds")
        if mv_rounds(Fraction(tot) / Fraction(L["fs_two"]), inten):
            e.add("(challenge + skill) ÷ 2.0 rounds (a subnormal sum)")
        if mv_rounds(Fraction(m) * Fraction(inten), want):
            e.add("match × intensity rounds")
        if sub(want):
            e.add("a subnormal flow")
        if not same(ieee_mul(m, ieee_add(ieee_div(c, L["fs_two"]), ieee_div(s, L["fs_two"]), F64)), want):
            e.add("the order matters: (challenge + skill) ÷ 2.0 differs from challenge ÷ 2.0 + skill ÷ 2.0")
        if bits(c) == bits(0.5) and bits(s) == bits(1.0):
            e.add("(0.5, 1.0), Flow's doc: 0.375")
    elif name == "classify_flow_channel":
        c, s = args
        v = want[len("e:FlowChannel."):]
        e.add(f"channel {v}")
        for nm, x, key in (("challenge", c, "high_challenge"), ("skill", s, "high_skill")):
            t, tt = L[key], L["texts"][key]
            if isnan(x):
                e.add(f"{nm} NaN: low")
            elif bits(x) == bits(t):
                e.add(f"{nm} exactly {tt}: high")
            elif bits(x) == bits(mv_next(t, False)):
                e.add(f"{nm} one ulp below {tt}: low")
            elif math.isinf(x):
                e.add(f"{nm} {'-' if x < 0 else '+'}inf: {'low' if x < 0 else 'high'}")
            elif bits(x) == SIGN:
                e.add(f"{nm} -0.0: low")
        if isnan(c) and isnan(s):
            e.add(f"both NaN: {v}")
        if bits(c) == bits(0.5) and bits(s) == bits(1.0):
            e.add(f"(0.5, 1.0), Flow's doc: {v}")
    elif name == "goal_gradient":
        p, b, g = args
        num, rest, den, boost, factor = (info[k] for k in ("num", "rest", "den", "boost", "factor"))
        if f_cmp(p, "==", 0.0) and same(want, ieee_mul(b, L["gg_base_one"])):
            e.add(f"progress {'-' if bits(p) else '+'}0.0: the base")
        if f_cmp(g, "==", 0.0) and f_cmp(p, ">", 0.0):
            e.add(f"gradient {'-' if bits(g) else '+'}0.0: the base")
        if f_cmp(b, "==", 0.0) and finite(boost):
            e.add(f"base {'-' if bits(b) else '+'}0.0: {'-' if bits(want) else '+'}0.0")
        if bits(p) == bits(mv_next(L["progress_hi"], False)) and f_cmp(g, ">", 0.0):
            e.add("progress one ulp below 1, a positive gradient: the steepest boost")
        if math.isinf(boost):
            e.add({0: "the boost overflows, base +0.0: NaN (0 × inf)", SIGN: "the boost overflows, base -0.0: NaN"}
                  .get(bits(b), "the boost overflows, a positive base: +inf"))
        elif math.isinf(want):
            e.add("a finite boost, base × (1.0 + boost) overflows: +inf")
        if num == 0.0 and g != 0.0 and p != 0.0:
            e.add("gradient × progress underflows to +0.0")
        if boost != 0.0 and bits(factor) == bits(L["gg_base_one"]):
            e.add("a nonzero boost that 1.0 + boost absorbs: the base")
        if sub(boost):
            e.add("a subnormal boost")
        if mv_rounds(Fraction(L["gg_one"]) - Fraction(p), rest):
            e.add("1.0 − progress rounds")
        if mv_rounds(Fraction(rest) + Fraction(L["gg_eps"]), den):
            e.add("(1.0 − progress) + ε rounds")
        den2 = ieee_sub(ieee_add(L["gg_one"], L["gg_eps"], F64), p)
        if not same(ieee_mul(b, ieee_add(L["gg_base_one"], ieee_div(num, den2), F64)), want):
            e.add("the order matters: (1.0 − progress) + ε differs from (1.0 + ε) − progress")
        if not same(ieee_mul(b, ieee_add(L["gg_base_one"], ieee_mul(g, ieee_div(p, den)), F64)), want):
            e.add("the order matters: (gradient × progress) ÷ den differs from gradient × (progress ÷ den)")
        if not same(ieee_add(b, ieee_mul(b, boost), F64), want):
            e.add("the order matters: base × (1.0 + boost) differs from base + base × boost")
    return e


MV_EDGES = {  # fn: the branch points and check-order cases the rows must reach (mv_edges' names); the check names
    # (mv_check_names), most_deprived's orders, predict_motivation's bands and cut-off points, classify_flow_channel's
    # threshold names and the 1.1.0 test calls are added by check_motivation from the source read
    "BasicNeeds::satisfaction": [
        "all needs -0.0: -0.0", "±0.0 needs, at least one +0.0 and one -0.0: +0.0", "nonzero needs that cancel: +0.0",
        "a NaN need: NaN", "+inf and -inf needs: NaN", "an infinite need: ±inf",
        "finite needs whose sum overflows: ±inf", "the order matters: (a + c) + r differs from a + (c + r)",
        "the order matters: (a + c) + r overflows where a + (c + r) does not", "÷ 3.0 differs from × (1.0 / 3.0)",
        "rounded twice: differs from the exact mean rounded once",
        "the order matters: ((a + c) + r) ÷ 3.0 differs from a ÷ 3.0 + c ÷ 3.0 + r ÷ 3.0",
        "a nonzero sum whose ÷ 3.0 underflows to +0.0", "a nonzero sum whose ÷ 3.0 underflows to -0.0",
        "a subnormal mean", "a mean above 1 (no clamp)", "a negative mean (no clamp)"],
    "BasicNeeds::most_deprived": [],
    "predict_motivation": [
        "a NaN need: IntrinsicMotivation", "a NaN mean from +inf and -inf needs: IntrinsicMotivation",
        "an infinite mean (+inf): IntrinsicMotivation", "an infinite mean (-inf): Amotivation",
        "finite needs whose sum overflows: IntrinsicMotivation", "finite needs whose sum overflows: Amotivation",
        "a +0.0 mean: Amotivation", "a -0.0 mean: Amotivation", "a negative mean: Amotivation",
        "a mean above 1 (no clamp): IntrinsicMotivation",
        "the exact mean below a cut-off, the rounded mean at or above it",
        "the exact mean at or above a cut-off, the rounded mean below it",
        "the order matters: a + (c + r) would change the band", "× (1.0 / 3.0) would change the band"],
    "relative_autonomy_index": [
        "all +0.0: +0.0", "a -0.0 index", "nonzero scores that cancel: +0.0", "2.0 × intrinsic overflows",
        "2.0 × external overflows", "Ok(NaN): +inf − +inf, no finite_result", "Ok(+inf): no finite_result",
        "Ok(-inf): no finite_result", "the sum of finite terms overflows: Ok(±inf)", "a positive index (autonomous)",
        "a negative index (controlled)",
        "the order matters: ((2i + id) − intro) − 2e differs from (2i − 2e) + (id − intro)",
        "the order matters: ((2i + id) − intro) − 2e differs from (2i + id) − (intro + 2e)",
        "the order matters: ((2i + id) − intro) − 2e differs from (2(i − e) + id) − intro",
        "rounded thrice: differs from the exact index rounded once"],
    "expectancy_value": [
        "expectancy +0.0 × a +nonzero value: +0.0", "expectancy +0.0 × a -nonzero value: -0.0",
        "expectancy -0.0 × a +nonzero value: -0.0", "expectancy -0.0 × a -nonzero value: +0.0",
        "expectancy +nonzero × a -0.0 value: -0.0", "expectancy +nonzero × a +0.0 value: +0.0",
        "expectancy 1: the value exactly", "a negative value: a negative product (avoidance)",
        "nonzero factors whose product underflows to ±0.0", "the product underflows to a subnormal",
        "the product rounds", "value ±f64::MAX"],
    "TaskValue::net_value": [
        "a -0.0 net value", "a mean equal to the cost: +0.0", "a NaN field: NaN",
        "an infinite mean less a like-signed infinite cost: NaN", "cost +inf: -inf", "cost -inf: +inf",
        "an infinite benefit: ±inf", "finite benefits whose sum overflows: ±inf",
        "the order matters: (iv + av) + uv differs from iv + (av + uv)", "÷ 3.0 differs from × (1.0 / 3.0)",
        "the order matters: sum ÷ 3.0 − cost differs from (sum − 3.0 × cost) ÷ 3.0",
        "rounded thrice: differs from the exact net value rounded once", "a negative net value (cost outweighs)",
        "a positive net value", "a nonzero sum whose ÷ 3.0 underflows"],
    "flow_state": [
        "matched (challenge = skill > 0): challenge", "both +0.0: +0.0", "both -0.0: -0.0", "-0.0 and +0.0: +0.0",
        "a full mismatch (|challenge − skill| = 1): +0.0", "(1, 1): 1", "challenge > skill", "challenge < skill",
        "challenge − skill rounds", "1.0 − |challenge − skill| rounds", "challenge + skill rounds",
        "(challenge + skill) ÷ 2.0 rounds (a subnormal sum)", "match × intensity rounds", "a subnormal flow",
        "the order matters: (challenge + skill) ÷ 2.0 differs from challenge ÷ 2.0 + skill ÷ 2.0",
        "(0.5, 1.0), Flow's doc: 0.375"],
    "classify_flow_channel": [f"channel {v}" for _c, _s, v in MV_CHANNELS]
                             + ["both NaN: Apathy", "(0.5, 1.0), Flow's doc: Flow"]
                             + [f"{n} {k}" for n in ("challenge", "skill")
                                for k in ("NaN: low", "+inf: high", "-inf: low", "-0.0: low")],
    "goal_gradient": [
        "progress +0.0: the base", "progress -0.0: the base", "gradient +0.0: the base", "gradient -0.0: the base",
        "base +0.0: +0.0", "base -0.0: -0.0", "progress one ulp below 1, a positive gradient: the steepest boost",
        "the boost overflows, a positive base: +inf", "the boost overflows, base +0.0: NaN (0 × inf)",
        "the boost overflows, base -0.0: NaN", "a finite boost, base × (1.0 + boost) overflows: +inf",
        "gradient × progress underflows to +0.0", "a nonzero boost that 1.0 + boost absorbs: the base",
        "a subnormal boost", "1.0 − progress rounds", "(1.0 − progress) + ε rounds",
        "the order matters: (1.0 − progress) + ε differs from (1.0 + ε) − progress",
        "the order matters: (gradient × progress) ÷ den differs from gradient × (progress ÷ den)",
        "the order matters: base × (1.0 + boost) differs from base + base × boost"],
}
_MV_MAX, _MV_TINY, _MV_08 = STD[("f64", "MAX")], from_bits(1), bits(lit_f64("0.8"))
_MV_P1 = from_bits(bits(1.0) - 1)                               # 1 − 2^-53: progress one ulp below 1
MV_GAPS = {}  # fn: [(a branch point worth a row that the corpus does not reach yet, a witness: the model's
# arguments in MV_ARGS' order, its outputs)]; reported, not failed; check_motivation runs each witness through
# the model. None now: the 26 it listed are rows of the corpus, and required.


def mv_deprived_edge_names():
    """most_deprived's edge names: every weak order of three non-NaN needs (13), each pair of opposite zeros tying for
    the least (6), an infinite need, and every placement of NaN needs with the rest's order (13), each with the
    variant the model gives on a witness (the source's comparison chain decides it)."""
    names, n = set(), MV_NEEDS
    for vals in itertools.product((1.0, 2.0, 3.0), repeat=3):
        names |= mv_deprived_names(n, vals, mv_most_deprived(*vals, ByRow()))
    for i in range(3):
        for j in range(i + 1, 3):
            for zi, zj in ((-0.0, 0.0), (0.0, -0.0)):
                vals = [1.0] * 3
                vals[i], vals[j] = zi, zj
                names |= mv_deprived_names(n, vals, mv_most_deprived(*vals, ByRow()))
    for mask in itertools.product((False, True), repeat=3):
        if any(mask):
            for vals in itertools.product((1.0, 2.0), repeat=3):
                v = [math.nan if bad else x for bad, x in zip(mask, vals)]
                names |= mv_deprived_names(n, v, mv_most_deprived(*v, ByRow()))
    for v in ((-math.inf, 1.0, 2.0), (1.0, math.inf, 2.0)):
        names |= mv_deprived_names(n, v, mv_most_deprived(*v, ByRow()))
    return sorted(names)


def mv_args(fn, ins, fields):
    """(the row's inputs as the model's arguments, None) or (None, why they are not the fn's shape): `f` one f64, `N`
    BasicNeeds' fields and `T` TaskValue's in declaration order (read from the source), handed on in MV_NEEDS' and
    MV_TASK's order."""
    args, c = [], 0
    for s in MV_FNS[fn][1]:
        if s in "NT":
            decl = [n for n, _t in fields["BasicNeeds" if s == "N" else "TaskValue"]]
            vals = ins[c:c + len(decl)]
            if len(vals) != len(decl) or not all(isinstance(x, float) for x in vals):
                return None, f"not {len(decl)} f64 fields at {c}"
            got = dict(zip(decl, vals))
            args += [got[n] for n in (MV_NEEDS if s == "N" else MV_TASK)]
            c += len(decl)
        else:
            if c >= len(ins) or not isinstance(ins[c], float):
                return None, f"no f64 at {c}"
            args.append(ins[c])
            c += 1
    return (args, None) if c == len(ins) else (None, "tokens past the last argument")


def check_motivation(root, rows, notes):
    """Every motivation row re-derived bit for bit (zeros' signs included, any NaN for any NaN; the enum results by
    name), the ADR 0002 row 16 notes placed exactly (no row 8: motivation has no usize), every other note a description
    of its call, and the grid's coverage. Returns (fails, the source read and the edges reached: a description)."""
    from urllib.parse import unquote_to_bytes
    fails = []
    try:
        pub, lits, fields, enums = motivation_from_source(root)
    except AssertionError as exc:
        return [f"motivation.rs (or error.rs) differs from the transcription: {exc}"], "-"
    MV_SRC.clear()
    MV_SRC.update({name: lit_f64(text) for name, text in lits.items()})
    MV_SRC["texts"] = dict(lits)
    MV_SRC["bands"] = [(MV_SRC[f"cut {v}"], v) for v in MV_BANDS[:-1]]
    if set(pub) != MV_PUB:
        fails.append(f"motivation.rs's pub fns {sorted(pub)} differ from the modelled {sorted(MV_PUB)}")
    if list(enums["MotivationType"]) != list(MV_BANDS):
        fails.append(f"MotivationType's variants {enums['MotivationType']} are not predict_motivation's bands in order")
    if sorted(enums["NeedType"]) != sorted(MV_DEPRIVED):
        return fails + [f"NeedType's variants {enums['NeedType']}: most_deprived's arms are {MV_DEPRIVED}"], "-"
    if sorted(enums["FlowChannel"]) != sorted(v for _c, _s, v in MV_CHANNELS):
        return fails + [f"FlowChannel's variants {enums['FlowChannel']}: the match's arms are {MV_CHANNELS}"], "-"
    for s, want_names in (("BasicNeeds", MV_NEEDS), ("TaskValue", MV_TASK)):
        if sorted(n for n, _t in fields[s]) != sorted(want_names) or any(t != "f64" for _n, t in fields[s]):
            return fails + [f"{s}'s fields {fields[s]}: the model takes the f64s {want_names}"], "-"
        STRUCTS[s] = fields[s]
    cuts = [c for c, _v in MV_SRC["bands"]]
    if cuts != sorted(cuts) or len(set(cuts)) != len(cuts):
        fails.append(f"predict_motivation's cut-offs {cuts} do not ascend")
    for name, args in (("relative_autonomy_index", ("intrinsic", "identified", "introjected", "external")),
                       ("expectancy_value", ("expectancy", "value")), ("flow_state", ("challenge", "skill")),
                       ("goal_gradient", ("progress", "base_motivation", "gradient"))):
        checked = list(dict.fromkeys(x for x, _t, _b in MV_CHECKS[name]))
        if sorted(checked) != sorted(args) or tuple(MV_ARGS[name]) != args:
            fails.append(f"{name} checks {MV_CHECKS[name]}, not each argument of {args}")
    if any(MV_CHECKS[n] for n in MV_SOURCE if n not in MV_CHECKED):
        fails.append("a check in an unchecked fn's transcription")
    vnames = [n for n, _ in error_variants(root)]
    if IP[2:] not in vnames:
        fails.append(f"{IP[2:]} is no BodhError variant in rust-old/src/error.rs")
    try:
        MV_SRC["points"] = mv_band_points()
    except AssertionError as exc:
        return fails + [f"predict_motivation: {exc}"], "-"
    for name, calls in MV_TESTS.items():                    # the model against 1.1.0's own assertions, row or no row
        for texts, pred in calls:
            got = mv_call(name, texts)
            try:
                held = pred(got)
            except TypeError:
                held = False
            if not held:
                fails.append(f"{name}({', '.join(texts)}) = {got!r} fails 1.1.0's test assertion")
    edges_want = {n: list(w) for n, w in MV_EDGES.items()}
    edges_want["BasicNeeds::most_deprived"] += mv_deprived_edge_names()
    pts = []
    for ct, _cut, lower, upper, _pred, _succ, reach in MV_SRC["points"]:
        pts += [f"the greatest reachable mean below {ct}: {lower}",
                f"the least reachable mean at or above {ct}{' (the cut-off itself)' if reach else ''}: {upper}"]
    edges_want["predict_motivation"] = [f"Ok under {v}" for v in MV_BANDS] + pts + edges_want["predict_motivation"]
    T = MV_SRC["texts"]
    edges_want["classify_flow_channel"] += [f"{n} {k}" for n, key in (("challenge", "high_challenge"),
                                                                       ("skill", "high_skill"))
                                            for k in (f"exactly {T[key]}: high", f"one ulp below {T[key]}: low")]
    for name in MV_CHECKED:
        edges_want[name] = mv_check_names(name) + edges_want[name]
    for name, calls in MV_TESTS.items():
        edges_want[name] += [f"the 1.1.0 test call ({', '.join(texts)})" for texts, _p in calls]
    em = {n: UnitEnumRows(MV, n, enums[n], {}, None) for n in MV_ENUMS}
    seen = {}                         # fn → its outcomes ("ok", an E: token; "row", "accepted", "refused" for JSON)
    edges = {}                        # fn's short name → the MV_EDGES names reached
    nonfinite_json, sequence_json = set(), set()
    reads = mapped = 0
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        if "ADR 0002 row 8" in note:
            fails.append(f"line {k}: an ADR 0002 row 8 note, and motivation has no usize: {note[:50]!r}")
        unit = next((m for m in em.values() if fn in m.kind), None)
        if fn in MV_FNS:
            want_cls = MV_FNS[fn][0]
        elif fn in MV_JSON or unit is not None:
            want_cls = "A"
        else:
            fails.append(f"line {k}: {fn} is not a motivation fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        if not (note.startswith(fn + "(") or note.startswith("ADR 0002 row 16: ")):
            fails.append(f"line {k}: the note {note[:50]!r} is not a description of the {fn} call")
        seen.setdefault(fn, set())
        if unit is not None:
            if len(outs) != 1:
                fails.append(f"line {k}: {fn} has {len(outs)} outputs")
                continue
            seen[fn].add("row")
            fails += unit.check(k, fn, ins, outs, note)
            continue
        struct, _, method = fn[len(MV):].rpartition("::")
        if method == "from_json":
            if len(ins) != 1 or not isinstance(ins[0], str) or not ins[0].startswith("s:"):
                fails.append(f"line {k}: from_json takes one s: document, the row gives {ins}")
                continue
            doc = unquote_to_bytes(ins[0][2:])
            want = serde_read(struct, doc)
            reads += 1
            if len(want) != len(outs) or not all(dc_same(a, b) for a, b in zip(want, outs)):
                fails.append(f"line {k}: {fn}({doc[:60]!r}) recorded {outs}, model 2 reads {want}")
            if want == ["E:Deserialize"]:
                seen[fn].add("refused")
                bayan = None
            else:
                seen[fn].add("accepted")
                if doc.lstrip(JSON_WS)[:1] == b"[":
                    sequence_json.add(struct)
                bayan = bayan_refusal(doc)
            if (bayan is not None) != note.startswith("ADR 0002 row 16"):
                fails.append(f"line {k}: {fn}({doc[:60]!r}): bayan's refusal {bayan!r}, the note {note[:40]!r}")
            mapped += bayan is not None
            continue
        if note.startswith("ADR"):
            fails.append(f"line {k}: an ADR 0002 note on {fn}: {note[:40]!r}")
        if method == "to_json":
            seen[fn].add("ok")
            fails += struct_json_fails(k, fields[struct], ins, outs)
            if any(isinstance(x, float) and not is_finite_b(bits(x)) for x in ins):
                nonfinite_json.add(struct)
            continue
        args, why = mv_args(fn, ins, fields)
        if args is None:
            fails.append(f"line {k}: {fn}: the inputs {ins[:8]} are not its shape: {why}")
            continue
        if len(outs) != 1:
            fails.append(f"line {k}: {fn} has {len(outs)} outputs")
            continue
        row = ByRow()
        try:
            want = MV_FNS[fn][2](*args, row)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        except AssertionError as exc:
            fails.append(f"line {k}: {fn}{tuple(ins)}: {exc}")
            continue
        if not dc_same(want, outs[0]):                          # bit for bit, a zero's sign too; any NaN for any NaN
            tok = lambda x: f"f:{bits(x):016x} ({x!r})" if isinstance(x, float) else repr(x)    # noqa: E731
            fails.append(f"line {k}: {fn}{tuple(ins)} = {tok(outs[0])}, the model gives {tok(want)}")
        seen[fn].add(outcome)
        name = fn[len(MV):]
        try:
            edges.setdefault(name, set()).update(mv_edges(name, args, outcome, want, row))
        except AssertionError as exc:
            fails.append(f"line {k}: {fn}{tuple(ins)}: {exc}")
    # Coverage: every fn, each outcome it can have, the edges, the structs' JSON and the enums' rows.
    for fn in list(MV_FNS) + list(MV_JSON) + [f for m in em.values() for f in m.kind]:
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn, (_c, _s, _m, errs) in MV_FNS.items():
        missing = ({"ok"} | errs) - seen.get(fn, set())
        extra = seen.get(fn, set()) - ({"ok"} | errs)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    gap_names = {name: [w for w, _a, _o in items] for name, items in MV_GAPS.items()}
    for name, items in MV_GAPS.items():
        for what, args, outs in items:
            row = ByRow()
            try:
                got, oc = MV_FNS[MV + name][2](*args, row), "ok"
            except Refusal as r:
                got = oc = str(r)
            try:
                reached = mv_edges(name, list(args), oc, got, row)
            except AssertionError as exc:
                reached = {f"(the trace: {exc})"}
            if what not in edges_want.get(name, ()) or what not in reached or not same_tokens(outs, [got]):
                fails.append(f"MV_GAPS' {name}: {what}: the witness {args} gives {got}, reaching {sorted(reached)}")
    for name, whats in edges_want.items():
        for what in whats:
            if what not in edges.get(name, set()) and what not in gap_names.get(name, ()):
                fails.append(f"coverage: no {name} row with {what}")
    for s in MV_STRUCTS:
        if s not in nonfinite_json:
            fails.append(f"coverage: no {s}::to_json row with a non-finite field (written null)")
        for what in ("accepted", "refused"):
            if what not in seen.get(MV + f"{s}::from_json", set()):
                fails.append(f"coverage: {s}::from_json has no {what} row")
        if s not in sequence_json:
            fails.append(f"coverage: {s}::from_json accepts no sequence form")
    for m in em.values():
        fails += m.coverage()
    total = sum(len(w) for w in edges_want.values())
    reached = sum(len(set(w) & edges.get(n, set())) for n, w in edges_want.items())
    gaps = [f"{n}: {w}" for n, ws in gap_names.items() for w in ws if w not in edges.get(n, set())]
    unreachable = [ct for ct, _c, _l, _u, _p, _s, reach in MV_SRC["points"] if not reach]
    read = (f"every fn's text and error.rs's validators, BasicNeeds' and TaskValue's fields, the variants of "
            f"{', '.join(f'{n} ({len(enums[n])})' for n in MV_ENUMS)}, the divisors `{T['sat_div']}` and "
            f"`{T['net_div']}`, the cut-offs {', '.join(T[f'cut {v}'] for v in MV_BANDS[:-1])} (a mean of exactly "
            f"{' or '.join(unreachable) or 'none'} unreachable in binary64), the RAI weights `{T['w_intrinsic']}` and "
            f"`{T['w_external']}`, flow_state's `{T['fs_one']}` and `{T['fs_two']}`, the flow thresholds "
            f"`{T['high_challenge']}` and `{T['high_skill']}`, goal_gradient's [{T['progress_lo']}, "
            f"{T['progress_hi']}) and ε `{T['gg_eps']}` read independently; {reached} of {total} branch points and "
            f"check-order cases reached"
            + (f", {len(gaps)} known gaps not yet ({'; '.join(gaps)})" if gaps else "")
            + f"; {reads + sum(m.reads for m in em.values())} documents re-read by model 2, "
              f"{mapped + sum(m.mapped for m in em.values())} of them bayan's whole-document refusals")
    return fails, read


# social.rs, one fn each, its private validate_impact_exponent too: comparisons by f_cmp on the bit patterns (IEEE
# 754's: false when either side is NaN, −0.0 equal to +0.0), every `+ − × ÷` exact and rounded once in the source's
# association, Rust's unary `-x` a sign flip (neg) binding tighter than `as`, which binds tighter than `*`: `-k *
# group_size as f64` is `(−k) · (group_size as f64)`, `max_conformity * size_effect * unanimity` is `(max_conformity ·
# size_effect) · unanimity`; `usize as f64` rounded once to nearest, ties to even (usize_as_f64: 2^53 + 1 → 2^53, 2^64
# − 1 → 2^64); `math::exp` and `math::powf` MPFR's correctly rounded exp and pow of their binary64 arguments (ADR 0003);
# `RangeInclusive::contains` `lo <= x && x <= hi` by f_cmp (−0.0 inside [0.0, 1.0]). social_from_source matches each
# fn's whole text, signature to closing brace, token for token against rust-old/src (strings blank), error.rs's
# validators, `invalid`, `not_finite` and `finite_result`, and math.rs's exp and powf shims likewise, reading there, as
# LITERAL placeholders, every float literal the model uses: the range bounds, asch_conformity's `1.0`,
# social_impact's `Ok(0.0)`, the impact exponent's upper bound, kelley_attribution's three thresholds,
# fundamental_attribution_error's two `1.0`s, social_comparison_shift's two consistency bounds and its three weights
# (each `match direction` arm named, so the arms are the source's), and the validators' `0.0`s. Each fn's checks
# (validator calls, `validate_impact_exponent(x)?` expanded from that fn's own text, `if !(lo..=hi).contains(&x)`,
# `if x > hi`, `if n == 0 { return Err … }`) are parsed in text order from the transcription (SO_CHECKS), so the
# model's check order is the text's.
# Facts of 1.1.0's text the model keeps (asserted on every row): asch_conformity's exponent is ≤ 0 or −0.0 or −inf,
# never NaN (k finite and positive, group_size as f64 finite), so size_effect lies in [0, 1] and the result is finite:
# no finite_result is needed and none is called; social_impact's `num_sources == 0` returns the literal after both
# validators, so a −0.0 strength with no sources is +0.0 and an invalid argument with no sources is refused;
# powf(N, t) for N ≥ 1 and t in (0, 1] lies in [1, N], so social_impact's product cannot be NaN (finite_result fires
# only on overflow to +inf) and social_impact_diffusion's quotient cannot overflow (it has no finite_result);
# kelley_attribution and fundamental_attribution_error validate no field of CovariationInfo, so NaN, ±inf and values
# outside [0, 1] flow through (a NaN consistency passes `< 0.5` and goes on; inf × (1.0 − 1.0) is NaN);
# social_comparison_shift's raw_diff of two finite abilities is NaN never, ±inf on overflow, and zero only when they are
# equal (x − x is +0.0, −0.0 − +0.0 is −0.0), and the direction check runs before finite_result, so an overflowing
# raw_diff against the direction is InvalidParameter, along it ComputationError; |weight| < 1, so the product
# overflows only when raw_diff does.

SO = "social::"
SO_SRC = {}             # filled by check_social: SO_LITS' and SO_ERROR_LITS' names → their values; "texts" their texts
SO_LIT = ("id", "LITERAL")      # in an SO_SOURCE text, a placeholder for one float literal, read from the source
SO_INFO = ("consensus", "distinctiveness", "consistency")      # CovariationInfo's fields, in the model's order
SO_CONSISTENT = (("Upward", ">="), ("Downward", "<="), ("Lateral", None))  # `let consistent = match direction`, in order
SO_WEIGHTS = ("Upward", "Lateral", "Downward")                  # `let weight = match direction`, in text order
SO_KELLEY = ("Circumstantial", "External", "Internal")          # kelley_attribution's results, in text order
SO_RAISE = 'return Err(BodhError::InvalidParameter("".into(),));'
SO_RAISE_FMT = 'return Err(BodhError::InvalidParameter(alloc::format!("")));'
SO_SOURCE = {  # fn: its whole text as 1.1.0 writes it (strings blank); validate_impact_exponent first (its checks are
    # expanded into its callers')
    "validate_impact_exponent": """fn validate_impact_exponent(exponent: f64) -> Result<()> {
        validate_positive(exponent, "")?;
        if exponent > LITERAL { """ + SO_RAISE_FMT + """ }
        Ok(()) }""",
    "asch_conformity": """pub fn asch_conformity(group_size: usize, unanimity: f64, max_conformity: f64, k: f64,)
            -> Result<f64> {
        validate_finite(unanimity, "")?;
        validate_finite(max_conformity, "")?;
        validate_positive(k, "")?;
        if !(LITERAL..=LITERAL).contains(&unanimity) { """ + SO_RAISE + """ }
        if !(LITERAL..=LITERAL).contains(&max_conformity) { """ + SO_RAISE + """ }
        let size_effect = LITERAL - math::exp(-k * group_size as f64);
        Ok(max_conformity * size_effect * unanimity) }""",
    "social_impact": """pub fn social_impact(source_strength: f64, num_sources: usize, exponent: f64) -> Result<f64> {
        validate_non_negative(source_strength, "")?;
        validate_impact_exponent(exponent)?;
        if num_sources == 0 { return Ok(LITERAL); }
        finite_result(source_strength * math::powf(num_sources as f64, exponent), "",) }""",
    "social_impact_diffusion": """pub fn social_impact_diffusion(total_impact: f64, num_targets: usize, exponent: f64,)
            -> Result<f64> {
        validate_non_negative(total_impact, "")?;
        validate_impact_exponent(exponent)?;
        if num_targets == 0 { """ + SO_RAISE + """ }
        Ok(total_impact / math::powf(num_targets as f64, exponent)) }""",
    "kelley_attribution": """pub fn kelley_attribution(info: &CovariationInfo) -> AttributionType {
        if info.consistency < LITERAL { return AttributionType::""" + SO_KELLEY[0] + """; }
        if info.consensus >= LITERAL && info.distinctiveness >= LITERAL { AttributionType::""" + SO_KELLEY[1] + """ }
        else { AttributionType::""" + SO_KELLEY[2] + """ } }""",
    "fundamental_attribution_error": """pub fn fundamental_attribution_error(info: &CovariationInfo, bias: f64)
            -> Result<CovariationInfo> {
        validate_finite(bias, "")?;
        if !(LITERAL..=LITERAL).contains(&bias) { return Err(BodhError::InvalidParameter("".into())); }
        Ok(CovariationInfo { consensus: info.consensus * (LITERAL - bias),
            distinctiveness: info.distinctiveness * (LITERAL - bias), consistency: info.consistency, }) }""",
    "social_comparison_shift": """pub fn social_comparison_shift(self_ability: f64, other_ability: f64,
            direction: ComparisonDirection,) -> Result<f64> {
        validate_finite(self_ability, "")?;
        validate_finite(other_ability, "")?;
        let raw_diff = other_ability - self_ability;
        let consistent = match direction {"""
                               + "".join(f"ComparisonDirection::{v} => raw_diff {op} LITERAL," if op else
                                         f"ComparisonDirection::{v} => true," for v, op in SO_CONSISTENT) + """};
        if !consistent { """ + SO_RAISE_FMT + """ }
        let weight = match direction {""" + "".join(f"ComparisonDirection::{v} => -LITERAL," for v in SO_WEIGHTS)
                               + """};
        finite_result(weight * raw_diff, "") }""",
}
SO_LITS = {  # fn: the names of its LITERAL placeholders, in text order
    "validate_impact_exponent": ("exponent_hi",),
    "asch_conformity": ("unanimity_lo", "unanimity_hi", "max_lo", "max_hi", "size_one"),
    "social_impact": ("zero_sources",), "social_impact_diffusion": (),
    "kelley_attribution": ("consistency_cut", "consensus_cut", "distinctiveness_cut"),
    "fundamental_attribution_error": ("bias_lo", "bias_hi", "one_consensus", "one_distinctiveness"),
    "social_comparison_shift": tuple(f"consistent {v}" for v, op in SO_CONSISTENT if op)
                               + tuple(f"weight {v}" for v in SO_WEIGHTS),
}
SO_USE = ("use crate::math; use serde::{Deserialize, Serialize}; use crate::error::{BodhError, Result, finite_result, "
          "validate_finite, validate_non_negative, validate_positive,};")
SO_ERROR_SOURCE = {  # error.rs's fns social calls, from `fn` (their `pub(crate)` aside) to the closing brace
    "invalid": """fn invalid(name: &str, requirement: &str, value: f64) -> BodhError {
        BodhError::InvalidParameter(format!("")) }""",
    "validate_finite": """fn validate_finite(value: f64, name: &str) -> Result<()> {
        if value.is_finite() { Ok(()) } else { Err(invalid(name, "", value)) } }""",
    "validate_positive": """fn validate_positive(value: f64, name: &str) -> Result<()> {
        validate_finite(value, name)?;
        if value > LITERAL { Ok(()) } else { Err(invalid(name, "", value)) } }""",
    "validate_non_negative": """fn validate_non_negative(value: f64, name: &str) -> Result<()> {
        validate_finite(value, name)?;
        if value >= LITERAL { Ok(()) } else { Err(invalid(name, "", value)) } }""",
    "not_finite": """fn not_finite(name: &str, value: f64) -> BodhError {
        BodhError::ComputationError(format!("")) }""",
    "finite_result": """fn finite_result(value: f64, name: &str) -> Result<f64> {
        if value.is_finite() { Ok(value) } else { Err(not_finite(name, value)) } }""",
}
SO_ERROR_LITS = {"invalid": (), "validate_finite": (), "validate_positive": ("pos_lo",),
                 "validate_non_negative": ("nn_lo",), "not_finite": (), "finite_result": ()}
SO_MATH_SOURCE = (  # math.rs's shims social calls: exp's and powf's invocations, the macro's fn and its 1- and 2-arg arms
    "std_or_libm!( exp(x) => exp / exp );",
    "std_or_libm!( powf(x, y) => powf / pow );",
    """pub(crate) fn $name($($arg: f64),+) -> f64 { #[cfg(feature = "")] { std_or_libm!(@std $method $($arg),+) }
        #[cfg(not(feature = ""))] { libm::$libm($($arg),+) } }""",
    "(@std $method:ident $x:ident) => { $x.$method() };",
    "(@std $method:ident $x:ident, $y:ident) => { $x.$method($y) };",
)
SO_PUB = {"asch_conformity", "social_impact", "social_impact_diffusion", "kelley_attribution",
          "fundamental_attribution_error", "social_comparison_shift"}
SO_VALIDATORS = {  # a validator call → its atomic tests (test, the bound literal's name), in error.rs's order
    "validate_finite": [("finite", None)],
    "validate_positive": [("finite", None), ("positive", "pos_lo")],
    "validate_non_negative": [("finite", None), ("non-negative", "nn_lo")],
}
SO_CHECKS = {}          # fn: [(argument, test, bound names)] in text order; tests finite, positive, non-negative,
# range ((lo, hi), inclusive), at most (`if x > hi` refused), nonzero (`if n == 0 { return Err … }`)


def so_checks(text, names):
    """The atomic tests of a transcription, in text order (see SO_CHECKS); `names` its LITERALs' names."""
    toks, out = lex(text), []
    lit_at = lambda i: sum(1 for t in toks[:i] if t == SO_LIT)                          # noqa: E731
    for i in range(len(toks) - 1):
        t = toks[i]
        if t[0] == "id" and t[1] in SO_VALIDATORS and toks[i + 1] == ("p", "("):
            assert toks[i + 2][0] == "id" and toks[i + 3:i + 8] == [("p", ","), ("str", ""), ("p", ")"), ("p", "?"),
                                                                    ("p", ";")], toks[i:i + 8]
            out += [(toks[i + 2][1], test, b) for test, b in SO_VALIDATORS[t[1]]]
        elif t == ("id", "validate_impact_exponent") and toks[i - 1] != ("id", "fn"):
            assert toks[i + 1] == ("p", "(") and toks[i + 2][0] == "id" \
                and toks[i + 3:i + 6] == [("p", ")"), ("p", "?"), ("p", ";")], toks[i:i + 6]
            out += [(toks[i + 2][1], test, b) for _x, test, b in SO_CHECKS["validate_impact_exponent"]]
        elif toks[i:i + 4] == [("id", "if"), ("p", "!"), ("p", "("), SO_LIT]:
            assert toks[i + 4:i + 8] == [("p", "."), ("p", "."), ("p", "="), SO_LIT], toks[i:i + 8]
            assert toks[i + 8:i + 13] == [("p", ")"), ("p", "."), ("id", "contains"), ("p", "("), ("p", "&")] \
                and toks[i + 13][0] == "id" and toks[i + 14] == ("p", ")"), toks[i + 8:i + 15]
            n = lit_at(i)
            out.append((toks[i + 13][1], "range", (names[n], names[n + 1])))
        elif t == ("id", "if") and toks[i + 1][0] == "id" and toks[i + 2] == ("p", ">") and toks[i + 3] == SO_LIT:
            assert toks[i + 4:i + 7] == [("p", "{"), ("id", "return"), ("id", "Err")], toks[i:i + 7]
            out.append((toks[i + 1][1], "at most", names[lit_at(i + 3)]))
        elif t == ("id", "if") and toks[i + 1][0] == "id" and toks[i + 2:i + 5] == [("p", "="), ("p", "="),
                                                                                    ("num", "0")]:
            assert toks[i + 5:i + 7] == [("p", "{"), ("id", "return")], toks[i:i + 7]
            if toks[i + 7] == ("id", "Err"):
                out.append((toks[i + 1][1], "nonzero", None))
            else:
                assert toks[i + 7:i + 9] == [("id", "Ok"), ("p", "(")], toks[i:i + 9]
    return out


def social_from_source(root):
    """From rust-old/src/social.rs's library code, with lex: the `use` lines that open it (SO_USE); its items, which must
    be the struct CovariationInfo, the enums AttributionType and ComparisonDirection, no impl, const or static, and
    exactly the fns of SO_SOURCE; each found once and equal token for token to its text, SO_LIT matching one float
    literal, read there; CovariationInfo's fields (struct_fields) and both enums' variants (unit_enum_from_source, no
    table). Also error.rs's `invalid`, `not_finite`, the validators and finite_result, token for token, their bounds
    read, and math.rs's exp and powf shims. Returns (the pub fns, {SO_LITS / SO_ERROR_LITS name: the literal's text},
    the fields, {enum: variants})."""
    toks = library_tokens(root, "social")
    want = lex(SO_USE)
    assert toks[:len(want)] == want, f"the use lines: {' '.join(v for _k, v in toks[:len(want)])}"
    for item in ("const", "static", "trait", "macro_rules", "type", "mod", "unsafe", "impl"):
        assert ("id", item) not in toks, f"a `{item}` in social.rs"
    after = lambda kw: [toks[i + 1][1] for i in range(len(toks) - 1) if toks[i] == ("id", kw)]     # noqa: E731
    assert after("struct") == ["CovariationInfo"], f"the structs {after('struct')}"
    assert after("enum") == ["AttributionType", "ComparisonDirection"], f"the enums {after('enum')}"
    assert sorted(after("fn")) == sorted(SO_SOURCE), f"the fns {after('fn')}"
    pub, lits = pub_fns(toks), {}
    SO_CHECKS.clear()
    for name, text in SO_SOURCE.items():
        _b, e = fn_body(toks, name)
        k = next(i for i in range(len(toks) - 1) if toks[i] == ("id", "fn") and toks[i + 1] == ("id", name))
        k -= toks[k - 1] == ("id", "pub")
        texts = em_match_text(toks, k, e, text, name)
        assert len(texts) == len(SO_LITS[name]), f"{name}: {len(texts)} literals"
        lits.update(zip(SO_LITS[name], texts))
        SO_CHECKS[name] = so_checks(text, SO_LITS[name])
    etoks = library_tokens(root, "error")
    for name, text in SO_ERROR_SOURCE.items():
        _b, e = fn_body(etoks, name)
        k = next(i for i in range(len(etoks) - 1) if etoks[i] == ("id", "fn") and etoks[i + 1] == ("id", name))
        texts = em_match_text(etoks, k, e, text, f"error.rs's {name}")
        assert len(texts) == len(SO_ERROR_LITS[name]), f"error.rs's {name}: {len(texts)} literals"
        lits.update(zip(SO_ERROR_LITS[name], texts))
    mtoks = library_tokens(root, "math")
    for text in SO_MATH_SOURCE:
        pat = lex(text)
        hits = [i for i in range(len(mtoks) - len(pat) + 1) if mtoks[i:i + len(pat)] == pat]
        assert len(hits) == 1, f"math.rs: `{text}` found {len(hits)} times"
    fields = struct_fields(toks, "CovariationInfo")
    enums = {n: unit_enum_from_source(root, "social", n, None)[0] for n in ("AttributionType", "ComparisonDirection")}
    return pub, lits, fields, enums


def so_validate(fn, vals, row):
    """The fn's atomic tests in the text's order (SO_CHECKS); `row.step` names the test, `<argument> <test>`."""
    L = SO_SRC
    for x, test, b in SO_CHECKS[fn]:
        v = vals[x]
        row.step = f"{x} {test}"
        if test == "finite":
            v_finite(v)
        elif test == "positive":
            if not f_cmp(v, ">", L[b]):
                raise Refusal(IP)
        elif test == "non-negative":
            if not f_cmp(v, ">=", L[b]):
                raise Refusal(IP)
        elif test == "range":
            if not (f_cmp(L[b[0]], "<=", v) and f_cmp(v, "<=", L[b[1]])):
                raise Refusal(IP)
        elif test == "at most":
            if f_cmp(v, ">", L[b]):
                raise Refusal(IP)
        elif test == "nonzero":
            if v & U64 == 0:
                raise Refusal(IP)
        else:
            raise AssertionError(f"{fn}: an unknown test {test}")


def so_asch_conformity(n, u, m, k, row):
    """The checks, then 1.1.0's `size_effect = 1.0 - exp((−k) · (group_size as f64))` with the difference rounded once
    (ADR 0002 row 23), and `(max_conformity · size_effect) · unanimity`."""
    so_validate("asch_conformity", {"group_size": n, "unanimity": u, "max_conformity": m, "k": k}, row)
    row.step = "ok"
    nf = usize_as_f64(n)
    arg = ieee_mul(neg(k), nf)
    ex = exp(arg)
    se = one_minus_exp(arg)
    p = ieee_mul(m, se)
    out = ieee_mul(p, u)
    row.info.update(nf=nf, arg=arg, ex=ex, se=se, p=p)
    if arg != arg or f_cmp(arg, ">", 0.0) or not (f_cmp(0.0, "<=", se) and f_cmp(se, "<=", 1.0)) \
            or not is_finite_b(bits(out)):
        raise AssertionError(f"asch_conformity: the exponent {arg!r}, size_effect {se!r} or the result {out!r} left "
                             f"its range")
    return out


def so_social_impact(s, n, e, row):
    """validate_non_negative(source_strength), validate_impact_exponent(exponent), `num_sources == 0` → Ok(the
    literal), then finite_result(`source_strength * powf(num_sources as f64, exponent)`)."""
    so_validate("social_impact", {"source_strength": s, "num_sources": n, "exponent": e}, row)
    if n & U64 == 0:
        row.step = "ok"
        row.info.update(zero=True)
        return SO_SRC["zero_sources"]
    nf = usize_as_f64(n)
    pw = powf(nf, e)
    prod = ieee_mul(s, pw)
    row.info.update(zero=False, nf=nf, pw=pw, prod=prod)
    if not (f_cmp(1.0, "<=", pw) and f_cmp(pw, "<=", nf)) or prod != prod:
        raise AssertionError(f"social_impact: powf {pw!r} outside [1, N] or a NaN product {prod!r}")
    row.step = "finite_result"
    out = finite_result(prod)
    row.step = "ok"
    return out


def so_social_impact_diffusion(t, n, e, row):
    """validate_non_negative(total_impact), validate_impact_exponent(exponent), `num_targets == 0` refused, then
    `total_impact / powf(num_targets as f64, exponent)`; no finite_result."""
    so_validate("social_impact_diffusion", {"total_impact": t, "num_targets": n, "exponent": e}, row)
    row.step = "ok"
    nf = usize_as_f64(n)
    pw = powf(nf, e)
    out = ieee_div(t, pw)
    row.info.update(nf=nf, pw=pw)
    if not (f_cmp(1.0, "<=", pw) and f_cmp(pw, "<=", nf)) or not is_finite_b(bits(out)):
        raise AssertionError(f"social_impact_diffusion: powf {pw!r} outside [1, N] or the quotient {out!r} not finite")
    return out


def so_kelley_attribution(cons, dist, consist, row):
    """`if consistency < 0.5 { Circumstantial }`, then `if consensus >= 0.5 && distinctiveness >= 0.5 { External } else
    { Internal }`, by f_cmp (a NaN fails every comparison)."""
    L = SO_SRC
    if f_cmp(consist, "<", L["consistency_cut"]):
        v = SO_KELLEY[0]
    elif f_cmp(cons, ">=", L["consensus_cut"]) and f_cmp(dist, ">=", L["distinctiveness_cut"]):
        v = SO_KELLEY[1]
    else:
        v = SO_KELLEY[2]
    return f"e:AttributionType.{v}"


def so_fundamental_attribution_error(cons, dist, consist, bias, row):
    """validate_finite(bias), `!(0.0..=1.0).contains(&bias)` refused, then `consensus * (1.0 - bias)`,
    `distinctiveness * (1.0 - bias)` and consistency as it is: [consensus, distinctiveness, consistency]."""
    so_validate("fundamental_attribution_error", {"bias": bias}, row)
    row.step = "ok"
    L = SO_SRC
    fc = ieee_sub(L["one_consensus"], bias)
    fd = ieee_sub(L["one_distinctiveness"], bias)
    row.info.update(fc=fc, fd=fd)
    return [ieee_mul(cons, fc), ieee_mul(dist, fd), consist]


def so_social_comparison_shift(s, o, d, row):
    """Both validate_finite, `raw_diff = other_ability - self_ability`, the direction's consistency test (`>= 0.0`,
    `<= 0.0` or true), then finite_result(`weight * raw_diff`), the weight the arm's negated literal."""
    so_validate("social_comparison_shift", {"self_ability": s, "other_ability": o}, row)
    L = SO_SRC
    raw = ieee_sub(o, s)
    op = dict(SO_CONSISTENT)[d]
    consistent = True if op is None else f_cmp(raw, op, L[f"consistent {d}"])
    row.info.update(raw=raw, consistent=consistent)
    if raw != raw:
        raise AssertionError(f"social_comparison_shift: a NaN raw_diff from finite abilities {s!r}, {o!r}")
    row.step = "direction"
    if not consistent:
        raise Refusal(IP)
    w = neg(L[f"weight {d}"])
    shift = ieee_mul(w, raw)
    row.info.update(w=w, shift=shift)
    row.step = "finite_result"
    out = finite_result(shift)
    row.step = "ok"
    return out


SO_FNS = {  # fn: (class, input shape, model, the error variants it can return); shapes: u a usize, f an f64, I
    # CovariationInfo's three fields in declaration order (read from the source), d a ComparisonDirection
    SO + "asch_conformity": ("C", "ufff", so_asch_conformity, {IP}),
    SO + "social_impact": ("C", "fuf", so_social_impact, {IP, CE}),
    SO + "social_impact_diffusion": ("C", "fuf", so_social_impact_diffusion, {IP}),
    SO + "kelley_attribution": ("A", "I", so_kelley_attribution, set()),
    SO + "fundamental_attribution_error": ("B", "If", so_fundamental_attribution_error, {IP}),
    SO + "social_comparison_shift": ("B", "ffd", so_social_comparison_shift, {IP, CE}),
}
SO_JSON = {SO + "CovariationInfo::to_json": "A", SO + "CovariationInfo::from_json": "A"}
SO_ENUMS = ("AttributionType", "ComparisonDirection")
SO_ARGS = {  # fn: its arguments' names, in the model's order (also the signature's, CovariationInfo's fields aside)
    "asch_conformity": ("group_size", "unanimity", "max_conformity", "k"),
    "social_impact": ("source_strength", "num_sources", "exponent"),
    "social_impact_diffusion": ("total_impact", "num_targets", "exponent"),
    "kelley_attribution": SO_INFO, "fundamental_attribution_error": SO_INFO + ("bias",),
    "social_comparison_shift": ("self_ability", "other_ability", "direction"),
}
SO_USIZE = {"asch_conformity": "group_size", "social_impact": "num_sources", "social_impact_diffusion": "num_targets"}
SO_CHECKED = ("asch_conformity", "social_impact", "social_impact_diffusion", "fundamental_attribution_error",
              "social_comparison_shift")
SO_TESTS = {  # fn: 1.1.0's own test calls (social.rs's mod tests), each with its assertion on the result; an int is a
    # usize, a text a float literal, a capitalised word a ComparisonDirection; CovariationInfo in SO_INFO's order
    "asch_conformity": [
        ((3, "1.0", "0.37", "0.3"), lambda o: o > so_call("asch_conformity", (1, "1.0", "0.37", "0.3"))),
        ((1, "1.0", "0.37", "0.3"), lambda o: o < so_call("asch_conformity", (3, "1.0", "0.37", "0.3"))),
        ((5, "1.0", "0.37", "0.3"), lambda o: abs(so_call("asch_conformity", (20, "1.0", "0.37", "0.3")) - o) < 0.1),
        ((20, "1.0", "0.37", "0.3"), lambda o: abs(o - so_call("asch_conformity", (5, "1.0", "0.37", "0.3"))) < 0.1),
        ((5, "0.5", "0.37", "0.3"), lambda o: o < so_call("asch_conformity", (5, "1.0", "0.37", "0.3"))),
        ((0, "1.0", "0.37", "0.3"), lambda o: abs(o) < 1e-10),
        ((4, "1.0", "0.37", "0.3"), lambda o: 0.2 < o < 0.37)],
    "social_impact": [
        (("10.0", 4, "0.5"), lambda o: abs(o - 20.0) < 1e-10), (("10.0", 0, "0.5"), lambda o: abs(o) < 1e-10),
        (("1.0", 3, "0.5"), lambda o: o - so_call("social_impact", ("1.0", 1, "0.5"))
         > so_call("social_impact", ("1.0", 10, "0.5")) - so_call("social_impact", ("1.0", 8, "0.5"))),
        (("1.0", 1, "0.5"), lambda o: isinstance(o, float)), (("1.0", 8, "0.5"), lambda o: isinstance(o, float)),
        (("1.0", 10, "0.5"), lambda o: isinstance(o, float)),
        (("1.0", 4, "-2.0"), lambda o: o == IP), (("1.0", 4, "1.5"), lambda o: o == IP),
        (("-1.0", 4, "0.5"), lambda o: o == IP)],
    "social_impact_diffusion": [  # test_social_impact_diffusion's total is social_impact(10.0, 4, 0.5) = 20.0 exactly
        (("20.0", 1, "0.5"), lambda o: o > so_call("social_impact_diffusion", ("20.0", 4, "0.5"))),
        (("20.0", 4, "0.5"), lambda o: abs(o - 10.0) < 1e-12), (("20.0", 4, "0.0"), lambda o: o == IP)],
    "kelley_attribution": [
        (("0.9", "0.9", "0.9"), lambda o: o == "e:AttributionType.External"),
        (("0.1", "0.1", "0.9"), lambda o: o == "e:AttributionType.Internal"),
        (("0.9", "0.9", "0.1"), lambda o: o == "e:AttributionType.Circumstantial"),
        (("0.1", "0.9", "0.1"), lambda o: o == "e:AttributionType.Circumstantial")],
    "fundamental_attribution_error": [
        (("0.9", "0.9", "0.9", "1.0"), lambda o: so_kelley_attribution(*o, ByRow()) == "e:AttributionType.Internal"),
        (("0.9", "0.9", "0.9", "0.0"), lambda o: abs(o[0] - 0.9) < 1e-10)],
    "social_comparison_shift": [
        (("5.0", "8.0", "Upward"), lambda o: o < 0.0), (("5.0", "3.0", "Downward"), lambda o: o > 0.0),
        (("5.0", "5.0", "Lateral"), lambda o: abs(o) < 1e-10), (("5.0", "3.0", "Upward"), lambda o: o == IP),
        (("3.0", "5.0", "Downward"), lambda o: o == IP), (("5.0", "3.0", "Lateral"), lambda o: isinstance(o, float))],
}


def so_value(t):
    """A SO_TESTS argument as the model takes it."""
    if isinstance(t, int):
        return t
    if t[:1].isalpha():
        return t
    return neg(lit_f64(t[1:])) if t.startswith("-") else lit_f64(t)


def so_call(name, texts):
    """The model's result (or refusal token) on a SO_TESTS argument list."""
    try:
        return SO_FNS[SO + name][2](*[so_value(t) for t in texts], ByRow())
    except Refusal as r:
        return str(r)


def so_check_names(fn):
    """The refusal, boundary and check-order names of a fn's atomic tests (SO_CHECKS): each test refusing with a later
    test of another argument failing too, and each such pair whose argument comes earlier in the signature."""
    out, checks, T = [], SO_CHECKS[fn], SO_SRC["texts"]
    for x, test, b in checks:
        if test == "finite":
            out += [f"{x} {k} refused" for k in EM_KINDS]
        elif test == "positive":
            out += [f"{x} +0.0 refused", f"{x} -0.0 refused", f"{x} < 0 refused", f"{x} the least subnormal accepted"]
        elif test == "non-negative":
            out += [f"{x} < 0 refused", f"{x} the greatest negative subnormal refused", f"{x} -0.0 accepted",
                    f"{x} +0.0 accepted"]
        elif test == "range":
            lt, ht = T[b[0]], T[b[1]]
            out += [f"{x} < {lt} refused", f"{x} one ulp below {lt} refused", f"{x} exactly {lt} accepted",
                    f"{x} one ulp above {lt} accepted", f"{x} one ulp below {ht} accepted",
                    f"{x} exactly {ht} accepted", f"{x} one ulp above {ht} refused", f"{x} > {ht} refused"]
            if bits(SO_SRC[b[0]]) == 0:
                out.append(f"{x} -0.0 accepted")
        elif test == "at most":
            ht = T[b]
            out += [f"{x} exactly {ht} accepted", f"{x} one ulp below {ht} accepted", f"{x} one ulp above {ht} refused",
                    f"{x} > {ht} refused"]
        elif test == "nonzero":
            out.append(f"{x} 0 refused")
    order = SO_ARGS[fn]
    for i, (x, t, _b) in enumerate(checks):
        later = [(y, u) for y, u, _c in checks[i + 1:] if y != x]
        out += [f"refused by {x} {t} with a later check failing"] if later else []
        out += [f"refused by {x} {t} before {y} {u}, which fails too" for y, u in later
                if order.index(y) < order.index(x)]
    return list(dict.fromkeys(out))


def so_fails(test, b, v):
    """Whether atomic test `test` refuses v on its own (a sign, range or bound test only on a finite v)."""
    L = SO_SRC
    if test == "nonzero":
        return v & U64 == 0
    if test == "finite":
        return not is_finite_b(bits(v))
    if not is_finite_b(bits(v)):
        return False
    if test == "positive":
        return not f_cmp(v, ">", L[b])
    if test == "non-negative":
        return not f_cmp(v, ">=", L[b])
    if test == "range":
        return not (f_cmp(L[b[0]], "<=", v) and f_cmp(v, "<=", L[b[1]]))
    return f_cmp(v, ">", L[b])


def so_check_edges(fn, vals, outcome, row):
    """The so_check_names one row reaches."""
    e, checks, T, L = set(), SO_CHECKS[fn], SO_SRC["texts"], SO_SRC
    steps = [f"{y} {u}" for y, u, _b in checks]
    if outcome == "ok" or row.step not in steps:
        if outcome != "ok" and row.step in (None, "ok"):
            raise AssertionError(f"{fn} refused {outcome} outside its checks")
        for x, test, b in checks:
            v = vals[x]
            if test == "positive" and bits(v) == 1:
                e.add(f"{x} the least subnormal accepted")
            elif test == "non-negative":
                e.add({SIGN: f"{x} -0.0 accepted", 0: f"{x} +0.0 accepted"}.get(bits(v), ""))
            elif test == "range":
                lt, ht = T[b[0]], T[b[1]]
                e.add({bits(L[b[0]]): f"{x} exactly {lt} accepted", bits(mv_next(L[b[0]], True)): f"{x} one ulp above "
                       f"{lt} accepted", bits(mv_next(L[b[1]], False)): f"{x} one ulp below {ht} accepted",
                       bits(L[b[1]]): f"{x} exactly {ht} accepted"}.get(bits(v), ""))
                if bits(L[b[0]]) == 0 and bits(v) == SIGN:
                    e.add(f"{x} -0.0 accepted")
            elif test == "at most":
                ht = T[b]
                e.add({bits(L[b]): f"{x} exactly {ht} accepted",
                       bits(mv_next(L[b], False)): f"{x} one ulp below {ht} accepted"}.get(bits(v), ""))
        e.discard("")
        return e
    x, test = row.step.split(" ", 1)
    v = vals[x]
    b = next(c for y, u, c in checks if (y, u) == (x, test))
    if test == "finite":
        e.add(f"{x} {em_field_kind(v)} refused")
    elif test == "positive":
        e.add({0: f"{x} +0.0 refused", SIGN: f"{x} -0.0 refused"}.get(bits(v), f"{x} < 0 refused"))
    elif test == "non-negative":
        e.add(f"{x} < 0 refused")
        if bits(v) == SIGN | 1:
            e.add(f"{x} the greatest negative subnormal refused")
    elif test == "range":
        lt, ht = T[b[0]], T[b[1]]
        if f_cmp(v, "<", L[b[0]]):
            e.add(f"{x} < {lt} refused")
            if bits(v) == bits(mv_next(L[b[0]], False)):
                e.add(f"{x} one ulp below {lt} refused")
        else:
            e.add(f"{x} > {ht} refused")
            if bits(v) == bits(mv_next(L[b[1]], True)):
                e.add(f"{x} one ulp above {ht} refused")
    elif test == "at most":
        e.add(f"{x} > {T[b]} refused")
        if bits(v) == bits(mv_next(L[b], True)):
            e.add(f"{x} one ulp above {T[b]} refused")
    elif test == "nonzero":
        e.add(f"{x} 0 refused")
    at, order = steps.index(row.step), SO_ARGS[fn]
    for y, u, c in checks[at + 1:]:
        if y != x and so_fails(u, c, vals[y]):
            e.add(f"refused by {x} {test} with a later check failing")
            if order.index(y) < order.index(x):
                e.add(f"refused by {x} {test} before {y} {u}, which fails too")
    return e


def so_trunc(n):
    """A mis-port's `usize as f64`: n truncated to 53 significant bits (toward zero), not rounded to nearest."""
    n &= U64
    cut = max(n.bit_length() - 53, 0)
    return float((n >> cut) << cut)


def so_usize_names(x, zero_ok):
    return [f"{x} 0"] * zero_ok + [f"{x} 1", f"{x} rounded by `as f64`, and a truncating conversion changes the result", f"{x} 2^53: `as f64` exact", f"{x} 2^53 + 1: `as f64` ties to even, 2^53",
            f"{x} past 2^53, `as f64` inexact", f"{x} 2^63 - 1: `as f64` rounds up to 2^63", f"{x} 2^63",
            f"{x} 2^64 - 1: `as f64` rounds up to 2^64"]


def so_usize_edges(x, n):
    n &= U64
    nf = usize_as_f64(n)
    e = {0: f"{x} 0", 1: f"{x} 1", 1 << 53: f"{x} 2^53: `as f64` exact",
         (1 << 53) + 1: f"{x} 2^53 + 1: `as f64` ties to even, 2^53", (1 << 63) - 1: f"{x} 2^63 - 1: `as f64` rounds up "
         f"to 2^63", 1 << 63: f"{x} 2^63", U64: f"{x} 2^64 - 1: `as f64` rounds up to 2^64"}.get(n)
    out = {e} if e else set()
    if Fraction(nf) != n:
        out.add(f"{x} past 2^53, `as f64` inexact")
    if n == (1 << 53) + 1 and nf != float(1 << 53) or n == U64 and nf != 2.0 ** 64 \
            or n == (1 << 63) - 1 and nf != 2.0 ** 63:
        raise AssertionError(f"usize_as_f64({n}) = {nf!r}")
    return out


def so_pow_exact(nf, e, pw):
    """Whether powf(nf, e) = pw is exact (nf^e representable), for nf ≥ 1 and e in (0, 1]: e = m / 2^j, so pw^(2^j) =
    nf^m; checked directly for j ≤ 6, and for a power of two nf = 2^a as a · m ≡ 0 (mod 2^j)."""
    q = Fraction(e)
    m, den = q.numerator, q.denominator
    j = den.bit_length() - 1
    a = Fraction(nf)
    if a.denominator == 1 and a.numerator & (a.numerator - 1) == 0:
        return (a.numerator.bit_length() - 1) * m % den == 0
    if j <= 6 and a.denominator == 1 and a.numerator < 1 << 70:
        return Fraction(pw) ** den == a ** m
    return False


SO_K_CLASSES = ("low", "high", "NaN")


def so_kclass(x, cut):
    return "NaN" if x != x else "low" if f_cmp(x, "<", cut) else "high"


def so_kelley_names():
    """kelley_attribution's edge names: each class of the three fields (below the threshold, at or above it, NaN),
    with the variant the model gives on a witness, and the thresholds' boundary names."""
    L, T = SO_SRC, SO_SRC["texts"]
    names = []
    wit = {"low": lambda c: mv_next(c, False), "high": lambda c: c, "NaN": lambda c: math.nan}
    for cc, ca, cd in itertools.product(SO_K_CLASSES, repeat=3):
        args = (wit[ca](L["consensus_cut"]), wit[cd](L["distinctiveness_cut"]), wit[cc](L["consistency_cut"]))
        v = so_kelley_attribution(*args, ByRow())[len("e:AttributionType."):]
        names.append(f"consistency {cc}, consensus {ca}, distinctiveness {cd}: {v}")
    ct, at, dt = T["consistency_cut"], T["consensus_cut"], T["distinctiveness_cut"]
    names += [f"consistency one ulp below {ct}: Circumstantial", f"consistency exactly {ct}: not Circumstantial",
              f"consensus exactly {at}, the others high: External",
              f"consensus one ulp below {at}, the others high: Internal",
              f"distinctiveness exactly {dt}, the others high: External",
              f"distinctiveness one ulp below {dt}, the others high: Internal",
              "consistency -0.0: Circumstantial", "consistency -inf: Circumstantial",
              "consistency +inf, the others high: External", "consensus +inf, distinctiveness -inf: Internal"]
    return names


SO_DIRS = ("Upward", "Lateral", "Downward")
SO_ZEROS = ((0, "+0.0"), (SIGN, "-0.0"))


def so_shift_names():
    """social_comparison_shift's direction names, for the arms read (SO_CONSISTENT)."""
    names = []
    for d, op in SO_CONSISTENT:
        for sb, st in SO_ZEROS:
            for ob, ot in SO_ZEROS:
                raw = ieee_sub(from_bits(ob), from_bits(sb))
                out = ieee_mul(neg(SO_SRC[f"weight {d}"]), raw)
                names.append(f"{d}, self {st}, other {ot}: raw {'-' if bits(raw) else '+'}0.0, "
                             f"{'-' if bits(out) else '+'}0.0")
        names.append(f"{d}, equal nonzero abilities: raw +0.0, {'-' if bits(neg(SO_SRC[f'weight {d}'])) else '+'}0.0")
        up_ok = op in (None, ">=")
        down_ok = op in (None, "<=")
        names += [f"{d}, other > self: {'Ok' if up_ok else 'refused'}", f"{d}, other < self: "
                  f"{'Ok' if down_ok else 'refused'}",
                  f"{d}, other one ulp above self: {'Ok' if up_ok else 'refused'}",
                  f"{d}, other one ulp below self: {'Ok' if down_ok else 'refused'}",
                  f"{d}, raw_diff +inf: {'ComputationError' if up_ok else 'InvalidParameter (the direction first)'}",
                  f"{d}, raw_diff -inf: {'ComputationError' if down_ok else 'InvalidParameter (the direction first)'}"]
    return names


SO_EDGES = {  # fn: the branch points the rows must reach (so_edges' names); the check names (so_check_names), the usize
    # names, kelley_attribution's classes, the comparison's direction names and the 1.1.0 test calls are added by
    # check_social from the source read
    "asch_conformity": [
        "group_size 0: the exponent -0.0, exp 1, size_effect +0.0", "a -0.0 result",
        "a +0.0 result from a nonzero group (unanimity or max_conformity ±0.0)",
        "a nonzero exponent whose exp rounds to 1: size_effect k × n itself", "0 < exp < 1 (normal)",
        "exp underflows to a subnormal", "exp underflows to +0.0 (a finite exponent): size_effect 1",
        "the exponent overflows to -inf: size_effect 1", "size_effect rounds to 1 with exp > 0",
        "cancellation: 1.0 - exp differs from -expm1, by more than 2^20 ulp", "-k × n rounds",
        "unanimity 1 and max_conformity 1: size_effect itself",
        "the order matters: (max × size) × unanimity differs from max × (size × unanimity)",
        "the order matters: (max × size) × unanimity differs from (max × unanimity) × size",
        "a subnormal result", "nonzero factors whose product underflows to ±0.0",
        "the exponent's exact value is not -k·n (a rounded group size)"],
    "social_impact": [
        "num_sources 0: Ok(+0.0), the literal", "num_sources 0, source_strength -0.0: +0.0, not -0.0",
        "num_sources 0 with a refused source_strength: refused, not Ok(0.0)",
        "num_sources 0 with a refused exponent: refused, not Ok(0.0)",
        "num_sources 1: the strength exactly", "exponent 1: N exactly", "powf exact, N > 1, exponent < 1",
        "powf inexact", "source_strength -0.0, N ≥ 1: -0.0", "source_strength +0.0, N ≥ 1: +0.0",
        "the product overflows: ComputationError (finite_result)",
        "the product overflows with exponent 1 (s × N): ComputationError", "a product in [2^1023, f64::MAX]: Ok",
        "the product rounds", "a subnormal product", "the least subnormal exponent: powf rounds to 1 (N > 1)",
        "exponent one ulp below 1: powf(N, t) is not N (N > 1)",
        "powf(N, t) differs from exp(t · ln N)"],
    "social_impact_diffusion": [
        "num_targets 1: total_impact exactly", "exponent 1: total_impact ÷ N",
        "total_impact -0.0: -0.0", "total_impact +0.0: +0.0", "the quotient rounds", "an exact quotient, N > 1",
        "the quotient underflows to a subnormal", "a nonzero quotient that underflows to +0.0",
        "total_impact f64::MAX: finite", "the least subnormal exponent: total_impact exactly (N > 1)",
        "exponent one ulp below 1: powf(N, t) is not N (N > 1)",
        "÷ powf(N, t) differs from × powf(N, -t)", "powf(N, t) differs from exp(t · ln N)"],
    "kelley_attribution": [],
    "fundamental_attribution_error": [
        "bias +0.0: the fields unchanged", "bias -0.0: the fields unchanged", "bias 1: a positive field +0.0",
        "bias 1: a negative field -0.0", "bias 1: an infinite field NaN (inf × +0.0)",
        "an infinite field, bias < 1: ±inf", "a NaN field: NaN", "consistency NaN: passed through",
        "consistency ±inf: passed through", "consistency -0.0: passed through",
        "consistency outside [0, 1]: passed through", "a field outside [0, 1] (no clamp)", "a -0.0 field: -0.0",
        "1.0 - bias rounds", "1.0 - bias absorbs a nonzero bias: unchanged", "bias one ulp below 1: the factor 2^-53",
        "the product rounds", "a subnormal product", "a nonzero product that underflows to ±0.0",
        "x × (1.0 - bias) differs from x - x × bias"],
    "social_comparison_shift": [
        "raw_diff rounds", "the shift rounds", "a subnormal shift", "a nonzero shift that underflows to ±0.0",
        "the greatest raw_diffs (≥ 2^1023): a finite shift",
        "the order matters: w × (o - s) differs from w × o - w × s"],
}
_SO_NAN, _SO_INF = math.nan, math.inf
SO_GAPS = {}  # fn: [(a branch point worth a row that the corpus does not reach yet, a witness: the model's
# arguments in SO_ARGS' order, its outputs)]; reported, not failed; check_social runs each witness through the
# model. None now: the 14 it listed are rows of the corpus, and required.


def so_edges(name, args, outcome, want, row):
    """The SO_EDGES names (and the generated ones) one row reaches, from the model's trace (`row.step`, `row.info`)."""
    vals = dict(zip(SO_ARGS[name], args))
    e = so_check_edges(name, vals, outcome, row) if name in SO_CHECKED else set()
    for texts, _pred in SO_TESTS.get(name, ()):
        tv = [so_value(t) for t in texts]
        if len(tv) == len(args) and all(bits(a) == bits(b) if isinstance(a, float) else a == b
                                        for a, b in zip(tv, args)):
            e.add(f"the 1.1.0 test call ({', '.join(str(t) for t in texts)})")
    info, L, MAX = row.info, SO_SRC, STD[("f64", "MAX")]
    finite = lambda *xs: all(is_finite_b(bits(x)) for x in xs)                     # noqa: E731
    sub = em_subnormal
    big = Fraction(2) ** 1023
    if name == "social_impact" and outcome != "ok" and args[1] & U64 == 0 and row.step != "finite_result":
        e.add(f"num_sources 0 with a refused {row.step.split(' ')[0]}: refused, not Ok(0.0)")
    if name == "social_impact" and outcome == CE:
        e.add("the product overflows: ComputationError (finite_result)")
        if math.isinf(row.info["prod"]) and bits(args[2]) == bits(1.0):
            e.add("the product overflows with exponent 1 (s × N): ComputationError")
    if name == "social_comparison_shift" and "raw" in info:
        s, o, d = args
        raw = info["raw"]
        verdict = {"ok": "Ok", IP: "refused", CE: "ComputationError"}[outcome]
        if outcome == IP and row.step == "direction":
            if math.isinf(raw):
                e.add(f"{d}, raw_diff {'-' if raw < 0 else '+'}inf: InvalidParameter (the direction first)")
            verdict = "refused"
        if outcome == CE:
            e.add(f"{d}, raw_diff {'-' if raw < 0 else '+'}inf: ComputationError")
        if f_cmp(o, ">", s):
            e.add(f"{d}, other > self: {verdict}" if verdict != "ComputationError" else "")
            if bits(o) == bits(mv_next(s, True)):
                e.add(f"{d}, other one ulp above self: {verdict}")
        elif f_cmp(o, "<", s):
            e.add(f"{d}, other < self: {verdict}" if verdict != "ComputationError" else "")
            if bits(o) == bits(mv_next(s, False)):
                e.add(f"{d}, other one ulp below self: {verdict}")
        if outcome == "ok":
            if s == 0.0 and o == 0.0:
                e.add(f"{d}, self {'-' if bits(s) else '+'}0.0, other {'-' if bits(o) else '+'}0.0: raw "
                      f"{'-' if bits(raw) else '+'}0.0, {'-' if bits(want) else '+'}0.0")
            elif f_cmp(s, "==", o):
                e.add(f"{d}, equal nonzero abilities: raw {'-' if bits(raw) else '+'}0.0, {'-' if bits(want) else '+'}0.0")
    e.discard("")
    if outcome != "ok":
        return e
    if name in SO_USIZE:
        e |= so_usize_edges(SO_USIZE[name], args[1] if name != "asch_conformity" else args[0])
    if name == "asch_conformity":
        n, u, m, k = args
        nf, arg, ex, se, p = (info[x] for x in ("nf", "arg", "ex", "se", "p"))
        if n & U64 == 0 and bits(arg) == SIGN and bits(ex) == bits(1.0) and bits(se) == 0:
            e.add("group_size 0: the exponent -0.0, exp 1, size_effect +0.0")
        if bits(want) == SIGN:
            e.add("a -0.0 result")
        if bits(want) == 0 and n & U64 != 0 and (u == 0.0 or m == 0.0):
            e.add("a +0.0 result from a nonzero group (unanimity or max_conformity ±0.0)")
        if f_cmp(arg, "<", 0.0) and bits(ex) == bits(1.0) and bits(se) == bits(neg(arg)):
            e.add("a nonzero exponent whose exp rounds to 1: size_effect k × n itself")
        if f_cmp(ex, "<", 1.0) and is_normal_b(bits(ex)):
            e.add("0 < exp < 1 (normal)")
        if sub(ex):
            e.add("exp underflows to a subnormal")
        if ex == 0.0 and finite(arg):
            e.add("exp underflows to +0.0 (a finite exponent): size_effect 1")
        if arg == -math.inf:
            e.add("the exponent overflows to -inf: size_effect 1")
        if bits(se) == bits(1.0) and f_cmp(ex, ">", 0.0):
            e.add("size_effect rounds to 1 with exp > 0")
        if abs(bits(ieee_sub(SO_SRC["size_one"], ex)) - bits(se)) > 1 << 20:
            e.add("cancellation: 1.0 - exp differs from -expm1, by more than 2^20 ulp")
        if finite(arg) and arg != 0.0 and Fraction(arg) != -Fraction(k) * Fraction(nf):
            e.add("-k × n rounds")
        if finite(arg) and Fraction(nf) != n & U64 and Fraction(arg) != -Fraction(k) * (n & U64):
            e.add("the exponent's exact value is not -k·n (a rounded group size)")
        if bits(u) == bits(1.0) and bits(m) == bits(1.0) and bits(want) == bits(se):
            e.add("unanimity 1 and max_conformity 1: size_effect itself")
        if not same(ieee_mul(m, ieee_mul(se, u)), want):
            e.add("the order matters: (max × size) × unanimity differs from max × (size × unanimity)")
        if not same(ieee_mul(ieee_mul(m, u), se), want):
            e.add("the order matters: (max × size) × unanimity differs from (max × unanimity) × size")
        if bits(so_trunc(n)) != bits(nf):
            alt = ieee_mul(ieee_mul(m, one_minus_exp(ieee_mul(neg(k), so_trunc(n)))), u)
            if not same(alt, want):
                e.add("group_size rounded by `as f64`, and a truncating conversion changes the result")
        if sub(want):
            e.add("a subnormal result")
        if want == 0.0 and m != 0.0 and se != 0.0 and u != 0.0:
            e.add("nonzero factors whose product underflows to ±0.0")
    elif name == "social_impact":
        s, n, ex_ = args
        if info["zero"]:
            if bits(want) == bits(L["zero_sources"]) == 0:
                e.add("num_sources 0: Ok(+0.0), the literal")
            if bits(s) == SIGN and bits(want) == 0:
                e.add("num_sources 0, source_strength -0.0: +0.0, not -0.0")
            return e
        nf, pw = info["nf"], info["pw"]
        if bits(pw) == bits(1.0) and n & U64 == 1 and bits(want) == bits(s):
            e.add("num_sources 1: the strength exactly")
        if bits(ex_) == bits(1.0) and bits(pw) == bits(nf) and n & U64 > 1:
            e.add("exponent 1: N exactly")
        if n & U64 > 1 and f_cmp(ex_, "<", 1.0):
            e.add("powf exact, N > 1, exponent < 1" if so_pow_exact(nf, ex_, pw) else "powf inexact")
        if bits(s) == SIGN:
            e.add("source_strength -0.0, N ≥ 1: -0.0" if bits(want) == SIGN else "")
        if bits(s) == 0:
            e.add("source_strength +0.0, N ≥ 1: +0.0" if bits(want) == 0 else "")
        if Fraction(want) >= big:
            e.add("a product in [2^1023, f64::MAX]: Ok")
        if Fraction(want) != Fraction(s) * Fraction(pw):
            e.add("the product rounds")
        if sub(want):
            e.add("a subnormal product")
        if bits(ex_) == 1 and n & U64 > 1 and bits(pw) == bits(1.0):
            e.add("the least subnormal exponent: powf rounds to 1 (N > 1)")
        if bits(ex_) == bits(1.0) - 1 and n & U64 > 1 and bits(pw) != bits(nf):
            e.add("exponent one ulp below 1: powf(N, t) is not N (N > 1)")
        if bits(exp(ieee_mul(ex_, ln(nf)))) != bits(pw):
            e.add("powf(N, t) differs from exp(t · ln N)")
        if bits(so_trunc(n)) != bits(nf) and not same(finite_result(ieee_mul(s, powf(so_trunc(n), ex_))), want):
            e.add("num_sources rounded by `as f64`, and a truncating conversion changes the result")
    elif name == "social_impact_diffusion":
        t, n, ex_ = args
        nf, pw = info["nf"], info["pw"]
        if n & U64 == 1 and bits(want) == bits(t):
            e.add("num_targets 1: total_impact exactly")
        if bits(ex_) == bits(1.0) and n & U64 > 1 and bits(want) == bits(ieee_div(t, nf)):
            e.add("exponent 1: total_impact ÷ N")
        if bits(t) == SIGN:
            e.add("total_impact -0.0: -0.0" if bits(want) == SIGN else "")
        if bits(t) == 0:
            e.add("total_impact +0.0: +0.0" if bits(want) == 0 else "")
        if t != 0.0 and n & U64 > 1:
            e.add("the quotient rounds" if Fraction(want) != Fraction(t) / Fraction(pw) else "an exact quotient, N > 1")
        if sub(want):
            e.add("the quotient underflows to a subnormal")
        if t != 0.0 and want == 0.0:
            e.add("a nonzero quotient that underflows to +0.0")
        if t == MAX:
            e.add("total_impact f64::MAX: finite")
        if bits(ex_) == 1 and n & U64 > 1 and bits(want) == bits(t):
            e.add("the least subnormal exponent: total_impact exactly (N > 1)")
        if bits(ex_) == bits(1.0) - 1 and n & U64 > 1 and bits(pw) != bits(nf):
            e.add("exponent one ulp below 1: powf(N, t) is not N (N > 1)")
        if not same(ieee_mul(t, powf(nf, neg(ex_))), want):
            e.add("÷ powf(N, t) differs from × powf(N, -t)")
        if bits(exp(ieee_mul(ex_, ln(nf)))) != bits(pw):
            e.add("powf(N, t) differs from exp(t · ln N)")
        if bits(so_trunc(n)) != bits(nf) and not same(ieee_div(t, powf(so_trunc(n), ex_)), want):
            e.add("num_targets rounded by `as f64`, and a truncating conversion changes the result")
    elif name == "kelley_attribution":
        cons, dist, consist = args
        v = want[len("e:AttributionType."):]
        cuts = (L["consistency_cut"], L["consensus_cut"], L["distinctiveness_cut"])
        cc, ca, cd = (so_kclass(x, c) for x, c in zip((consist, cons, dist), cuts))
        e.add(f"consistency {cc}, consensus {ca}, distinctiveness {cd}: {v}")
        T = L["texts"]
        ct, at, dt = T["consistency_cut"], T["consensus_cut"], T["distinctiveness_cut"]
        if bits(consist) == bits(mv_next(cuts[0], False)) and v == "Circumstantial":
            e.add(f"consistency one ulp below {ct}: Circumstantial")
        if bits(consist) == bits(cuts[0]) and v != "Circumstantial":
            e.add(f"consistency exactly {ct}: not Circumstantial")
        if cc == "high" and cd == "high":
            if bits(cons) == bits(cuts[1]) and v == "External":
                e.add(f"consensus exactly {at}, the others high: External")
            if bits(cons) == bits(mv_next(cuts[1], False)) and v == "Internal":
                e.add(f"consensus one ulp below {at}, the others high: Internal")
        if cc == "high" and ca == "high":
            if bits(dist) == bits(cuts[2]) and v == "External":
                e.add(f"distinctiveness exactly {dt}, the others high: External")
            if bits(dist) == bits(mv_next(cuts[2], False)) and v == "Internal":
                e.add(f"distinctiveness one ulp below {dt}, the others high: Internal")
        if bits(consist) == SIGN and v == "Circumstantial":
            e.add("consistency -0.0: Circumstantial")
        if consist == -math.inf and v == "Circumstantial":
            e.add("consistency -inf: Circumstantial")
        if consist == math.inf and ca == cd == "high" and v == "External":
            e.add("consistency +inf, the others high: External")
        if cons == math.inf and dist == -math.inf and v == "Internal":
            e.add("consensus +inf, distinctiveness -inf: Internal")
    elif name == "fundamental_attribution_error":
        cons, dist, consist, bias = args
        fc, fd = info["fc"], info["fd"]
        outs = want
        pairs = ((cons, fc, outs[0]), (dist, fd, outs[1]))
        if bits(bias) == 0 and all(same(x, y) for x, _f, y in pairs):
            e.add("bias +0.0: the fields unchanged")
        if bits(bias) == SIGN and all(same(x, y) for x, _f, y in pairs):
            e.add("bias -0.0: the fields unchanged")
        if not same(outs[2], consist):
            raise AssertionError("fundamental_attribution_error: consistency changed")
        if consist != consist:
            e.add("consistency NaN: passed through")
        elif math.isinf(consist):
            e.add("consistency ±inf: passed through")
        elif bits(consist) == SIGN:
            e.add("consistency -0.0: passed through")
        elif f_cmp(consist, "<", 0.0) or f_cmp(consist, ">", 1.0):
            e.add("consistency outside [0, 1]: passed through")
        for x, f, y in pairs:
            if bits(bias) == bits(1.0):
                if f_cmp(x, ">", 0.0) and finite(x) and bits(y) == 0:
                    e.add("bias 1: a positive field +0.0")
                if f_cmp(x, "<", 0.0) and finite(x) and bits(y) == SIGN:
                    e.add("bias 1: a negative field -0.0")
                if math.isinf(x) and y != y:
                    e.add("bias 1: an infinite field NaN (inf × +0.0)")
            elif math.isinf(x) and math.isinf(y):
                e.add("an infinite field, bias < 1: ±inf")
            if x != x and y != y:
                e.add("a NaN field: NaN")
            if finite(x) and (f_cmp(x, "<", 0.0) or f_cmp(x, ">", 1.0)):
                e.add("a field outside [0, 1] (no clamp)")
            if bits(x) == SIGN and bits(y) == SIGN:
                e.add("a -0.0 field: -0.0")
            if Fraction(f) != 1 - Fraction(bias):
                e.add("1.0 - bias rounds")
            if bias != 0.0 and bits(f) == bits(1.0) and same(x, y):
                e.add("1.0 - bias absorbs a nonzero bias: unchanged")
            if bits(bias) == bits(1.0) - 1 and Fraction(f) == Fraction(1, 1 << 53):
                e.add("bias one ulp below 1: the factor 2^-53")
            if finite(x, y) and Fraction(y) != Fraction(x) * Fraction(f):
                e.add("the product rounds")
            if sub(y):
                e.add("a subnormal product")
            if y == 0.0 and x != 0.0 and f != 0.0 and finite(x):
                e.add("a nonzero product that underflows to ±0.0")
            if not same(ieee_sub(x, ieee_mul(x, bias)), y):
                e.add("x × (1.0 - bias) differs from x - x × bias")
    elif name == "social_comparison_shift":
        s, o, d = args
        raw, w = info["raw"], info["w"]
        if Fraction(raw) != Fraction(o) - Fraction(s):
            e.add("raw_diff rounds")
        if Fraction(want) != Fraction(w) * Fraction(raw):
            e.add("the shift rounds")
        if sub(want):
            e.add("a subnormal shift")
        if want == 0.0 and raw != 0.0:
            e.add("a nonzero shift that underflows to ±0.0")
        if Fraction(f_abs(raw)) >= big:
            e.add("the greatest raw_diffs (≥ 2^1023): a finite shift")
        alt = ieee_sub(ieee_mul(w, o), ieee_mul(w, s))
        if not same(alt, want):
            e.add("the order matters: w × (o - s) differs from w × o - w × s")
    e.discard("")
    return e


def so_args(fn, ins, fields, dirs):
    """(the row's inputs as the model's arguments, None) or (None, why they are not the fn's shape): `u` a usize (the
    token's i64 bits read back), `f` one f64, `I` CovariationInfo's fields in declaration order (read from the source),
    handed on in SO_INFO's order, `d` an `e:ComparisonDirection.<V>`."""
    args, c = [], 0
    for s in SO_FNS[fn][1]:
        if s == "I":
            decl = [n for n, _t in fields]
            vals = ins[c:c + len(decl)]
            if len(vals) != len(decl) or not all(isinstance(x, float) for x in vals):
                return None, f"not {len(decl)} f64 fields at {c}"
            got = dict(zip(decl, vals))
            args += [got[n] for n in SO_INFO]
            c += len(decl)
        elif s == "u":
            if c >= len(ins) or type(ins[c]) is not int or not -(1 << 63) <= ins[c] < 1 << 63:
                return None, f"no usize at {c}"
            args.append(ins[c] & U64)
            c += 1
        elif s == "f":
            if c >= len(ins) or not isinstance(ins[c], float):
                return None, f"no f64 at {c}"
            args.append(ins[c])
            c += 1
        else:
            pre = "e:ComparisonDirection."
            if c >= len(ins) or not isinstance(ins[c], str) or not ins[c].startswith(pre) or ins[c][len(pre):] not in dirs:
                return None, f"no ComparisonDirection variant of rust-old/src at {c}"
            args.append(ins[c][len(pre):])
            c += 1
    return (args, None) if c == len(ins) else (None, "tokens past the last argument")


def check_social(root, rows, notes):
    """Every social row re-derived bit for bit (class C too: asch_conformity at 0 ulp against MPFR's exp, the two impact
    fns against MPFR's pow; zeros' signs included, any NaN for any NaN; the enum results by name), the ADR 0002 row 8
    notes exactly on the rows whose usize is at or past 2^63 and the row 16 notes exactly where bayan refuses, the
    `bhava: attribution_type; ` notes on kelley_attribution with inputs in [0, 1], every other note a description of
    its call, and the grid's coverage. Returns (fails, the source read and the edges reached: a description)."""
    from urllib.parse import unquote_to_bytes
    fails = []
    try:
        pub, lits, fields, enums = social_from_source(root)
    except AssertionError as exc:
        return [f"social.rs (or error.rs / math.rs) differs from the transcription: {exc}"], "-"
    SO_SRC.clear()
    SO_SRC.update({name: lit_f64(text) for name, text in lits.items()})
    SO_SRC["texts"] = dict(lits)
    if set(pub) != SO_PUB:
        fails.append(f"social.rs's pub fns {sorted(pub)} differ from the modelled {sorted(SO_PUB)}")
    if sorted(enums["AttributionType"]) != sorted(SO_KELLEY):
        return fails + [f"AttributionType's variants {enums['AttributionType']}: kelley_attribution gives "
                        f"{SO_KELLEY}"], "-"
    dirs = enums["ComparisonDirection"]
    if sorted(dirs) != sorted(v for v, _op in SO_CONSISTENT) or sorted(dirs) != sorted(SO_WEIGHTS):
        return fails + [f"ComparisonDirection's variants {dirs}: the matches' arms are {SO_CONSISTENT}, "
                        f"{SO_WEIGHTS}"], "-"
    if sorted(n for n, _t in fields) != sorted(SO_INFO) or any(t != "f64" for _n, t in fields):
        return fails + [f"CovariationInfo's fields {fields}: the model takes the f64s {SO_INFO}"], "-"
    STRUCTS["CovariationInfo"] = fields
    want_checks = {
        "asch_conformity": [("unanimity", "finite"), ("max_conformity", "finite"), ("k", "finite"), ("k", "positive"),
                            ("unanimity", "range"), ("max_conformity", "range")],
        "social_impact": [("source_strength", "finite"), ("source_strength", "non-negative"), ("exponent", "finite"),
                          ("exponent", "positive"), ("exponent", "at most")],
        "social_impact_diffusion": [("total_impact", "finite"), ("total_impact", "non-negative"),
                                    ("exponent", "finite"), ("exponent", "positive"), ("exponent", "at most"),
                                    ("num_targets", "nonzero")],
        "fundamental_attribution_error": [("bias", "finite"), ("bias", "range")],
        "social_comparison_shift": [("self_ability", "finite"), ("other_ability", "finite")],
        "kelley_attribution": []}
    for name, w in want_checks.items():          # the parse against a reading by eye, so a parser slip cannot hide
        if [(x, t) for x, t, _b in SO_CHECKS[name]] != w:
            fails.append(f"{name}'s checks parse as {SO_CHECKS[name]}, read by eye as {w}")
    for name in SO_CHECKED:
        if not set(x for x, _t, _b in SO_CHECKS[name]) <= set(SO_ARGS[name]):
            fails.append(f"{name} checks {SO_CHECKS[name]}, outside its arguments {SO_ARGS[name]}")
    vnames = [n for n, _ in error_variants(root)]
    for code in (IP, CE):
        if code[2:] not in vnames:
            fails.append(f"{code[2:]} is no BodhError variant in rust-old/src/error.rs")
    for name, calls in SO_TESTS.items():                    # the model against 1.1.0's own assertions, row or no row
        for texts, pred in calls:
            got = so_call(name, texts)
            try:
                held = pred(got)
            except TypeError:
                held = False
            if not held:
                fails.append(f"{name}{texts} = {got!r} fails 1.1.0's test assertion")
    edges_want = {n: list(w) for n, w in SO_EDGES.items()}
    for name in SO_CHECKED:
        edges_want[name] = so_check_names(name) + edges_want[name]
    for name, x in SO_USIZE.items():                        # social_impact_diffusion refuses 0 (a check name)
        edges_want[name] += so_usize_names(x, name != "social_impact_diffusion")
    edges_want["kelley_attribution"] += so_kelley_names()
    edges_want["social_comparison_shift"] += so_shift_names()
    for name, calls in SO_TESTS.items():
        edges_want[name] += [f"the 1.1.0 test call ({', '.join(str(t) for t in texts)})" for texts, _p in calls]
    em = {n: UnitEnumRows(SO, n, enums[n], {}, None) for n in SO_ENUMS}
    seen = {}                         # fn → its outcomes ("ok", an E: token; "row", "accepted", "refused" for JSON)
    edges = {}                        # fn's short name → the edge names reached
    big8 = set()                      # the usize fns with a row whose usize is at or past 2^63
    nonfinite_json, sequence_json = set(), set()
    reads = mapped = adr8 = bhava = 0
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        unit = next((m for m in em.values() if fn in m.kind), None)
        if fn in SO_FNS:
            want_cls = SO_FNS[fn][0]
        elif fn in SO_JSON or unit is not None:
            want_cls = "A"
        else:
            fails.append(f"line {k}: {fn} is not a social fn")
            continue
        if cls != want_cls:
            fails.append(f"line {k}: {fn} is class {cls}, must be {want_cls}")
        call = note
        if note.startswith("ADR 0002 row 8: ") and "; " in note:
            call = note.split("; ", 1)[1]
        elif note.startswith("bhava: ") and "; " in note:
            shape, call = note[len("bhava: "):].split("; ", 1)
            if shape != "attribution_type" or fn != SO + "kelley_attribution":
                fails.append(f"line {k}: the note's bhava call {shape!r} on {fn}")
            elif not all(isinstance(x, float) and f_cmp(0.0, "<=", x) and f_cmp(x, "<=", 1.0) for x in ins):
                fails.append(f"line {k}: a bhava attribution_type row with a score outside [0, 1]: {ins}")
            bhava += 1
        if not (call.startswith(fn + "(") or note.startswith("ADR 0002 row 16: ")):
            fails.append(f"line {k}: the note {note[:50]!r} is not a description of the {fn} call")
        seen.setdefault(fn, set())
        if unit is not None:
            if note.startswith("ADR 0002 row 8"):
                fails.append(f"line {k}: an ADR 0002 row 8 note on {fn}")
            if len(outs) != 1:
                fails.append(f"line {k}: {fn} has {len(outs)} outputs")
                continue
            seen[fn].add("row")
            fails += unit.check(k, fn, ins, outs, note)
            continue
        struct, _, method = fn[len(SO):].rpartition("::")
        if method == "from_json":
            if note.startswith("ADR 0002 row 8"):
                fails.append(f"line {k}: an ADR 0002 row 8 note on {fn}")
            if len(ins) != 1 or not isinstance(ins[0], str) or not ins[0].startswith("s:"):
                fails.append(f"line {k}: from_json takes one s: document, the row gives {ins}")
                continue
            doc = unquote_to_bytes(ins[0][2:])
            want = serde_read(struct, doc)
            reads += 1
            if len(want) != len(outs) or not all(dc_same(a, b) for a, b in zip(want, outs)):
                fails.append(f"line {k}: {fn}({doc[:60]!r}) recorded {outs}, model 2 reads {want}")
            if want == ["E:Deserialize"]:
                seen[fn].add("refused")
                bayan = None
            else:
                seen[fn].add("accepted")
                if doc.lstrip(JSON_WS)[:1] == b"[":
                    sequence_json.add(struct)
                bayan = bayan_refusal(doc)
            if (bayan is not None) != note.startswith("ADR 0002 row 16"):
                fails.append(f"line {k}: {fn}({doc[:60]!r}): bayan's refusal {bayan!r}, the note {note[:40]!r}")
            mapped += bayan is not None
            continue
        if note.startswith("ADR 0002 row 16"):
            fails.append(f"line {k}: an ADR 0002 row 16 note on {fn}: {note[:40]!r}")
        if method == "to_json":
            if note.startswith("ADR"):
                fails.append(f"line {k}: an ADR 0002 note on {fn}: {note[:40]!r}")
            seen[fn].add("ok")
            fails += struct_json_fails(k, fields, ins, outs)
            if any(isinstance(x, float) and not is_finite_b(bits(x)) for x in ins):
                nonfinite_json.add(struct)
            continue
        args, why = so_args(fn, ins, fields, dirs)
        if args is None:
            fails.append(f"line {k}: {fn}: the inputs {ins[:8]} are not its shape: {why}")
            continue
        name = fn[len(SO):]
        # ADR 0002 row 8: exactly the rows whose usize argument is at or past 2^63 (1.1.0's value kept).
        big = name in SO_USIZE and args[SO_ARGS[name].index(SO_USIZE[name])] >= 1 << 63
        if big != note.startswith("ADR 0002 row 8"):
            fails.append(f"line {k}: {fn}{tuple(ins)}: a usize ≥ 2^63 is {big}, the note {note[:40]!r}")
        adr8 += big
        if big:
            big8.add(name)
        row = ByRow()
        try:
            want = SO_FNS[fn][2](*args, row)
            outcome = "ok"
        except Refusal as r:
            want = outcome = str(r)
        except AssertionError as exc:
            fails.append(f"line {k}: {fn}{tuple(ins)}: {exc}")
            continue
        if outcome == "ok" and name == "fundamental_attribution_error":
            got = [dict(zip(SO_INFO, want))[n] for n, _t in fields]                 # the fields, in declaration order
        else:
            got = [want]
        if len(got) != len(outs) or not all(dc_same(a, b) for a, b in zip(got, outs)):
            tok = lambda x: f"f:{bits(x):016x} ({x!r})" if isinstance(x, float) else repr(x)    # noqa: E731
            fails.append(f"line {k}: {fn}{tuple(ins)} = {[tok(x) for x in outs]}, the model gives "
                         f"{[tok(x) for x in got]}")
        seen[fn].add(outcome)
        try:
            edges.setdefault(name, set()).update(so_edges(name, args, outcome, want, row))
        except AssertionError as exc:
            fails.append(f"line {k}: {fn}{tuple(ins)}: {exc}")
    # Coverage: every fn, each outcome it can have, the edges, row 8 on each usize fn, bhava, the JSON rows.
    for fn in list(SO_FNS) + list(SO_JSON) + [f for m in em.values() for f in m.kind]:
        if fn not in seen:
            fails.append(f"coverage: no {fn} row")
    for fn, (_c, _s, _m, errs) in SO_FNS.items():
        missing = ({"ok"} | errs) - seen.get(fn, set())
        extra = seen.get(fn, set()) - ({"ok"} | errs)
        if missing:
            fails.append(f"coverage: {fn} has no row for {sorted(missing)}")
        if extra:
            fails.append(f"coverage: {fn} returns {sorted(extra)}, which rust-old/src's code cannot")
    for name in SO_USIZE:
        if name not in big8:
            fails.append(f"coverage: no {name} row with a usize at or past 2^63 (ADR 0002 row 8)")
    if bhava == 0:
        fails.append("coverage: no `bhava: attribution_type` row")
    gap_names = {name: [w for w, _a, _o in items] for name, items in SO_GAPS.items()}
    for name, items in SO_GAPS.items():
        for what, args, outs in items:
            row = ByRow()
            try:
                got, oc = SO_FNS[SO + name][2](*args, row), "ok"
            except Refusal as r:
                got = oc = str(r)
            try:
                reached = so_edges(name, list(args), oc, got, row)
            except AssertionError as exc:
                reached = {f"(the trace: {exc})"}
            if what not in edges_want.get(name, ()) or what not in reached \
                    or not same_tokens(outs, got if isinstance(got, list) else [got]):
                fails.append(f"SO_GAPS' {name}: {what}: the witness {args} gives {got}, reaching {sorted(reached)}")
    for name, whats in edges_want.items():
        for what in whats:
            if what not in edges.get(name, set()) and what not in gap_names.get(name, ()):
                fails.append(f"coverage: no {name} row with {what}")
    if "CovariationInfo" not in nonfinite_json:
        fails.append("coverage: no CovariationInfo::to_json row with a non-finite field (written null)")
    for what in ("accepted", "refused"):
        if what not in seen.get(SO + "CovariationInfo::from_json", set()):
            fails.append(f"coverage: CovariationInfo::from_json has no {what} row")
    if "CovariationInfo" not in sequence_json:
        fails.append("coverage: CovariationInfo::from_json accepts no sequence form")
    for m in em.values():
        fails += m.coverage()
    total = sum(len(set(w)) for w in edges_want.values())
    reached = sum(len(set(w) & edges.get(n, set())) for n, w in edges_want.items())
    gaps = [f"{n}: {w}" for n, ws in gap_names.items() for w in ws if w not in edges.get(n, set())]
    T = SO_SRC["texts"]
    weights = ", ".join(f"{v} -{T['weight ' + v]}" for v in SO_WEIGHTS)
    read = (f"every fn's text, validate_impact_exponent's too, error.rs's validators and finite_result and math.rs's "
            f"exp and powf shims, CovariationInfo's fields, AttributionType's and ComparisonDirection's variants, the "
            f"range bounds [{T['unanimity_lo']}, {T['unanimity_hi']}], [{T['max_lo']}, {T['max_hi']}] and "
            f"[{T['bias_lo']}, {T['bias_hi']}], the exponent's bound `{T['exponent_hi']}`, social_impact's "
            f"`Ok({T['zero_sources']})`, kelley's thresholds `{T['consistency_cut']}`, `{T['consensus_cut']}`, "
            f"`{T['distinctiveness_cut']}` and the weights {weights} read independently; {reached} of {total} branch "
            f"points and check-order cases reached"
            + (f", {len(gaps)} known gaps not yet ({'; '.join(gaps)})" if gaps else "")
            + f"; {bhava} bhava attribution_type; {reads + sum(m.reads for m in em.values())} documents re-read by "
              f"model 2, {mapped + sum(m.mapped for m in em.values())} of them bayan's whole-document refusals; {adr8} "
              f"usize rows past 2^63 noted as ADR 0002 row 8")
    return fails, read


DV = "development::"
DV_SRC = {}             # filled by check_development: per enum, "texts" {DV literal name: its text}, "ranges"
# {variant: (start, end)}, "guard", "chain" [(threshold, its text, the variant it returns)], "last", "points"
DV_LIT = ("id", "LITERAL")      # in a dv_source text, a placeholder for one float literal, read from the source
DV_STAGES = {  # each enum's variants as read by eye from development.rs, in declaration order (from_age's chain's too)
    "PiagetStage": ("Sensorimotor", "Preoperational", "ConcreteOperational", "FormalOperational"),
    "EriksonStage": ("TrustVsMistrust", "AutonomyVsShame", "InitiativeVsGuilt", "IndustryVsInferiority",
                     "IdentityVsRoleConfusion", "IntimacyVsIsolation", "GenerativityVsStagnation",
                     "IntegrityVsDespair"),
}
DV_USE = "use serde::{Deserialize, Serialize};"
DV_DERIVE = "#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)] #[non_exhaustive]"
DV_METHODS = ("typical_age_range", "from_age", "to_json", "from_json")


def dv_source(enum):
    """The enum's declaration and its one impl block as 1.1.0 writes them (comments dropped): typical_age_range's
    `match self`, an arm `Self::V => (LITERAL, LITERAL),` per variant in declaration order; from_age's guard
    `if age < LITERAL || !age.is_finite() { return None; }`, then `if age < LITERAL { Some(Self::V) } else if …` over
    every variant but the last, which the closing `else` returns."""
    vs = DV_STAGES[enum]
    arms = " ".join(f"Self::{v} => (LITERAL, LITERAL)," for v in vs)
    chain = " else ".join(f"if age < LITERAL {{ Some(Self::{v}) }}" for v in vs[:-1])
    return (f"{DV_DERIVE} pub enum {enum} {{ {', '.join(vs)}, }} "
            f"impl {enum} {{ "
            f"#[inline] #[must_use] pub fn typical_age_range(self) -> (f64, f64) {{ match self {{ {arms} }} }} "
            f"#[inline] #[must_use] pub fn from_age(age: f64) -> Option<Self> {{ "
            f"if age < LITERAL || !age.is_finite() {{ return None; }} "
            f"{chain} else {{ Some(Self::{vs[-1]}) }} }} }}")


def dv_lit_names(enum):
    """The names of dv_source(enum)'s LITERALs, in text order: each range's start and end, the guard, then the
    threshold of each `if age < … { Some(Self::V) }`, named `< V`."""
    vs = DV_STAGES[enum]
    return [f"{v} {end}" for v in vs for end in ("start", "end")] + ["guard"] + [f"< {v}" for v in vs[:-1]]


def dv_float_literal(text):
    """Asserts `text` is a Rust float literal (a fraction, an exponent or the f64 suffix; never an integer literal,
    which rustc would not take as an f64 here)."""
    t = text.replace("_", "")
    suffixed = t.endswith("f64")
    t = t[:-3] if suffixed else t
    assert t and t[0].isdigit() and all(c in "0123456789.eE+-" for c in t) \
        and (suffixed or any(c in t for c in ".eE")), f"`{text}` is no f64 literal"


def development_from_source(root):
    """rust-old/src/development.rs's library code, the whole of it, equal token for token (lex) to DV_USE and each
    enum's dv_source in DV_STAGES' order, DV_LIT matching one float literal: so no other item, fn, arm or attribute
    exists, no literal is negated, and the variants, the arms' order and the chain's order are the ones read by eye.
    The variants are read again by unit_enum_from_source (serde's derives, no #[serde] attribute). Returns {enum:
    {DV literal name: its text}}."""
    toks = library_tokens(root, "development")
    want = lex(DV_USE + " " + " ".join(dv_source(e) for e in DV_STAGES))
    for i in range(min(len(want), len(toks))):
        w, g = want[i], toks[i]
        if not (w == g or (w == DV_LIT and g[0] == "num")):
            ctx = " ".join(v for _k, v in toks[max(0, i - 10):i + 6])
            raise AssertionError(f"token {i}: rust-old/src reads `{g[1]}` where the transcription has `{w[1]}` "
                                 f"(… {ctx} …)")
    assert len(toks) == len(want), f"rust-old/src has {len(toks)} tokens, the transcription {len(want)}"
    texts = [g[1] for w, g in zip(want, toks) if w == DV_LIT]
    out, at = {}, 0
    for e in DV_STAGES:
        names = dv_lit_names(e)
        got = texts[at:at + len(names)]
        at += len(names)
        for t in got:
            dv_float_literal(t)
        out[e] = dict(zip(names, got))
        variants, _table = unit_enum_from_source(root, "development", e, None)
        assert tuple(variants) == DV_STAGES[e], f"{e}'s variants {variants}, read by eye {DV_STAGES[e]}"
    assert at == len(texts), f"{len(texts)} literals, {at} named"
    return out


def dv_typical_age_range(enum, variant, row):
    """`match self { Self::V => (start, end), … }`: the arm's two literals, as rustc rounds them."""
    row.step = f"Self::{variant}"
    return DV_SRC[enum]["ranges"][variant]


def dv_from_age(enum, age, row):
    """from_age as 1.1.0 writes it: `age < 0.0 || !age.is_finite()` → None (`||` short-circuits: the trace names the
    test that fired; `<` is IEEE 754's, false on a NaN and on −0.0 against 0.0; is_finite false on NaN and ±inf), then
    the first `age < t` of the chain in text order gives its variant, else the last variant (no upper bound)."""
    S = DV_SRC[enum]
    if f_cmp(age, "<", S["guard"]):
        row.step = "age < guard"
        return None
    if not is_finite_b(bits(age)):
        row.step = "!is_finite"
        return None
    for t, _text, v in S["chain"]:
        if f_cmp(age, "<", t):
            row.step = f"< {v}"
            return v
    row.step = "else"
    return S["last"]


def dv_points(enum):
    """Every literal value from_age or typical_age_range compares or returns: [(value, its roles)], ascending, one
    entry per value however many literals spell it."""
    S, vs = DV_SRC[enum], DV_STAGES[enum]
    roles = {}
    add = lambda x, what: roles.setdefault(bits(x), (x, []))[1].append(what)        # noqa: E731
    add(S["guard"], f"the guard `age < {S['texts']['guard']}`")
    for t, text, v in S["chain"]:
        add(t, f"`age < {text}` → {v}")
    for v in vs:
        lo, hi = S["ranges"][v]
        add(lo, f"{v}'s start")
        add(hi, f"{v}'s end" + (" (nominal)" if v == vs[-1] else ""))
    return sorted(roles.values(), key=lambda p: order_key(p[0]))


DV_MINUS_NAN = from_bits(0xFFF8 << 48)  # x86's default NaN (0.0 / 0.0 there): the sign bit set
DV_SNAN = from_bits((0x7FF << 52) | 1)  # a signalling NaN, the least payload


def dv_edge_names(enum):
    """from_age's branch points (dv_edges' names): every result; each point of dv_points at it, one ulp below and one
    ulp above (0.0's: ±2^-1074); −0.0 accepted; each refusal and the test of `||` that makes it; the open last stage;
    1.1.0's own test calls."""
    names = [f"result {v}" for v in DV_STAGES[enum]] + ["result None"]
    for x, roles in DV_SRC[enum]["points"]:
        names += [f"age {x!r} ({'; '.join(roles)}): {where}" for where in ("at", "one ulp below", "one ulp above")]
    names += ["-0.0: accepted (`-0.0 < 0.0` is false), the first stage",
              "a negative normal age: None by `age < 0.0`", "-f64::MAX: None by `age < 0.0`",
              "-inf: None by `age < 0.0`, before `!age.is_finite()`", "+inf: None by `!age.is_finite()`",
              "NaN: None by `!age.is_finite()` (`NaN < 0.0` is false)",
              "a NaN with the sign bit set: None by `!age.is_finite()`",
              "a NaN other than the default quiet one (a signalling NaN): None by `!age.is_finite()`",
              "f64::MAX: the last stage", "a finite age at or past 2^53: the last stage"]
    names += [f"the 1.1.0 test call from_age({t})" for t, _want in DV_TESTS[enum]["from_age"]]
    return names


def dv_test_value(t):
    """A DV_TESTS argument: `f64::NAN` (f64::NAN's bits are not specified, so any NaN reaches its test call), else a
    float literal, a leading `-` unary negation."""
    if t == "f64::NAN":
        return NAN_Q
    return neg(lit_f64(t[1:])) if t.startswith("-") else lit_f64(t)


def dv_edges(enum, age, res, row):
    """The dv_edge_names one from_age row reaches, from its argument's bits, the model's result and its trace."""
    S, vs, w = DV_SRC[enum], DV_STAGES[enum], bits(age)
    out = {f"result {res if res is not None else 'None'}"}
    for x, roles in S["points"]:
        for where, p in (("at", x), ("one ulp below", mv_next(x, False)), ("one ulp above", mv_next(x, True))):
            if w == bits(p):
                out.add(f"age {x!r} ({'; '.join(roles)}): {where}")
    nan = is_nan_b(w)
    if w == SIGN and res == vs[0]:
        out.add("-0.0: accepted (`-0.0 < 0.0` is false), the first stage")
    if row.step == "age < guard":
        if is_normal_b(w) and w >> 63:
            out.add("a negative normal age: None by `age < 0.0`")
        if w == SIGN | bits(sys.float_info.max):
            out.add("-f64::MAX: None by `age < 0.0`")
        if w == bits(-math.inf):
            out.add("-inf: None by `age < 0.0`, before `!age.is_finite()`")
    if row.step == "!is_finite":
        if w == bits(math.inf):
            out.add("+inf: None by `!age.is_finite()`")
        if nan:
            out.add("NaN: None by `!age.is_finite()` (`NaN < 0.0` is false)")
            if w >> 63:
                out.add("a NaN with the sign bit set: None by `!age.is_finite()`")
            if not (w >> 51) & 1:
                out.add("a NaN other than the default quiet one (a signalling NaN): None by `!age.is_finite()`")
    if row.step == "else" and res == vs[-1]:
        if w == bits(sys.float_info.max):
            out.add("f64::MAX: the last stage")
        if is_finite_b(w) and f_cmp(age, ">=", float(1 << 53)):
            out.add("a finite age at or past 2^53: the last stage")
    for t, _want in DV_TESTS[enum]["from_age"]:
        x = dv_test_value(t)
        if (nan and t == "f64::NAN") or (not nan and w == bits(x)):
            out.add(f"the 1.1.0 test call from_age({t})")
    return out


DV_TESTS = {  # enum: 1.1.0's own test calls (development.rs's mod tests): from_age's [(argument, the asserted
    # result)]; typical_age_range's [(variant, the tuple's index, the value it is asserted within 1e-10 of)]; the
    # contiguity and `from_age(stage.typical_age_range().0) == Some(stage)` loops run over every variant
    "PiagetStage": {
        "from_age": [("0.5", "Sensorimotor"), ("4.0", "Preoperational"), ("9.0", "ConcreteOperational"),
                     ("15.0", "FormalOperational"), ("-1.0", None), ("f64::NAN", None), ("40.0", "FormalOperational")],
        "range": [("Sensorimotor", 0, "0.0"), ("Sensorimotor", 1, "2.0"), ("Preoperational", 1, "7.0"),
                  ("FormalOperational", 0, "11.0")]},
    "EriksonStage": {
        "from_age": [("0.5", "TrustVsMistrust"), ("2.0", "AutonomyVsShame"), ("4.0", "InitiativeVsGuilt"),
                     ("8.0", "IndustryVsInferiority"), ("15.0", "IdentityVsRoleConfusion"),
                     ("25.0", "IntimacyVsIsolation"), ("50.0", "GenerativityVsStagnation"),
                     ("70.0", "IntegrityVsDespair"), ("-1.0", None), ("f64::NAN", None),
                     ("120.0", "IntegrityVsDespair")],
        "range": [("TrustVsMistrust", 0, "0.0"), ("TrustVsMistrust", 1, "1.5"), ("IntegrityVsDespair", 0, "65.0"),
                  ("IntegrityVsDespair", 1, "100.0")]},
}
DV_GAPS = {}  # fn: [(a branch point worth a row that the corpus does not reach yet, a witness age, its outputs)];
# reported, not failed; check_development runs each witness through the model. None now: the two it listed for each
# enum (a NaN with the sign bit set, a signalling NaN) are rows of the corpus, and required.


def dv_consistency(enum):
    """The ranges' documented shape against from_age's literals, as values: each range non-empty and half-open
    `[start, end)`, contiguous (one's end the next's start, compared with `==` as 1.1.0's test does), the first
    starting at the guard's literal, and the chain's threshold before each variant equal to that variant's end.
    Returns the mismatches (reported, not failed: the corpus follows 1.1.0's code either way)."""
    S, vs, out = DV_SRC[enum], DV_STAGES[enum], []
    T = S["texts"]
    for v in vs:
        lo, hi = S["ranges"][v]
        if not f_cmp(lo, "<", hi):
            out.append(f"{enum}::{v}'s range ({T[v + ' start']}, {T[v + ' end']}) is empty")
    for a, b in zip(vs, vs[1:]):
        if not f_cmp(S["ranges"][a][1], "==", S["ranges"][b][0]):
            out.append(f"{enum}: {a}'s end {T[a + ' end']} is not {b}'s start {T[b + ' start']}")
    if not f_cmp(S["guard"], "==", S["ranges"][vs[0]][0]):
        out.append(f"{enum}: the guard `age < {T['guard']}` is not {vs[0]}'s start {T[vs[0] + ' start']}")
    for t, text, v in S["chain"]:
        if not f_cmp(t, "==", S["ranges"][v][1]):
            out.append(f"{enum}: from_age's `age < {text}` → {v} is not {v}'s end {T[v + ' end']}")
    return out


def check_development(root, rows, notes):
    """Every development row re-derived bit for bit (each range's two f64s, zeros' signs included; from_age's variant
    or None), every note a description of its call (an ADR 0002 row 16 note exactly where bayan refuses a document
    serde_json reads), both enums' JSON rows by UnitEnumRows, and the coverage: every branch point of dv_edge_names,
    each variant's range row exactly once. Returns (fails, the source read and the edges reached: a description)."""
    fails = []
    try:
        lits = development_from_source(root)
    except AssertionError as exc:
        return [f"development.rs differs from the transcription: {exc}"], "-"
    DV_SRC.clear()
    for e, T in lits.items():
        vs = DV_STAGES[e]
        DV_SRC[e] = {"texts": T, "guard": lit_f64(T["guard"]), "last": vs[-1],
                     "ranges": {v: (lit_f64(T[f"{v} start"]), lit_f64(T[f"{v} end"])) for v in vs},
                     "chain": [(lit_f64(T[f"< {v}"]), T[f"< {v}"], v) for v in vs[:-1]]}
        DV_SRC[e]["points"] = dv_points(e)
    findings = [m for e in DV_STAGES for m in dv_consistency(e)]
    for e, tests in DV_TESTS.items():                       # the model against 1.1.0's own assertions, row or no row
        for t, want in tests["from_age"]:
            got = dv_from_age(e, dv_test_value(t), ByRow())
            if got != want:
                fails.append(f"{e}::from_age({t}) = {got}, 1.1.0's test asserts {want}")
        for v, i, t in tests["range"]:
            got = dv_typical_age_range(e, v, ByRow())[i]
            if not abs(got - lit_f64(t)) < 1e-10:
                fails.append(f"{e}::{v}.typical_age_range().{i} = {got!r}, 1.1.0's test asserts {t}")
        vs = DV_STAGES[e]
        for a, b in zip(vs, vs[1:]):
            if dv_typical_age_range(e, a, ByRow())[1] != dv_typical_age_range(e, b, ByRow())[0]:
                fails.append(f"{e}: {a}'s end is not {b}'s start, which 1.1.0's test asserts")
        for v in vs:
            got = dv_from_age(e, dv_typical_age_range(e, v, ByRow())[0], ByRow())
            if got != v:
                fails.append(f"{e}::from_age({v}'s start) = {got}, 1.1.0's test asserts {v}")
    units = {e: UnitEnumRows(DV, e, DV_STAGES[e], {}, None) for e in DV_STAGES}
    edges_want = {}
    for e in DV_STAGES:
        edges_want[f"{DV}{e}::from_age"] = dv_edge_names(e)
        edges_want[f"{DV}{e}::typical_age_range"] = [f"{v}'s range" for v in DV_STAGES[e]]
    edges, seen = {}, set()
    range_rows = {e: [] for e in DV_STAGES}
    for k, fn, cls, ins, outs in rows:
        note = notes[k]
        enum, _, method = fn[len(DV):].rpartition("::") if fn.startswith(DV) else ("", "", "")
        if enum not in DV_STAGES or method not in DV_METHODS:
            fails.append(f"line {k}: {fn} is not a development fn")
            continue
        if cls != "A":
            fails.append(f"line {k}: {fn} is class {cls}, must be A")
        seen.add(fn)
        if not (note.startswith(fn + "(") or (method == "from_json" and note.startswith("ADR 0002 row 16: "))):
            fails.append(f"line {k}: the note {note[:50]!r} is not a description of the {fn} call")
        if method in ("to_json", "from_json"):
            if len(outs) != 1:
                fails.append(f"line {k}: {fn} has {len(outs)} outputs")
                continue
            fails += units[enum].check(k, fn, ins, outs, note)
            continue
        if note.startswith("ADR"):
            fails.append(f"line {k}: an ADR 0002 note on {fn}: {note[:40]!r}")
        row = ByRow()
        if method == "typical_age_range":
            pre = f"e:{enum}."
            if len(ins) != 1 or not isinstance(ins[0], str) or not ins[0].startswith(pre) \
                    or ins[0][len(pre):] not in DV_STAGES[enum]:
                fails.append(f"line {k}: {fn} takes a {enum} variant of rust-old/src, the row gives {ins}")
                continue
            v = ins[0][len(pre):]
            got = list(dv_typical_age_range(enum, v, row))
            range_rows[enum].append(v)
            reached = {f"{v}'s range"}
        else:
            if len(ins) != 1 or not isinstance(ins[0], float):
                fails.append(f"line {k}: {fn} takes one f64, the row gives {ins}")
                continue
            res = dv_from_age(enum, ins[0], row)
            got = ["n:" if res is None else f"e:{enum}.{res}"]
            reached = dv_edges(enum, ins[0], res, row)
        if not same_tokens(got, outs):
            tok = lambda x: f"f:{bits(x):016x} ({x!r})" if isinstance(x, float) else repr(x)    # noqa: E731
            fails.append(f"line {k}: {fn}{tuple(tok(x) for x in ins)} = {[tok(x) for x in outs]}, the model gives "
                         f"{[tok(x) for x in got]}")
        edges.setdefault(fn, set()).update(reached)
    # Coverage: every fn, each variant's range row once, the edges, the JSON rows.
    for e in DV_STAGES:
        for m in DV_METHODS:
            if f"{DV}{e}::{m}" not in seen:
                fails.append(f"coverage: no {DV}{e}::{m} row")
        if sorted(range_rows[e]) != sorted(DV_STAGES[e]):
            fails.append(f"coverage: {e}::typical_age_range rows cover {range_rows[e]}, not each variant once")
    gap_names = {fn: [w for w, _a, _o in items] for fn, items in DV_GAPS.items()}
    for fn, items in DV_GAPS.items():
        enum = fn[len(DV):].split("::")[0]
        for what, age, outs in items:
            row = ByRow()
            res = dv_from_age(enum, age, row)
            got = ["n:" if res is None else f"e:{enum}.{res}"]
            reached = dv_edges(enum, age, res, row)
            if what not in edges_want.get(fn, ()) or what not in reached or got != outs:
                fails.append(f"DV_GAPS' {fn}: {what}: the witness {age!r} gives {got}, reaching {sorted(reached)}")
    for fn, whats in edges_want.items():
        for what in whats:
            if what not in edges.get(fn, set()) and what not in gap_names.get(fn, ()):
                fails.append(f"coverage: no {fn} row with {what}")
    for m in units.values():
        fails += m.coverage()
    total = sum(len(set(w)) for w in edges_want.values())
    reached = sum(len(set(w) & edges.get(n, set())) for n, w in edges_want.items())
    gaps = [f"{n[len(DV):]}: {w}" for n, ws in gap_names.items() for w in ws if w not in edges.get(n, set())]
    tables = "; ".join(
        f"{e}'s ranges " + ", ".join(f"[{DV_SRC[e]['texts'][v + ' start']}, {DV_SRC[e]['texts'][v + ' end']})"
                                     for v in DV_STAGES[e])
        + f", guard `{DV_SRC[e]['texts']['guard']}`, thresholds "
        + ", ".join(f"`{text}`" for _t, text, _v in DV_SRC[e]["chain"]) for e in DV_STAGES)
    read = (f"development.rs read whole, token for token: both enums' derives and variants, typical_age_range's "
            f"arms and from_age's guard and chain; {tables}; "
            + ("the guard and every threshold equal the ranges' bounds, the ranges half-open and contiguous"
               if not findings else f"{len(findings)} mismatches of the ranges' documented shape: "
                                    + "; ".join(findings))
            + f"; {reached} of {total} branch points reached"
            + (f", {len(gaps)} known gaps not yet ({'; '.join(gaps)})" if gaps else "")
            + f"; {sum(m.reads for m in units.values())} documents re-read by model 2, "
              f"{sum(m.mapped for m in units.values())} of them bayan's whole-document refusals")
    return fails, read


STD_F64_NAMES = {name for head, name in STD if head == "f64"}

# ── the example ──

EX_SOURCE = "rust-old/examples/basic.rs"
EX_EXPECTED = "docs/examples/basic.expected"
EX_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", "0": "\0", "'": "'", '"': '"'}
EX_INT_SUFFIXES = ("usize", "isize", "u64", "i64", "u32", "i32", "u16", "i16", "u8", "i8")


def ex_digits(text, j):
    while j < len(text) and (text[j].isdigit() or text[j] == "_"):
        j += 1
    return j


def ex_string(text, k):
    """The Rust string literal opening at text[k]: (its value, escapes applied; the offset past it)."""
    out, k, n = [], k + 1, len(text)
    while True:
        if k >= n:
            raise ValueError("an unterminated string literal")
        c = text[k]
        if c == '"':
            return "".join(out), k + 1
        if c != "\\":
            out.append(c)
            k += 1
            continue
        e = text[k + 1:k + 2]
        if e in EX_ESCAPES:
            out.append(EX_ESCAPES[e])
            k += 2
        elif e == "\n":                     # a line continuation: the next line's leading whitespace goes too
            k += 2
            while k < n and text[k] in " \t\n\r":
                k += 1
        elif e == "x" and all(ch in "0123456789abcdefABCDEF" for ch in text[k + 2:k + 4]) \
                and len(text[k + 2:k + 4]) == 2 and int(text[k + 2:k + 4], 16) < 0x80:
            out.append(chr(int(text[k + 2:k + 4], 16)))
            k += 4
        elif e == "u" and text[k + 2:k + 3] == "{" and "}" in text[k + 3:k + 10]:
            j = text.index("}", k + 3)
            out.append(chr(int(text[k + 3:j].replace("_", ""), 16)))
            k = j + 1
        else:
            raise ValueError(f"the escape {text[k:k + 2]!r} in a string literal")


def ex_tokens(text):
    """basic.rs's tokens, by a scanner of its own (lex drops a string's text): ("id", name), ("num", (the literal
    without its suffix, the suffix, whether it has a `.` or an exponent)), ("str", the value), ("p", punctuation, `::`
    one token). `//` comments, `//!` too, are skipped; a block comment, a char literal or a lifetime is refused."""
    toks, k, n = [], 0, len(text)
    while k < n:
        c = text[k]
        if c.isspace():
            k += 1
        elif text.startswith("//", k):
            j = text.find("\n", k)
            k = n if j < 0 else j
        elif text.startswith("/*", k) or c == "'":
            raise ValueError(f"{text[k:k + 16]!r}: the example reader takes no block comment or char literal")
        elif c == '"':
            s, k = ex_string(text, k)
            toks.append(("str", s))
        elif c.isalpha() or c == "_":
            j = k
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            toks.append(("id", text[k:j]))
            k = j
        elif c.isdigit():
            j = ex_digits(text, k)
            dot = j < n and text[j] == "." and not (j + 1 < n and (text[j + 1] in "._" or text[j + 1].isalpha()))
            if dot:
                j = ex_digits(text, j + 1)
            expo = False
            if j < n and text[j] in "eE":
                m = j + 1 + (j + 1 < n and text[j + 1] in "+-")
                end = ex_digits(text, m)
                if any(ch.isdigit() for ch in text[m:end]):
                    j, expo = end, True
            s = j
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            toks.append(("num", (text[k:s], text[s:j], dot or expo)))
            k = j
        elif text.startswith("::", k):
            toks.append(("p", "::"))
            k += 2
        else:
            toks.append(("p", c))
            k += 1
    return toks


def ex_show(toks):
    """A statement's tokens as text, for a message."""
    out = []
    for kind, v in toks:
        out.append(repr(v) if kind == "str" else v[0] + v[1] if kind == "num" else v)
    text = " ".join(out)
    return text if len(text) <= 90 else text[:87] + "..."


def ex_literal(tok, negated):
    """A call argument: ("f", the f64's bits) for a float literal, its exact decimal rounded once (then the sign
    flipped by a unary `-`, so `-0.0` is −0.0); ("i", the value as the corpus writes it, an i64) for an integer
    literal. Raises ValueError for anything else."""
    body, suffix, floaty = tok
    if suffix == "f64" or (suffix == "" and floaty):
        x = lit_f64(body)
        w = bits(x) ^ ((1 << 63) if negated else 0)
        if (w >> 52) & 0x7ff == 0x7ff:
            raise ValueError(f"the float literal {body}{suffix} is out of range")
        return ("f", w)
    if not floaty and (suffix == "" or suffix in EX_INT_SUFFIXES):
        v = int(body.replace("_", ""))
        v = -v if negated else v
        if not -(1 << 63) <= v <= U64:
            raise ValueError(f"the integer literal {body}{suffix} is outside 64 bits")
        return ("i", v - (1 << 64) if v >= 1 << 63 else v)
    raise ValueError(f"the literal {body}{suffix} is neither an f64 nor an integer")


def ex_let(toks):
    """`let NAME = bodh::<path>(<literals>)` with an optional `.unwrap()`: (name, the path without `bodh`, the args,
    unwrap). Raises ValueError if the statement has any other shape."""
    bad = ValueError("not a `let` of one bodh call on literal arguments")
    if len(toks) < 9 or toks[0] != ("id", "let") or toks[1][0] != "id" or toks[2] != ("p", "=") \
            or toks[3] != ("id", "bodh"):
        raise bad
    j, path = 4, []
    while j + 1 < len(toks) and toks[j] == ("p", "::") and toks[j + 1][0] == "id":
        path.append(toks[j + 1][1])
        j += 2
    if len(path) < 2 or j >= len(toks) or toks[j] != ("p", "("):
        raise bad
    j += 1
    args = []
    while toks[j:j + 1] != [("p", ")")]:
        neg = toks[j:j + 1] == [("p", "-")]
        j += neg
        if j >= len(toks) or toks[j][0] != "num":
            raise bad
        args.append(ex_literal(toks[j][1], neg))
        j += 1
        if toks[j:j + 1] == [("p", ",")]:
            j += 1
        elif toks[j:j + 1] != [("p", ")")]:
            raise bad
    rest = toks[j + 1:]
    if rest not in ([], [("p", "."), ("id", "unwrap"), ("p", "("), ("p", ")")]):
        raise bad
    return toks[1][1], path, args, bool(rest)


def ex_format(fmt):
    """A format string: [("lit", text) | ("arg", name, spec)], spec ("prec", P) for `{name:.P}` or ("debug",) for
    `{name:?}`; `{{` and `}}` are braces. Raises ValueError on anything else (a positional `{}`, a width, a flag)."""
    out, k, n = [], 0, len(fmt)
    lit = []
    while k < n:
        c = fmt[k]
        if fmt.startswith("{{", k) or fmt.startswith("}}", k):
            lit.append(c)
            k += 2
        elif c == "}":
            raise ValueError(f"an unmatched `}}` in {fmt!r}")
        elif c == "{":
            j = fmt.find("}", k)
            if j < 0:
                raise ValueError(f"an unclosed `{{` in {fmt!r}")
            name, colon, spec = fmt[k + 1:j].partition(":")
            if not (name[:1].isalpha() or name[:1] == "_") or not all(ch.isalnum() or ch == "_" for ch in name):
                raise ValueError(f"{fmt[k:j + 1]!r} is not an inline capture")
            if colon and spec == "?":
                sp = ("debug",)
            elif colon and spec[:1] == "." and spec[1:].isdigit() and spec[1:].isascii():
                sp = ("prec", int(spec[1:]))
            else:
                raise ValueError(f"{fmt[k:j + 1]!r}: the example reader takes only {{name:.P}} and {{name:?}}")
            if lit:
                out.append(("lit", "".join(lit)))
                lit = []
            out.append(("arg", name, sp))
            k = j + 1
        else:
            lit.append(c)
            k += 1
    if lit:
        out.append(("lit", "".join(lit)))
    return out


def ex_parse(text):
    """basic.rs read as `fn main() { <statements> }` and nothing else: (statements, fails). A statement is
    ("let", name, path, args, unwrap) or ("println", the parsed format); any other is a failure."""
    try:
        toks = ex_tokens(text)
    except ValueError as exc:
        return [], [f"{EX_SOURCE}: {exc}"]
    head = [("id", "fn"), ("id", "main"), ("p", "("), ("p", ")"), ("p", "{")]
    if toks[:5] != head or toks[-1:] != [("p", "}")]:
        return [], [f"{EX_SOURCE}: not `fn main() {{ ... }}` alone (comments aside)"]
    stmts, fails, cur, depth = [], [], [], 0
    for t in toks[5:-1] + [None]:
        if t is not None and not (t == ("p", ";") and depth == 0):
            depth += (t in (("p", "("), ("p", "["), ("p", "{"))) - (t in (("p", ")"), ("p", "]"), ("p", "}")))
            cur.append(t)
            continue
        if t is None and not cur:
            break
        k = len(stmts) + len(fails) + 1
        if t is None:
            fails.append(f"{EX_SOURCE}: statement {k} has no `;`: {ex_show(cur)}")
            break
        try:
            if cur[:1] == [("id", "let")]:
                stmts.append(("let",) + ex_let(cur))
            elif cur[:3] == [("id", "println"), ("p", "!"), ("p", "(")] and len(cur) >= 5 \
                    and cur[3][0] == "str" and cur[4:] in ([("p", ")")], [("p", ","), ("p", ")")]):
                stmts.append(("println", ex_format(cur[3][1])))
            else:
                raise ValueError("neither a `let` of a bodh call nor a `println!` of one format string")
        except ValueError as exc:
            fails.append(f"{EX_SOURCE}: statement {k} not understood ({exc}): {ex_show(cur)}")
        cur = []
    return stmts, fails


def ex_value(tok):
    """A corpus output token as a value of the example."""
    if isinstance(tok, float):
        return ("f64", bits(tok))
    if isinstance(tok, int):
        return ("int", tok)
    if isinstance(tok, str) and tok.startswith("e:") and tok.count(".") == 1:
        return ("enum",) + tuple(tok[2:].split("."))
    raise ValueError(f"no example value for the token {tok!r}")


def ex_fixed(w, p):
    """Rust's `{:.p}` of the f64 whose bits are w: its exact binary value rounded half to even at p decimals, `-` when
    the sign bit is set (−0.0 prints `-0.0`, as Rust does since 1.53). Not NaN or infinite."""
    e = (w >> 52) & 0x7ff
    if e == 0x7ff:
        raise ValueError(f"f:{w:016x} is NaN or infinite")
    m = (w & ((1 << 52) - 1)) | ((1 << 52) if e else 0)
    q = Fraction(m) * Fraction(2) ** (max(e, 1) - 1075) * 10 ** p
    n = q.numerator // q.denominator
    rem = q - n
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n % 2 == 1):
        n += 1
    digits = str(n).rjust(p + 1, "0")
    return ("-" if w >> 63 else "") + (digits if p == 0 else digits[:-p] + "." + digits[-p:])


def ex_debug(v):
    """Rust's derived Debug: an Option's `Some(..)` / `None`, a unit variant's name."""
    if v[0] == "option":
        return "None" if v[1] is None else f"Some({ex_debug(v[1])})"
    if v[0] == "enum":
        return v[2]
    raise ValueError(f"no Debug model for a {v[0]}")


def example_fails(root, source, expected):
    """basic.rs's text `source` re-derived against `expected` (bytes): (fails, the number of println! lines, the number
    of values). Each `let`'s value is the one golden row of its fn on its literals; each line is rendered by Rust's
    rules and the whole compared byte for byte."""
    stmts, fails = ex_parse(source)
    corpora, env, lines, nvalues = {}, {}, [], 0
    for st in stmts:
        if st[0] == "let":
            _, name, path, args, unwrap = st
            fn, module = "::".join(path), path[0]
            call = f"bodh::{fn}({', '.join(f'f:{v:016x}' if t == 'f' else f'i:{v}' for t, v in args)})"
            env.pop(name, None)
            if module not in MODULES:
                fails.append(f"{call}: {module} is no corpus module")
                continue
            if module not in corpora:
                try:
                    corpora[module] = read_corpus(root / "tests" / "golden" / f"{module}.tsv", module)
                except (OSError, ValueError) as exc:
                    fails.append(f"{call}: {module}.tsv unreadable: {exc}")
                    corpora[module] = []
            of_fn = [(k, ins, outs) for k, f, _c, ins, outs in corpora[module] if f == fn]
            hits = [(k, outs) for k, ins, outs in of_fn
                    if len(ins) == len(args) and all(
                        (isinstance(x, float) and t == "f" and bits(x) == v)
                        or (type(x) is int and t == "i" and x == v) for x, (t, v) in zip(ins, args))]
            if len(hits) != 1:
                fails.append(f"{call}: {len(hits)} rows of {module}.tsv match (lines "
                             f"{[k for k, _ in hits][:5]}), not exactly one")
                continue
            k, outs = hits[0]
            errs = any(any(isinstance(t, str) and t.startswith("E:") for t in o) for _k, _i, o in of_fn)
            nones = any(o == ["n:"] for _k, _i, o in of_fn)
            try:
                if len(outs) != 1:
                    raise ValueError(f"{len(outs)} output tokens, not one value")
                tok = outs[0]
                if unwrap:
                    if not (errs or nones):
                        raise ValueError("`.unwrap()` on a fn none of whose rows is an Err or a None")
                    if isinstance(tok, str) and tok[:2] in ("E:", "n:"):
                        raise ValueError(f"the example unwraps {tok}, which panics")
                    env[name] = ex_value(tok)
                else:
                    if errs or not nones:
                        raise ValueError("no `.unwrap()`, and the fn's rows do not show it returns an Option "
                                         "(some None, no Err)")
                    env[name] = ("option", None if tok == "n:" else ex_value(tok))
                nvalues += 1
            except ValueError as exc:
                fails.append(f"{call}: line {k} of {module}.tsv: {exc}")
            continue
        out = []
        for piece in st[1]:
            if piece[0] == "lit":
                out.append(piece[1])
                continue
            _, name, spec = piece
            try:
                if name not in env:
                    raise ValueError("no earlier `let` binds it to a value")
                v = env[name]
                if spec[0] == "debug":
                    out.append(ex_debug(v))
                elif v[0] == "f64":
                    out.append(ex_fixed(v[1], spec[1]))
                else:
                    raise ValueError(f"{{{name}:.{spec[1]}}} takes an f64, {name} is a {v[0]}")
            except ValueError as exc:
                fails.append(f"println! {len(lines) + 1}: {{{name}}}: {exc}")
                out.append("?")
        lines.append("".join(out) + "\n")
    if not fails:                       # the text is compared once every statement is understood and rendered
        want = "".join(lines).encode("utf-8")
        if want != expected:
            wl, gl = "".join(lines).split("\n"), expected.decode("utf-8", errors="replace").split("\n")
            wl = [ln + "\n" for ln in wl[:-1]] + wl[-1:] * (wl[-1] != "")         # each line with its newline
            gl = [ln + "\n" for ln in gl[:-1]] + gl[-1:] * (gl[-1] != "")
            i = next((i for i in range(max(len(wl), len(gl))) if wl[i:i + 1] != gl[i:i + 1]), None)
            if i is None:
                fails.append(f"{EX_EXPECTED}: its bytes differ from the re-derived text's")
            else:
                fails.append(f"{EX_EXPECTED} line {i + 1} differs: re-derived "
                             f"{wl[i] if i < len(wl) else '(no line)'!r}, the file has "
                             f"{gl[i] if i < len(gl) else '(no line)'!r}")
            if len(wl) != len(gl):
                fails.append(f"{EX_EXPECTED}: {len(gl)} lines, re-derived {len(wl)}")
    return fails, len(lines), nvalues


def check_example(root):
    """docs/examples/basic.expected, the stdout of rust-old/examples/basic.rs, re-derived from the example's text and
    the golden rows (each already proven by its module's check) and compared byte for byte. Returns (fails, a
    description)."""
    try:
        source = (root / EX_SOURCE).read_text(encoding="utf-8")
        expected = (root / EX_EXPECTED).read_bytes()
    except OSError as exc:
        return [f"unreadable: {exc}"], "not read"
    fails, nlines, nvalues = example_fails(root, source, expected)
    return fails, f"{nlines} lines, {nvalues} values, each a golden row"


def main(argv):
    root = Path(argv[1] if len(argv) > 1 else ".").resolve()
    gold = root / "tests" / "golden"
    listed = [l for l in (gold / "modules.txt").read_text(encoding="utf-8").split("\n") if l and not l.startswith("#")]
    total_fail = 0
    # The reference is the accurate value itself (ADR 0001): no correction overlay may exist, so the harness's inherited
    # corrected-oracle path stays inert.
    for overlay in sorted(gold.glob("*.cr.tsv")):
        print(f"{overlay.name}: a correction file; bodh's golden rows hold the accurate values themselves")
        total_fail += 1
    if listed != MODULES:
        print(f"modules.txt lists {listed}, validate.py knows {MODULES}")
        total_fail += 1
    for module in MODULES:
        try:
            rows = read_corpus(gold / f"{module}.tsv", module)
        except (OSError, ValueError) as exc:
            print(f"{module}: unreadable: {exc}")
            total_fail += 1
            continue
        if module == "constants":
            n, fails = check_constants(root, rows)
            detail = f"{n} constants read independently from rust-old/src"
        elif module == "json":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, reads, mapped = check_json(root, rows, notes)
            detail = (f"{len(rows) - reads} texts proved (round trip, shortest, closest, zmij's layout); {reads} "
                      f"documents re-read by model 2, {mapped} of them bayan's whole-document refusals (ADR 0002 "
                      f"row 16)")
        elif module == "psychophysics":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, nvar, reads, mapped, adr8 = check_psychophysics(root, rows, notes)
            detail = (f"{len(rows)} rows re-derived ({nvar} StevensExponent variants and their table read "
                      f"independently; {reads} documents re-read by model 2, {mapped} of them bayan's whole-document "
                      f"refusals; {adr8} usize rows past 2^63 noted as ADR 0002 row 8)")
        elif module == "learning":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, nvar, reads, mapped = check_learning(root, rows, notes)
            detail = (f"{len(rows)} rows re-derived ({nvar} ReinforcementSchedule variants and their table read "
                      f"independently; {reads} documents re-read by model 2, {mapped} of them bayan's whole-document "
                      f"refusals)")
        elif module == "decision":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_decision(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read} read independently)"
        elif module == "irt":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, reads, mapped, read = check_irt(root, rows, notes)
            detail = (f"{len(rows)} rows re-derived ({read}; {reads} documents re-read by model 2, {mapped} of them "
                      f"bayan's whole-document refusals)")
        elif module == "bridge":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_bridge(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read})"
        elif module == "cognition":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_cognition(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read})"
        elif module == "memory":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_memory(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read})"
        elif module == "attention":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_attention(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read})"
        elif module == "bayesian":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_bayesian(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read})"
        elif module == "perception":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_perception(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read})"
        elif module == "psychometrics":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_psychometrics(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read})"
        elif module == "emotion":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_emotion(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read})"
        elif module == "stress":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_stress(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read})"
        elif module == "motivation":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_motivation(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read})"
        elif module == "social":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_social(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read})"
        elif module == "development":
            notes = {}
            rows = read_corpus(gold / f"{module}.tsv", module, notes)
            fails, read = check_development(root, rows, notes)
            detail = f"{len(rows)} rows re-derived ({read})"
        elif module == "error":
            fails = check_error(root, rows)
            detail = f"{len(rows)} rows re-derived ({len(error_variants(root))} variants read independently)"
        else:
            fails = check_math(rows)
            detail = f"{len(rows)} rows re-derived"
        print(f"{module}: {detail}; " + ("all match" if not fails else f"{len(fails)} FAIL"))
        for line in fails[:20]:
            print("  " + line)
        total_fail += len(fails)
    fails, detail = check_example(root)
    print(f"example: {EX_EXPECTED} re-derived from {EX_SOURCE} ({detail}); "
          + ("all match" if not fails else f"{len(fails)} FAIL"))
    for line in fails[:20]:
        print("  " + line)
    total_fail += len(fails)
    print(f"MPFR {mpfr_ref.VERSION}; " + ("validate: every row matches" if total_fail == 0 else f"validate: {total_fail} failures"))
    return 1 if total_fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
