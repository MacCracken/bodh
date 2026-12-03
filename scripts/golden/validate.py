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
- class C: MPFR through mpfr_ref.py's binding, the one shared piece (a mechanical call).

Every module's rows are also checked for format: header, row count, classes, and the class each fn must have."""
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mpfr_ref  # noqa: E402

MODULES = ["constants", "math", "error", "json"]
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

CLASS_OF = {"f64::exp": "C", "f64::ln": "C", "f64::ln_1p": "C", "f64::log2": "C", "f64::powf": "C",
            "f64::tanh": "C", "f64::atan2": "C", "f64::powi": "C", "f64::powi2": "B", "f64::sqrt": "A",
            "f64::abs": "A", "f64::max": "A", "f64::min": "A", "f64::clamp": "A", "math::clamp01": "A",
            "f64::is_finite": "A", "f64::is_nan": "A", "f64::is_normal": "A", "f64::sum": "A", "usize::as_f64": "A",
            "usize::saturating_add": "A", "f32::add": "A", "f32::sub": "A"}
MPFR_UNARY = {"f64::exp": "exp", "f64::ln": "ln", "f64::ln_1p": "ln_1p", "f64::log2": "log2", "f64::tanh": "tanh"}


def expected_math(fn, ins):
    """The value the row must hold, or a check function (for sqrt)."""
    if fn in MPFR_UNARY:
        return mpfr_ref.cr(MPFR_UNARY[fn], ins[0])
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
        raise ValueError(f"no model for {ty}")


ERROR_NAMES = []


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
    """Why bayan 1.11.1 refuses a whole document that serde_json reads: a duplicate key in any object (keys compared
    decoded), nesting past 128 levels, or a lone surrogate escape in any string; None when there is none of these.
    pramana's model; only meaningful on a document serde_json accepted, which is well formed."""
    b, n = doc, len(doc)
    pos = [0]

    def ws():
        while pos[0] < n and b[pos[0]] in JSON_WS:
            pos[0] += 1

    def hexval(at):
        return int(b[at:at + 4], 16)

    def string() -> bytes:
        pos[0] += 1
        out = bytearray()
        while True:
            c = b[pos[0]]
            pos[0] += 1
            if c == 0x22:
                return bytes(out)
            if c != 0x5C:
                out.append(c)
                continue
            e = b[pos[0]]
            pos[0] += 1
            if e != 0x75:
                out.append({0x62: 8, 0x66: 12, 0x6E: 10, 0x72: 13, 0x74: 9}.get(e, e))
                continue
            cp = hexval(pos[0])
            pos[0] += 4
            if 0xDC00 <= cp <= 0xDFFF:
                raise BayanRefusal("a lone low surrogate")
            if 0xD800 <= cp <= 0xDBFF:
                if b[pos[0]:pos[0] + 2] != b"\\u" or not 0xDC00 <= hexval(pos[0] + 2) <= 0xDFFF:
                    raise BayanRefusal("a lone high surrogate")
                cp = 0x10000 + ((cp - 0xD800) << 10) + (hexval(pos[0] + 2) - 0xDC00)
                pos[0] += 6
            out += chr(cp).encode("utf-8", "surrogatepass")

    def value(depth):
        ws()
        c = b[pos[0]]
        if c in (0x5B, 0x7B):
            if depth + 1 > 128:
                raise BayanRefusal("nesting past 128 levels")
            close = 0x5D if c == 0x5B else 0x7D
            pos[0] += 1
            keys = set()
            ws()
            if b[pos[0]] == close:
                pos[0] += 1
                return
            while True:
                if c == 0x7B:
                    ws()
                    key = string()
                    if key in keys:
                        raise BayanRefusal("a duplicate key")
                    keys.add(key)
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
    print(f"MPFR {mpfr_ref.VERSION}; " + ("validate: every row matches" if total_fail == 0 else f"validate: {total_fail} failures"))
    return 1 if total_fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
