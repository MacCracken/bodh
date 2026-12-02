"""`error.tsv` (M1 part 1): Rust 1.1.0's src/error.rs, read as text and modeled.

- `error::variant` i:k → s:<name>: BodhError's variants in source order, so code k is the k-th variant (ADR 0002
  row 1: the codes follow the variant order).
- `error::display` s:<name> → s:<text>: thiserror's Display text up to its field, from each variant's
  `#[error("<text>: {0}")]`.
- `error::validate_finite`, `validate_positive`, `validate_non_negative`, `validate_unit` f:x → nothing for Ok(()),
  `E:InvalidParameter` for the refusal; `error::finite_result` f:x → f:x, or `E:ComputationError`. Over the special
  values, both zeros, the subnormals, the unit interval's ends and their neighbours, NaN patterns, and a seeded sweep.
All class A."""
import re
from pathlib import Path

from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng
from .tsv import Module, err, f, from_bits, bits, i, s

ROOT = Path(__file__).resolve().parents[3]


def variants():
    """[(name, display prefix)] in source order, from the `pub enum BodhError` block and its `#[error(...)]`s."""
    text = (ROOT / "rust-old" / "src" / "error.rs").read_text(encoding="utf-8")
    body = text[text.index("pub enum BodhError {"):]
    body = body[: body.index("\n}")]
    out = []
    for m in re.finditer(r'#\[error\("([^"]*)"\)\]\s*(\w+)\(', body):
        disp, name = m.groups()
        assert disp.endswith(": {0}"), disp
        out.append((name, disp[: -len(": {0}")]))
    return out


def values():
    pts = [0.0, -0.0, TINY, -TINY, MIN_POSITIVE, -MIN_POSITIVE, from_bits(0x000FFFFFFFFFFFFF), 0.5, 1.0, -1.0,
           from_bits(bits(1.0) + 1), from_bits(bits(1.0) - 1), -0.01, 1.01, 2.0, -2.0, 0.1, MAXF, -MAXF, INF, -INF,
           NAN, from_bits(0xFFF8000000000000), from_bits(0x7FF0000000000001), from_bits(0xFFFFFFFFFFFFFFFF), 2.5]
    r = Rng(0xE440)
    pts += [r.signed_log_uniform(-310.0, 308.0) for _ in range(150)]
    pts += [r.uniform(-1.5, 2.5) for _ in range(150)]
    return pts


def emit():
    m = Module("error")
    vs = variants()
    for k, (name, disp) in enumerate(vs, start=1):
        m.row("error::variant", "A", [i(k)], [s(name)])
    for name, disp in vs:
        m.row("error::display", "A", [s(name)], [s(disp)])
    checks = {
        "error::validate_finite": lambda x: S.is_finite(x),
        "error::validate_positive": lambda x: S.is_finite(x) and x > 0.0,
        "error::validate_non_negative": lambda x: S.is_finite(x) and x >= 0.0,
        "error::validate_unit": lambda x: S.is_finite(x) and 0.0 <= x <= 1.0,
    }
    for fn, ok in checks.items():
        for x in values():
            m.row(fn, "A", [f(x)], [] if ok(x) else [err("InvalidParameter")])
    for x in values():
        m.row("error::finite_result", "A", [f(x)], [f(x)] if S.is_finite(x) else [err("ComputationError")])
    return m
