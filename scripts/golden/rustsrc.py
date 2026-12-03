"""Readers of the functional spec, rust-old/src (bodh 1.1.0), as text (ADR 0001: never built or run).

gen.py's reading. validate.py has its own, written separately (port plan §3.2), and the two must agree.

- `library_text(path)`: a module's library code, without its `#[cfg(test)] mod tests` and without comments.
- `constants(root)`: every `const` item of the library code, top-level or local to a fn, scalar or `[f64; N]`, as
  path → value, plus every Rust std float constant the code names. A path is `module::NAME`, `module::fn::NAME` for a
  fn-local one, and `module::fn::NAME[k]` for an array element; a std constant is `f64::EPSILON`.
- `public_constants(root)`: the paths of the `pub const` items at a module's top level.

A float literal is read with Python's `float()`, which rounds a decimal correctly, as rustc does."""
import math
import re
import sys
from pathlib import Path

STD_CONSTANTS = [  # (path, the spellings that name it, value)
    ("f64::EPSILON", ["f64::EPSILON"], sys.float_info.epsilon),
    ("f64::MIN_POSITIVE", ["f64::MIN_POSITIVE"], sys.float_info.min),
    ("f64::MAX", ["f64::MAX"], sys.float_info.max),
    ("f64::INFINITY", ["f64::INFINITY"], math.inf),
    ("f64::NEG_INFINITY", ["f64::NEG_INFINITY"], -math.inf),
    ("f64::NAN", ["f64::NAN"], math.nan),
    ("f64::consts::PI", ["consts::PI"], math.pi),
    ("f64::consts::E", ["consts::E"], math.e),
    ("f64::consts::SQRT_2", ["consts::SQRT_2"], math.sqrt(2.0)),
    ("f64::consts::FRAC_PI_2", ["consts::FRAC_PI_2"], math.pi / 2),
    ("f64::consts::FRAC_PI_4", ["consts::FRAC_PI_4"], math.pi / 4),
    ("f64::consts::LN_2", ["consts::LN_2"], math.log(2.0)),
]


def modules(root):
    """(module name, path) for every library source file, sorted by name."""
    return sorted((p.stem, p) for p in (Path(root) / "rust-old" / "src").glob("*.rs"))


def strip_comments(text):
    """The text with every `//` comment (doc comments included) and `/* */` block removed, string and char literals
    kept intact. Line breaks are kept, so line numbers survive."""
    out = []
    k, n = 0, len(text)
    while k < n:
        c = text[k]
        if c == '"':
            j = k + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[k:j + 1])
            k = j + 1
        elif c == "'" and k + 2 < n and (text[k + 2] == "'" or (text[k + 1] == "\\" and "'" in text[k + 2:k + 6])):
            j = text.index("'", k + 2)
            out.append(text[k:j + 1])
            k = j + 1
        elif text.startswith("//", k):
            j = text.find("\n", k)
            k = n if j < 0 else j
        elif text.startswith("/*", k):
            j = text.index("*/", k + 2)
            out.append("\n" * text.count("\n", k, j))
            k = j + 2
        else:
            out.append(c)
            k += 1
    return "".join(out)


def library_text(path):
    text = Path(path).read_text(encoding="utf-8")
    k = text.find("#[cfg(test)]\nmod tests")
    if k >= 0:
        text = text[:k]
    return strip_comments(text)


def rust_float(token):
    t = token.strip().rstrip(",").replace("_", "")
    if t.endswith("f64"):
        t = t[:-3]
    return float(t)


def rust_int(token):
    t = token.strip().rstrip(",").replace("_", "")
    for suffix in ("usize", "u64", "u32", "i64", "i32"):
        if t.endswith(suffix):
            t = t[: -len(suffix)]
    return int(t)


_CONST = re.compile(r"^(\s*)(pub(?:\([a-z]+\))? )?const (\w+): ([^=]+?)\s*=\s*(.*)$")
_FN = re.compile(r"^\s*(?:pub(?:\([a-z]+\))? )?(?:const )?fn (\w+)")


def _enclosing_fn(lines, at):
    """The fn a const at line `at` sits in, or None at a module's top level (or in an impl, with no fn)."""
    indent = len(lines[at]) - len(lines[at].lstrip())
    if indent == 0:
        return None
    for line in reversed(lines[:at]):
        if not line.strip() or len(line) - len(line.lstrip()) >= indent:
            continue
        m = _FN.match(line)
        if m:
            return m.group(1)
    return None


def constants(root):
    """Every const in rust-old/src's library code and every std float constant it names, path → value."""
    out, texts = {}, []
    for module, path in modules(root):
        text = library_text(path)
        texts.append(text)
        lines = text.split("\n")
        k = 0
        while k < len(lines):
            m = _CONST.match(lines[k])
            if not m:
                k += 1
                continue
            name, ty, rhs = m.group(3), m.group(4).strip(), m.group(5).strip()
            scope = _enclosing_fn(lines, k)
            base = f"{module}::{scope}" if scope else module
            if ty.startswith("[f64;"):
                count = int(ty[len("[f64;"):].rstrip("]").strip())
                k += 1
                values = []
                while lines[k].strip() != "];":
                    if lines[k].strip():
                        values.append(rust_float(lines[k]))
                    k += 1
                if len(values) != count:
                    raise ValueError(f"{base}::{name}: {len(values)} values for [f64; {count}]")
                for idx, val in enumerate(values):
                    out[f"{base}::{name}[{idx}]"] = val
                k += 1
                continue
            expr = rhs.rstrip(";")
            out[f"{base}::{name}"] = rust_float(expr) if ty == "f64" else rust_int(expr)
            k += 1
    for path, spellings, value in STD_CONSTANTS:
        if any(re.search(re.escape(sp) + r"(?![A-Za-z0-9_])", t) for sp in spellings for t in texts):
            out[path] = value
    return out


def enum_variants(root, module, name):
    """The variants of the fieldless `pub enum <name>` in rust-old/src/<module>.rs, in declaration order."""
    text = library_text(Path(root) / "rust-old" / "src" / f"{module}.rs")
    m = re.search(r"\bpub enum %s \{(.*?)\n\}" % re.escape(name), text, re.S)
    if not m:
        raise ValueError(f"{module}::{name}: no `pub enum` block")
    body = [ln.strip() for ln in m.group(1).split("\n") if ln.strip()]
    out = []
    for ln in body:
        v = re.fullmatch(r"(\w+),?", ln)
        if not v:
            raise ValueError(f"{module}::{name}: not a fieldless variant: {ln!r}")
        out.append(v.group(1))
    return out


def enum_doc(root, module, name):
    """(the enum's first doc paragraph, {variant: its doc lines}) from rust-old/src/<module>.rs's raw text."""
    lines = (Path(root) / "rust-old" / "src" / f"{module}.rs").read_text(encoding="utf-8").split("\n")
    at = next(k for k, ln in enumerate(lines) if re.match(r"pub enum %s \{" % re.escape(name), ln))

    def doc_above(k):
        doc = []
        j = k - 1
        while j >= 0 and (lines[j].lstrip().startswith("///") or lines[j].lstrip().startswith("#[")):
            if lines[j].lstrip().startswith("///"):
                doc.insert(0, lines[j].lstrip()[3:].strip())
            j -= 1
        para = []
        for d in doc:
            if not d:
                break
            para.append(d)
        return para

    variants = {}
    k = at + 1
    while lines[k].strip() != "}":
        v = re.fullmatch(r"\s*(\w+),?", lines[k])
        if v:
            variants[v.group(1)] = doc_above(k)
        k += 1
    return doc_above(at), variants


def method_table(root, module, ty, method):
    """{variant: f64} of `impl <ty>`'s `fn <method>(self) -> f64 { match self { Self::A => <literal>, ... } }`, from
    rust-old/src/<module>.rs's library text. An arm may name several variants (`Self::A | Self::B => ...`)."""
    text = library_text(Path(root) / "rust-old" / "src" / f"{module}.rs")
    im = re.search(r"\nimpl %s \{" % re.escape(ty), text)
    if not im:
        raise ValueError(f"{module}: no `impl {ty}` block")
    fm = re.compile(r"\bpub fn %s\(self\) -> f64 \{\s*match self \{(.*?)\n\s*\}\s*\n\s*\}" % re.escape(method), re.S)
    m = fm.search(text, im.end())
    if not m:
        raise ValueError(f"{module}::{ty}::{method}: no `match self` table returning f64")
    out = {}
    for arm in re.finditer(r"((?:Self::\w+\s*\|\s*)*Self::\w+)\s*=>\s*([-0-9._eE]+(?:_?f64)?),", m.group(1)):
        for v in re.findall(r"Self::(\w+)", arm.group(1)):
            if v in out:
                raise ValueError(f"{module}::{ty}::{method}: {v} twice")
            out[v] = rust_float(arm.group(2))
    return out


def method_struct_table(root, module, ty, method, struct):
    """{variant: {field: f64}} of `impl <ty>`'s `fn <method>(self) -> <struct> { match self { Self::A => <struct> {
    field: <literal>, ... }, ... } }` (BasicEmotion::canonical_affect), from rust-old/src/<module>.rs's library text,
    each arm's fields in the struct's declaration order."""
    text = library_text(Path(root) / "rust-old" / "src" / f"{module}.rs")
    im = re.search(r"\nimpl %s \{" % re.escape(ty), text)
    if not im:
        raise ValueError(f"{module}: no `impl {ty}` block")
    fm = re.compile(r"\bpub fn %s\(self\) -> %s \{\s*match self \{(.*?)\n\s*\}\s*\n\s*\}"
                    % (re.escape(method), re.escape(struct)), re.S)
    m = fm.search(text, im.end())
    if not m:
        raise ValueError(f"{module}::{ty}::{method}: no `match self` table returning {struct}")
    names = [n for n, _ in struct_fields(root, module, struct)]
    out = {}
    for arm in re.finditer(r"Self::(\w+)\s*=>\s*%s\s*\{(.*?)\}" % re.escape(struct), m.group(1), re.S):
        fields = re.findall(r"(\w+):\s*([-0-9._eE]+(?:_?f64)?),?", arm.group(2))
        if [n for n, _ in fields] != names:
            raise ValueError(f"{module}::{ty}::{method}::{arm.group(1)}: fields {fields}, the struct {names}")
        if arm.group(1) in out:
            raise ValueError(f"{module}::{ty}::{method}: {arm.group(1)} twice")
        out[arm.group(1)] = {n: rust_float(lit) for n, lit in fields}
    return out


def fn_match_table(root, module, fn, binding, enum):
    """{variant: f64} of `let <binding> = match <var> { <enum>::A => <literal>, ... };` inside `pub fn <fn>(...)` in
    rust-old/src/<module>.rs's library text (stress_intensity's threat levels). An arm may name several variants."""
    text = library_text(Path(root) / "rust-old" / "src" / f"{module}.rs")
    fm = re.search(r"\bpub fn %s\(" % re.escape(fn), text)
    if not fm:
        raise ValueError(f"{module}: no `pub fn {fn}`")
    m = re.compile(r"\blet %s = match \w+ \{(.*?)\n\s*\};" % re.escape(binding), re.S).search(text, fm.end())
    if not m:
        raise ValueError(f"{module}::{fn}: no `let {binding} = match ... {{ ... }};`")
    out = {}
    pat = r"((?:%s::\w+\s*\|\s*)*%s::\w+)\s*=>\s*([-0-9._eE]+(?:_?f64)?),"
    for arm in re.finditer(pat % (re.escape(enum), re.escape(enum)), m.group(1)):
        for v in re.findall(r"%s::(\w+)" % re.escape(enum), arm.group(1)):
            if v in out:
                raise ValueError(f"{module}::{fn}::{binding}: {v} twice")
            out[v] = rust_float(arm.group(2))
    return out


def method_tuple_table(root, module, ty, method, arity):
    """{variant: [f64] * arity} of `impl <ty>`'s `fn <method>(self) -> (f64, …) { match self { Self::A => (<literal>,
    …), ... } }` (PiagetStage::typical_age_range), from rust-old/src/<module>.rs's library text."""
    text = library_text(Path(root) / "rust-old" / "src" / f"{module}.rs")
    im = re.search(r"\nimpl %s \{" % re.escape(ty), text)
    if not im:
        raise ValueError(f"{module}: no `impl {ty}` block")
    tup = r"\(" + r",\s*".join(["f64"] * arity) + r"\)"
    fm = re.compile(r"\bpub fn %s\(self\) -> %s \{\s*match self \{(.*?)\n\s*\}\s*\n\s*\}" % (re.escape(method), tup),
                    re.S)
    m = fm.search(text, im.end())
    if not m:
        raise ValueError(f"{module}::{ty}::{method}: no `match self` table returning a {arity}-tuple of f64")
    lit = r"([-0-9._eE]+(?:_?f64)?)"
    out = {}
    for arm in re.finditer(r"Self::(\w+)\s*=>\s*\(" + r",\s*".join([lit] * arity) + r"\),", m.group(1)):
        if arm.group(1) in out:
            raise ValueError(f"{module}::{ty}::{method}: {arm.group(1)} twice")
        out[arm.group(1)] = [rust_float(arm.group(k + 2)) for k in range(arity)]
    return out


def struct_fields(root, module, name):
    """[(field, Rust type)] of `pub struct <name> { pub field: Type, ... }` in rust-old/src/<module>.rs, in order."""
    text = library_text(Path(root) / "rust-old" / "src" / f"{module}.rs")
    m = re.search(r"\bpub struct %s \{(.*?)\n\}" % re.escape(name), text, re.S)
    if not m:
        raise ValueError(f"{module}::{name}: no `pub struct` block")
    out = []
    for ln in m.group(1).split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        f = re.fullmatch(r"pub (\w+): ([\w<>]+),?", ln)
        if not f:
            raise ValueError(f"{module}::{name}: not a plain pub field: {ln!r}")
        out.append((f.group(1), f.group(2)))
    return out


def default_values(root, module, name):
    """{field: value} of `impl Default for <name> { fn default() -> Self { Self { field: <literal>, ... } } }` in
    rust-old/src/<module>.rs: an int for an integer literal, a float (correctly rounded, as rustc reads it) for a float
    one."""
    text = library_text(Path(root) / "rust-old" / "src" / f"{module}.rs")
    m = re.search(r"\bimpl Default for %s \{\s*fn default\(\) -> Self \{\s*Self \{(.*?)\}\s*\}\s*\}"
                  % re.escape(name), text, re.S)
    if not m:
        raise ValueError(f"{module}::{name}: no `impl Default` of a `Self {{ ... }}` literal")
    out = {}
    for ln in m.group(1).split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        f = re.fullmatch(r"(\w+): ([-0-9._eE]+(?:_?(?:f64|f32|usize|u32))?),?", ln)
        if not f:
            raise ValueError(f"{module}::{name}: not a literal field: {ln!r}")
        lit = f.group(2)
        out[f.group(1)] = rust_float(lit.replace("f32", "")) if ("." in lit or "e" in lit.lower()) else rust_int(lit)
    return out


def public_constants(root):
    """`pub const` items at a module's top level: the public constants (decision's five TK92 values)."""
    out = set()
    for module, path in modules(root):
        for line in library_text(path).split("\n"):
            m = re.match(r"pub const (\w+):", line)
            if m:
                out.add(f"{module}::{m.group(1)}")
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    pub = public_constants(root)
    for p, val in constants(root).items():
        print(("pub " if p in pub else "    ") + p, repr(val))
