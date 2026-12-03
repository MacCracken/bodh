"""The generated `src/<module>_data.cyr` files (port plan §5 step 6, §4.1): a module's fieldless enums and the literal
tables in its `match self` arms, read from rust-old/src's text by rustsrc.py, never retyped.

For each enum `E` with variants V0 … Vn−1 (1.1.0's declaration order, which is also its derived `Ord`):
- `enum BdhE { BDH_E_V0 = 0; … }`, append-only with explicit values (the Cyrius form of #[non_exhaustive]);
- `_BDH_E_COUNT`, the number of members;
- `bdh_e_name(v)`: the variant's name, the text serde writes for the unit variant, or 0 for a value that is no member
  (ADR 0002 rows 14 and 17);
- for each listed `fn <method>(self) -> f64` table, `bdh_e_<method>(v)`: the arm's literal, read through Python's
  correctly rounded decimal parse as rustc reads it, or NaN for a value that is no member (ADR 0002 row 17);
- for each listed `fn <method>(self) -> S` table of struct literals (BasicEmotion::canonical_affect), a constant a
  member and field, `_BDH_E_<METHOD>_<MEMBER>_<FIELD>`, and one private f64 table a field, `_bdh_e_<method>_<field>(v)`,
  NaN for a value that is no member; the module's `bdh_e_<method>(v, out)` fills the caller's S from them (ADR 0002
  row 2);
- for each listed `let <binding> = match <var> { E::V => <literal>, ... };` in a free function (stress_intensity's
  threat levels), the private f64 table `_bdh_e_<binding>(v)`, NaN for a value that is no member;
- for each listed `fn <method>(self) -> (f64, …)` table of tuple literals (PiagetStage::typical_age_range), one
  private f64 table an element, `_bdh_e_<method>_<k>(v)`; the module's `bdh_e_<method>(v, out)` fills the caller's
  `out` from them (ADR 0002 row 3).
And for each struct with an `impl Default`, `_BDH_S_DEFAULT_<FIELD>`: its default literals, which the module's
`BdhS_default(out)` writes (plan §8.3).
Names follow ADR 0002 row 15: `E` in snake case (`StevensExponent` → `stevens_exponent`, `STEVENS_EXPONENT`)."""
import re
import textwrap
from pathlib import Path

import rustsrc
from .m_constants import f64_literal

ROOT = Path(__file__).resolve().parents[3]


def comment(text, indent=""):
    """text as `#` comment lines of at most 120 columns."""
    return "".join(f"{indent}# {ln}\n" for ln in textwrap.wrap(text, 118 - len(indent), break_long_words=False,
                                                              break_on_hyphens=False))


def snake(name):
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def upper(name):
    return snake(name).upper()


def enum_source(module, enum, methods, struct_tables=(), fn_tables=(), tuple_tables=()):
    variants = rustsrc.enum_variants(ROOT, module, enum)
    doc, vdocs = rustsrc.enum_doc(ROOT, module, enum)
    e, E = snake(enum), upper(enum)
    out = [f"\n# Rust: {module}::{enum}\n"]
    out += [comment(d) for d in doc]
    out.append(f"enum Bdh{enum} {{\n")
    for k, v in enumerate(variants):
        out += [comment(d, "    ") for d in vdocs.get(v, [])]
        out.append(f"    BDH_{E}_{upper(v)} = {k};\n")
    out.append("}\n\n")
    out.append(comment(f"The number of {enum} members: BDH_{E}_* runs over [0, _BDH_{E}_COUNT)."))
    out.append(f"const _BDH_{E}_COUNT = {len(variants)};\n\n")
    out.append(comment(f"The {enum} variant's name, the text serde writes for it (\"{variants[0]}\"), or 0 for a value "
                       f"that is no member (ADR 0002 rows 14 and 17)."))
    out.append(f"#must_use\n#pure\nfn bdh_{e}_name(v): i64 {{\n    match v {{\n")
    for v in variants:
        out.append(f"        BDH_{E}_{upper(v)} => {{ return \"{v}\"; }}\n")
    out.append("        _ => { return 0; }\n    }\n    return 0;\n}\n")
    for method in methods:
        table = rustsrc.method_table(ROOT, module, enum, method)
        if set(table) != set(variants):
            raise ValueError(f"{module}::{enum}::{method}: the table covers {sorted(table)}, the enum {variants}")
        out.append("\n" + comment(f"Rust's `{enum}::{method}`, its `match self` table; NaN for a value that is no "
                                  f"member (ADR 0002 row 17)."))
        out.append(f"#must_use\n#pure\nfn bdh_{e}_{method}(v): f64 {{\n    match v {{\n")
        for v in variants:
            lit = f64_literal(table[v])
            if lit is None:
                raise ValueError(f"{module}::{enum}::{method}::{v}: {table[v]!r} has no positional literal")
            out.append(f"        BDH_{E}_{upper(v)} => {{ return {lit}; }}\n")
        out.append("        _ => {\n            var nan: f64 = _BDH_F64_NAN;\n            return nan;\n        }\n"
                   "    }\n    var none: f64 = _BDH_F64_NAN;\n    return none;\n}\n")
    for method, struct in struct_tables:
        table = rustsrc.method_struct_table(ROOT, module, enum, method, struct)
        if set(table) != set(variants):
            raise ValueError(f"{module}::{enum}::{method}: the table covers {sorted(table)}, the enum {variants}")
        M = method.upper()
        out.append("\n" + comment(f"Rust's `{enum}::{method}`, its `match self` table of {struct} literals, as constants "
                                  f"_BDH_{E}_{M}_<MEMBER>_<FIELD> (for code that steps through the members unrolled)."))
        for v in variants:
            for name, _ in rustsrc.struct_fields(ROOT, module, struct):
                lit = f64_literal(table[v][name])
                if lit is None:
                    raise ValueError(f"{module}::{enum}::{method}::{v}.{name}: no positional literal")
                out.append(f"const _BDH_{E}_{M}_{upper(v)}_{name.upper()} = {lit};\n")
        for name, _ in rustsrc.struct_fields(ROOT, module, struct):
            out.append("\n" + comment(f"Rust's `{enum}::{method}`, its `match self` table of {struct} literals: the "
                                      f"`{name}` field; NaN for a value that is no member (ADR 0002 row 17)."))
            out.append(f"#must_use\n#pure\nfn _bdh_{e}_{method}_{name}(v): f64 {{\n    match v {{\n")
            for v in variants:
                lit = f64_literal(table[v][name])
                if lit is None:
                    raise ValueError(f"{module}::{enum}::{method}::{v}.{name}: no positional literal")
                out.append(f"        BDH_{E}_{upper(v)} => {{ return {lit}; }}\n")
            out.append("        _ => {\n            var nan: f64 = _BDH_F64_NAN;\n            return nan;\n        }\n"
                       "    }\n    var none: f64 = _BDH_F64_NAN;\n    return none;\n}\n")
    for method, arity in tuple_tables:
        table = rustsrc.method_tuple_table(ROOT, module, enum, method, arity)
        if set(table) != set(variants):
            raise ValueError(f"{module}::{enum}::{method}: the table covers {sorted(table)}, the enum {variants}")
        for k in range(arity):
            out.append("\n" + comment(f"Rust's `{enum}::{method}`, its `match self` table of {arity}-tuples: element {k}; "
                                      f"NaN for a value that is no member (ADR 0002 row 17)."))
            out.append(f"#must_use\n#pure\nfn _bdh_{e}_{method}_{k}(v): f64 {{\n    match v {{\n")
            for v in variants:
                lit = f64_literal(table[v][k])
                if lit is None:
                    raise ValueError(f"{module}::{enum}::{method}::{v}[{k}]: no positional literal")
                out.append(f"        BDH_{E}_{upper(v)} => {{ return {lit}; }}\n")
            out.append("        _ => {\n            var nan: f64 = _BDH_F64_NAN;\n            return nan;\n        }\n"
                       "    }\n    var none: f64 = _BDH_F64_NAN;\n    return none;\n}\n")
    for fn, binding in fn_tables:
        table = rustsrc.fn_match_table(ROOT, module, fn, binding, enum)
        if set(table) != set(variants):
            raise ValueError(f"{module}::{fn}::{binding}: the table covers {sorted(table)}, the enum {variants}")
        out.append("\n" + comment(f"Rust's `{fn}`: its `let {binding} = match` table over {enum}; NaN for a value "
                                  f"that is no member (ADR 0002 row 17)."))
        out.append(f"#must_use\n#pure\nfn _bdh_{e}_{binding}(v): f64 {{\n    match v {{\n")
        for v in variants:
            lit = f64_literal(table[v])
            if lit is None:
                raise ValueError(f"{module}::{fn}::{binding}::{v}: no positional literal")
            out.append(f"        BDH_{E}_{upper(v)} => {{ return {lit}; }}\n")
        out.append("        _ => {\n            var nan: f64 = _BDH_F64_NAN;\n            return nan;\n        }\n"
                   "    }\n    var none: f64 = _BDH_F64_NAN;\n    return none;\n}\n")
    return "".join(out)


def defaults_source(module, struct):
    """`_BDH_<STRUCT>_DEFAULT_<FIELD>` for each field of 1.1.0's `impl Default for <struct>`, in field order."""
    S = upper(struct)
    vals = rustsrc.default_values(ROOT, module, struct)
    fields = rustsrc.struct_fields(ROOT, module, struct)
    if [n for n, _ in fields] != list(vals):
        raise ValueError(f"{module}::{struct}: Default names {list(vals)}, the struct {[n for n, _ in fields]}")
    out = [f"\n# Rust: {module}::{struct}'s `impl Default`, field by field ({struct}'s order).\n"]
    for name, ty in fields:
        v = vals[name]
        if ty in ("f64", "f32"):
            lit = f64_literal(float(v))
            if lit is None:
                raise ValueError(f"{module}::{struct}.{name}: {v!r} has no positional literal")
        else:
            lit = str(int(v))
        out.append(f"const _BDH_{S}_DEFAULT_{name.upper()} = {lit};\n")
    return "".join(out)


def source(module, enums, defaults=()):
    """The text of src/<module>_data.cyr: `enums` is [(enum name, [f64 method tables])], optionally followed by
    [(struct-literal method table, its struct)], [(free fn, its `let` binding of a match table)] and [(tuple-literal
    method table, its arity)], `defaults` the structs whose `impl Default` it carries."""
    head = (f"# bodh — {module}'s enums and tables\n"
            "#\n"
            f"# GENERATED by scripts/golden/gen.py from rust-old/src/{module}.rs (bodh 1.1.0). Do not edit.\n"
            f"# Regenerate: python3 -I -B scripts/golden/gen.py . --only {module}\n"
            "#\n"
            "# Each fieldless enum's members in 1.1.0's declaration order, their serde names, and the literal tables of its\n"
            "# `match self` methods; each struct's `impl Default` values (scripts/golden/emit/datafile.py). The golden rows\n"
            "# pin every value, and validate.py reads them again with its own reader.\n")
    return (head + "".join(enum_source(module, *entry) for entry in enums)
            + "".join(defaults_source(module, s) for s in defaults))
