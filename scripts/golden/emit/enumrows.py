"""Golden rows for a module's fieldless enums (M2 on): each `match self` table, and the serde_json text written and
read (ADR 0004). The variants and tables come from rustsrc.py's reading of rust-old/src, as the generated
src/<module>_data.cyr does (emit/datafile.py); validate.py reads them again its own way.

- `<module>::<Enum>::<method>` e:<Enum>.<Variant> → f:<the arm's literal> (A), one row a variant;
- `<module>::<Enum>::to_json` e: → s:"<Variant>" (A), one row a variant;
- `<module>::<Enum>::from_json` s:<document> → e: or E:Deserialize (A): each variant in both of serde's unit-variant
  forms, then the near and the malformed, with serde_json 1.0.154's verdict from serde_read.py and a note naming ADR 0002
  row 16 where bayan refuses a document whole."""
from pathlib import Path

import rustsrc
from . import serde_read as R
from .tsv import e, err, f, s

ROOT = Path(__file__).resolve().parents[3]


def table_rows(m, module, enum, method):
    names = rustsrc.enum_variants(ROOT, module, enum)
    values = rustsrc.method_table(ROOT, module, enum, method)
    for n in names:
        m.row(f"{module}::{enum}::{method}", "A", [e(enum, n)], [f(values[n])])


def unit_enum_docs(names):
    """Documents for a unit enum: each name in both of serde's unit-variant forms, then the malformed and the near."""
    out = []
    for n in names:
        b = n.encode()
        out += [b'"' + b + b'"', b' "' + b + b'"\n', b'{"' + b + b'":null}', b'{ "' + b + b'" : null }',
                b'"' + b.lower() + b'"', b'"' + b.upper() + b'"', b'{"' + b + b'":1}', b'{"' + b + b'":{}}',
                b'"' + b + b'" x', b'"' + b[:-1] + b'"', b'"' + b + b'\\u0000"', b'["' + b + b'"]',
                b'"' + b"".join(b"\\u%04x" % c for c in b) + b'"', b'"' + b + b'\xff"', b'"' + b,
                b'{"' + b + b'":null', b'{"' + b + b'":null,"' + b + b'":null}']
    first = names[0].encode()
    out += [b'0', b'5', b'6', b'-1', b'null', b'true', b'""', b'{}', b'[]', b'"Nope"', b'{"Nope":null}', b'"\\ud800"',
            b'{"\\ud800":null}', b'"' + first + b'"\x00', b'{"' + first + b'":nul}', b'{"' + first + b'":null,}', b'',
            b'{"' + first + b'":null} ', b'{"' + first + b'" null}']
    return out


def json_rows(m, module, enum):
    names = rustsrc.enum_variants(ROOT, module, enum)
    R.UNIT_ENUMS[enum] = list(names)
    for n in names:
        m.row(f"{module}::{enum}::to_json", "A", [e(enum, n)], [s('"%s"' % n)])
    for doc in unit_enum_docs(names):
        toks, bayan = R.serde_read(enum, doc)
        outs = [err("Deserialize") if t[0] == "E" else e(t[1], t[2]) for t in toks]
        note = None if bayan is None else "ADR 0002 row 16: bayan refuses the document (%s)" % bayan
        m.row(f"{module}::{enum}::from_json", "A", [s(doc)], outs, note)
