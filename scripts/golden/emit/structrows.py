"""Golden rows for a module's structs' JSON (M2 part 4 on; ADR 0004): serde derive's text written and read, the fields
read from rust-old/src by rustsrc.py. validate.py proves each text and re-reads each document with its own model.

- `<module>::<Struct>::to_json` one token per field in declaration order → s:<serde_json's compact text>: the fields in
  order, an f64 through serde_json's printer (emit/m_json.py's model: zmij's shortest digits, `null` for NaN and ±∞);
- `<module>::<Struct>::from_json` s:<document> → one token per field, or E:Deserialize: serde_json 1.0.154 with
  `float_roundtrip` (emit/serde_read.py), over the map and sequence forms, every field missing or twice, unknown members
  (M1's 27 kinds of skipped member among them), a bad value per field, and one-byte mutations. A note names ADR 0002
  row 16 where bayan refuses a document serde_json reads.
Field kinds so far: f64. A later part adds its kinds here."""
from pathlib import Path

import rustsrc
from . import serde_read as R
from .m_json import SKIPS, json_float
from .tsv import err, f, s

ROOT = Path(__file__).resolve().parents[3]


def fields(module, struct):
    out = rustsrc.struct_fields(ROOT, module, struct)
    for name, ty in out:
        if ty not in KINDS:
            raise ValueError(f"{module}::{struct}.{name}: no JSON rows for {ty} yet")
    return out


def _f64_text(x):
    return json_float(x, "f64")


def _f64_random(r):
    k = r.int(0, 9)
    if k == 0:
        return str(r.int(0, 1000))                       # an integer: serde_json reads it as u64 as f64
    if k == 1:
        return "%.3e" % r.signed_log_uniform(-300.0, 300.0)
    return json_float(r.signed_log_uniform(-5.0, 5.0), "f64")


# kind → (token of a value, its serde_json text, a random document value, bad values serde_json refuses)
KINDS = {
    "f64": (f, _f64_text, _f64_random, ["null", '"1"', "[1]", "true", "1e400", "{}", "-1e309", "NaN", "Infinity"]),
}


def text(fs, values):
    return "{" + ",".join('"%s":%s' % (name, KINDS[ty][1](x)) for (name, ty), x in zip(fs, values)) + "}"


def to_json_rows(m, module, struct, grid):
    fs = fields(module, struct)
    for values in grid:
        m.row(f"{module}::{struct}::to_json", "A", [KINDS[ty][0](x) for (_, ty), x in zip(fs, values)],
              [s(text(fs, values))])


def docs(fs, r):
    names = [n for n, _ in fs]

    def parts():
        return {n: KINDS[ty][2](r) for n, ty in fs}

    def obj(pairs, sep=","):
        return ("{" + sep.join('"%s":%s' % (k, x) for k, x in pairs) + "}").encode("latin-1")

    out = []
    for _ in range(40):
        p = parts()
        order = names[:]
        for k in range(len(order) - 1, 0, -1):
            j = r.int(0, k)
            order[k], order[j] = order[j], order[k]
        out.append(obj([(k, p[k]) for k in names]))
        out.append(obj([(k, p[k]) for k in order], sep=[",", " , ", ",\n  "][r.int(0, 2)]))
        out.append(("[" + ",".join(p[k] for k in names) + "]").encode())
    p = parts()
    base = [(k, p[k]) for k in names]
    for k in range(len(names)):
        out.append(obj(base[:k] + base[k + 1:]))                  # a field missing
        out.append(obj(base + [base[k]]))                         # a field twice
    for skip in SKIPS:
        out.append(obj(base[:1] + [("zz", skip)] + base[1:]))
    out.append(obj([("zz", "1")] + base + [("zz", "2")]))         # an unknown key twice
    out.append(obj([("\\u%04x" % ord(names[0][0]) + names[0][1:], p[names[0]])] + base[1:]))   # a known key, escaped
    out.append(obj(base + [("\xff", "1")]))                      # an unknown key that is not UTF-8
    out.append(obj(base + [("\\udc00", "1")]))                  # one with a lone surrogate
    for (name, ty) in fs:
        for bad in KINDS[ty][3]:
            out.append(obj([(x, bad if x == name else p[x]) for x in names]))
    out.append(("[" + ",".join(p[k] for k in names[:-1]) + "]").encode())
    out.append(("[" + ",".join(p[k] for k in names) + ",1]").encode())
    out += [b"[]", b"{}", b"1", b"null", b'"x"', b"", b" \n" + obj(base) + b" \t"]
    pristine = out[:120]
    pool = b'{}[],:"\\ 0123456789eE.-+tnfu\x00\x1f\xff'
    for d in pristine:                                             # one-byte mutations
        for _ in range(2):
            if not d:
                continue
            k = r.int(0, len(d) - 1)
            op = r.int(0, 2)
            c = pool[r.int(0, len(pool) - 1):][:1]
            if op == 0:
                out.append(d[:k] + d[k + 1:])
            elif op == 1:
                out.append(d[:k] + c + d[k:])
            else:
                out.append(d[:k] + c + d[k + 1:])
    return out


def from_json_rows(m, module, struct, r):
    fs = fields(module, struct)
    R.STRUCTS[struct] = list(fs)
    for doc in docs(fs, r):
        toks, bayan = R.serde_read(struct, doc)
        outs = [err("Deserialize") if t[0] == "E" else f(t[1]) for t in toks]
        note = None if bayan is None else "ADR 0002 row 16: bayan refuses the document (%s)" % bayan
        m.row(f"{module}::{struct}::from_json", "A", [s(doc)], outs, note)
