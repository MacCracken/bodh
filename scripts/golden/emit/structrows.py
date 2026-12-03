"""Golden rows for a module's structs' JSON (M2 part 4 on; ADR 0004): serde derive's text written and read, the fields
read from rust-old/src by rustsrc.py. validate.py proves each text and re-reads each document with its own model.

- `<module>::<Struct>::to_json` one token per field in declaration order → s:<serde_json's compact text>: the fields in
  order, an f64 through serde_json's printer (emit/m_json.py's model: zmij's shortest digits, `null` for NaN and ±∞);
- `<module>::<Struct>::from_json` s:<document> → one token per field, or E:Deserialize: serde_json 1.0.154 with
  `float_roundtrip` (emit/serde_read.py), over the map and sequence forms, every field missing or twice, unknown members
  (M1's 27 kinds of skipped member among them), a bad value per field, and one-byte mutations. A note names ADR 0002
  row 16 where bayan refuses a document serde_json reads.
Field kinds so far: f64, f32 (its token the f32's exact f64 widening, its text f32's shortest digits), usize (any u64)
and Vec<f64> (`v:n` and n f64 tokens). A later part adds its kinds here."""
from pathlib import Path

import rustsrc
from . import serde_read as R
from .m_json import SKIPS, json_float
from . import semantics as S
from .tsv import err, f, i, s, v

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


def _usize_text(n):
    return str(n & ((1 << 64) - 1))


def _usize_random(r):
    k = r.int(0, 9)
    if k == 0:
        return str(r.word())
    return str(r.int(0, 20))


def _f32_text(x):
    return json_float(x, "f32")


def _f32_random(r):
    k = r.int(0, 9)
    if k == 0:
        return str(r.int(0, 100))
    if k == 1:
        return "%.9e" % r.signed_log_uniform(-40.0, 38.0)
    return json_float(S.to_f32(r.signed_log_uniform(-4.0, 4.0)), "f32")


def _vec_text(xs):
    return "[" + ",".join(json_float(x, "f64") for x in xs) + "]"


def _vec_random(r):
    return "[" + ",".join(_f64_random(r) for _ in range(r.int(0, 6))) + "]"


def _one(tok):
    return lambda x: [tok(x)]


# kind → (tokens of a value, its serde_json text, a random document value, bad values serde_json refuses, edge values
# it reads)
KINDS = {
    "Vec<f64>": (lambda xs: [v(len(xs))] + [f(x) for x in xs], _vec_text, _vec_random,
                 ["null", "1", "[null]", "[1,]", "{}", '["1"]', "[1e400]", "[[1]]", '"[]"'],
                 ["[]", "[-0.0]", "[5e-324,1.7976931348623157e308]", "[" + ",".join(["0.5"] * 40) + "]"]),
    "f64": (_one(f), _f64_text, _f64_random, ["null", '"1"', "[1]", "true", "1e400", "{}", "-1e309", "NaN", "Infinity"], []),
    "usize": (_one(i), _usize_text, _usize_random, ["-1", "1.0", "1e2", "18446744073709551616", "-0", "null", '"1"', "[1]",
                                              "0.5"], ["0", "18446744073709551615", "9007199254740993"]),
    # f32 edges: f32's largest finite value and a decimal past it but below the overflow threshold (both read as the
    # largest); half the smallest subnormal (a tie, to 0) and a value just past it (to the subnormal); and decimals that
    # an f64 first would round differently (the midpoint 16777217, nudged up and down).
    "f32": (_one(f), _f32_text, _f32_random, ["null", '"1"', "1e39", "-1e39", "3.4028235677973367e38", "[1]", "true",
                                        "{}"],
            ["3.4028235e38", "3.40282356e38", "3.4028235677973362e38", "7.006492321624085e-46",
             "7.0064923216240862e-46", "1e-46", "16777217.0000000000000000000001", "16777216.9999999999999999999999",
             "-0.0", "1.0000000596046448"]),
}


def text(fs, values):
    return "{" + ",".join('"%s":%s' % (name, KINDS[ty][1](x)) for (name, ty), x in zip(fs, values)) + "}"


def to_json_rows(m, module, struct, grid):
    fs = fields(module, struct)
    for values in grid:
        m.row(f"{module}::{struct}::to_json", "A", [t for (_, ty), x in zip(fs, values) for t in KINDS[ty][0](x)],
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
        for bad in KINDS[ty][3] + KINDS[ty][4]:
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
        outs = [err("Deserialize") if t[0] == "E" else f(t[1]) if t[0] == "f" else v(t[1]) if t[0] == "v" else i(t[1])
                for t in toks]
        note = None if bayan is None else "ADR 0002 row 16: bayan refuses the document (%s)" % bayan
        m.row(f"{module}::{struct}::from_json", "A", [s(doc)], outs, note)
