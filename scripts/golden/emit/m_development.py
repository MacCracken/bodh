"""`development.tsv` (M5 part 5): Rust 1.1.0's src/development.rs, transcribed statement for statement. validate.py
re-derives every row from its own reading of the source.

Rows, every one class A (nothing here computes):
- `development::PiagetStage::typical_age_range` and `development::EriksonStage::typical_age_range` e: → f:min f:max,
  the generated tables (ADR 0002 row 3: the tuple into the caller's `out`);
- `development::PiagetStage::from_age` and `development::EriksonStage::from_age` f:age → e: or n: (ADR 0002 row 4: −1
  for None);
- `development::PiagetStage` and `development::EriksonStage` `to_json` / `from_json` (emit/enumrows.py).
The grid: 1.1.0's own test cases and its example's age, 5; each stage boundary (the half-open ranges' ends, port plan
§2 item 2) at, and a few ulps either side; the edges of `age < 0.0 || !age.is_finite()` (−0, the least subnormals
either side of 0, ±∞, NaN, f64::MAX); and seeded ages over a lifetime."""
from pathlib import Path

import rustsrc
from . import datafile, enumrows
from . import semantics as S
from .grids import INF, MAXF, MIN_POSITIVE, NAN, TINY, Rng
from .model import nxt, prv
from .tsv import Module, e, f, from_bits, none, wire_list

MOD = "development"
ENUMS = [("PiagetStage", [], [], [], [("typical_age_range", 2)]),
         ("EriksonStage", [], [], [], [("typical_age_range", 2)])]
ROOT = Path(__file__).resolve().parents[3]
PIAGET = rustsrc.enum_variants(ROOT, MOD, "PiagetStage")
ERIKSON = rustsrc.enum_variants(ROOT, MOD, "EriksonStage")
PIAGET_RANGE = rustsrc.method_tuple_table(ROOT, MOD, "PiagetStage", "typical_age_range", 2)
ERIKSON_RANGE = rustsrc.method_tuple_table(ROOT, MOD, "EriksonStage", "typical_age_range", 2)


# ── 1.1.0's development.rs ──

def piaget_from_age(age):
    if age < 0.0 or not S.is_finite(age):
        return None
    if age < 2.0:
        return "Sensorimotor"
    if age < 7.0:
        return "Preoperational"
    if age < 11.0:
        return "ConcreteOperational"
    return "FormalOperational"


def erikson_from_age(age):
    if age < 0.0 or not S.is_finite(age):
        return None
    if age < 1.5:
        return "TrustVsMistrust"
    if age < 3.0:
        return "AutonomyVsShame"
    if age < 5.0:
        return "InitiativeVsGuilt"
    if age < 12.0:
        return "IndustryVsInferiority"
    if age < 18.0:
        return "IdentityVsRoleConfusion"
    if age < 40.0:
        return "IntimacyVsIsolation"
    if age < 65.0:
        return "GenerativityVsStagnation"
    return "IntegrityVsDespair"


# ── grids ──

def steps(x, k):
    """x moved by −k … k ulps."""
    out = [x]
    lo = hi = x
    for _ in range(k):
        lo, hi = prv(lo) if lo != 0.0 else -TINY, nxt(hi) if hi != 0.0 else TINY
        out += [lo, hi]
    return out


def age_grid(r, ranges):
    g = [0.5, 4.0, 9.0, 15.0, 2.0, 8.0, 25.0, 50.0, 70.0, 40.0, 120.0, -1.0, NAN]
    g.append(5.0)                   # rust-old/examples/basic.rs's age (docs/examples/basic.cyr)
    bounds = sorted({x for lo_hi in ranges.values() for x in lo_hi})
    for b in bounds:
        g += steps(b, 4)
    g += [-0.0, 0.0, TINY, -TINY, MIN_POSITIVE, -MIN_POSITIVE, INF, -INF, MAXF, -MAXF, 1e300, 1000.0]
    # model 2's gaps: a NaN with its sign bit set (0.0 / 0.0 on x86) and a signalling NaN
    g += [from_bits(0xFFF8000000000000), from_bits(0x7FF0000000000001)]
    for _ in range(300):
        g.append(r.uniform(0.0, 120.0))
    for _ in range(300):
        g.append(r.uniform(0.0, 120.0))
    return g


# ── the module ──

def emit():
    m = Module(MOD)
    r = Rng(0x9E2C_0505)
    for enum, names, table, fun in (("PiagetStage", PIAGET, PIAGET_RANGE, piaget_from_age),
                                    ("EriksonStage", ERIKSON, ERIKSON_RANGE, erikson_from_age)):
        for n in names:
            m.row(f"{MOD}::{enum}::typical_age_range", "A", [e(enum, n)], [f(table[n][0]), f(table[n][1])])
        seen = set()
        for age in age_grid(r, table):
            ins = [f(age)]
            key = wire_list(ins)
            if key in seen:
                continue
            seen.add(key)
            got = fun(age)
            m.row(f"{MOD}::{enum}::from_age", "A", ins, [none() if got is None else e(enum, got)])
    enumrows.json_rows(m, MOD, "PiagetStage")
    enumrows.json_rows(m, MOD, "EriksonStage")
    return m


def sources():
    return [("src/development_data.cyr", datafile.source(MOD, ENUMS))]
