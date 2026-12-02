# 0004 — JSON byte-identical to serde_json

**Status**: Accepted
**Date**: 2026-12-02 (plan decision D10)

## Context

All 33 public bodh types derive serde (13 structs, 19 fieldless enums and `BodhError`), with no `#[serde(…)]`
attributes. Rust consumers such as bhava read and write them, and CLAUDE.md requires serde on every type with
round-trip tests.

Cyrius's `#derive(Serialize)` (on bayan) doesn't have serde's semantics:
- a struct's reader returns a newly allocated record;
- a missing key leaves its field 0 instead of refusing the document;
- bayan's own f64 text (Grisu2) round-trips but is not always the shortest, so it differs from serde_json's.

Every sibling port that kept JSON wrote hand codecs instead: pravash, ushma, rasayan and pramana.

## Decision

- **Writers** produce serde_json's text byte for byte, written with `str_builder` into caller storage:
  - fields in declaration order;
  - a unit enum variant as its name in quotes;
  - `BodhError` externally tagged (`{"InvalidParameter":""}`, ADR 0002 row 9);
  - `usize` and `u32` as integers;
  - f64 text from a vendored `src/fmtf.cyr` (the serde form of impetus's shortest-digit printer, as pramana and
    rasayan vendor it);
  - a non-finite f64 as `null`, as serde_json writes it;
  - an f32 with f32's shortest digits (`0.1`, not `0.10000000149011612`), as serde_json writes it. M0 probe P6
    checks whether `fmtf.cyr` has that form; if not, bodh adds it and files it upstream (plan §10, L3).
- **Readers** parse with bayan's value tree and apply serde's derive rules:
  - a missing field is an error;
  - an unknown field is ignored;
  - a number is parsed with correct rounding, and is checked as an f32 for an f32 field;
  - `null` for a number is an error;
  - an enum must be one of its variant names.

  A refusal is `BDH_ERR_DESERIALIZE`. A reader writes into caller storage, and `ChunkHistory`'s ages go into a
  caller buffer (ADR 0002 row 7).
- **No validation on read**, as 1.1.0 has none: an `Affect` with valence 5.0 decodes, as it does in Rust.
- **The reference is a Python model** of serde_json's text and verdicts, transcribed from the siblings' emitters.
  No serde_json is run (ADR 0001).
- **Golden rows:** every type's documents, written and read, class A on the text and on the decoded bits. They use
  default and perturbed values, every enum variant, and the special f64s (±0, subnormals, extremes, NaN and ±∞
  written as `null`).

## Consequences

- **Positive** — documents interoperate between Rust 1.x and Cyrius 2.0 consumers.
- **Negative**
  - 33 hand-written codec pairs, landing with each module's milestone.
  - bayan's value tree is stricter than serde_json at the edges: duplicate keys, very deep nesting, integers at or
    above 2⁶³. Where bodh's readers refuse a document serde_json accepts, an ADR 0002 row names it, as pramana's
    ADR 007 rows 16 and 19 do.
- **Neutral** — the codec helpers follow pramana's `src/json.cyr`, which keeps a future shared module within reach.

## Alternatives considered

- **`#derive(Serialize)`, compared by parsed value:** it lacks serde's semantics (missing keys read as 0,
  allocation per read) and has open defects.
- **Dropping JSON:** breaks a CLAUDE.md principle, and every consumer that stores bodh values.
