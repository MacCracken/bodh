<!-- Filed 2026-12-03: appended to bayan/docs/development/issues/2026-11-09-json-integer-above-i64-max-refuses-the-document.md -->

> **Closed in bayan 1.11.2; retired in bodh 2.1.0 (2026-12-24, cyrius 6.7.24).** bayan 1.11.2 (its ADR 0015) keeps an
> integer up to 2⁶⁴ − 1 exactly, reads `-0` as −0.0 and refuses a raw control byte in a string. bodh hands bayan the
> document as it is. Every `json::read` row holds.

## Also hit by bodh (2026-12-02, bayan 1.11.1)

bodh's port (Rust 1.1.0 → Cyrius 2.0.0) reads serde_json documents through bayan's tree (bodh ADR 0004). It has two
`usize` fields in serde types, and BodhError and its f64 and f32 fields read negative zeros. The three gaps here are
all in bodh's path: an integer at or above 2⁶³ refuses the document, `-0` reads as +0 (serde_json reads −0.0), and a
raw control byte in a string is accepted (serde_json refuses it).

bodh carries pramana's pre-pass as its stand-in (ledger L7, `_bdh_json_lift` in `src/json.cyr`). bodh's golden corpus
reads 9,831 documents, each with serde_json's verdict from two independent Python models. All match on x86_64 ELF, PE
and aarch64 once the pre-pass runs. Among them are `18446744073709551615` as a usize, `-0` as an f64 and an f32, and
raw tabs in a BodhError message. A u64 node, a signed zero and strict strings in the tree would retire the pre-pass.
