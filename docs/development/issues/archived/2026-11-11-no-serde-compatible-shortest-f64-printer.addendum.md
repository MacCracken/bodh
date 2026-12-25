<!-- Filed 2026-12-03: appended to bayan/docs/development/issues/2026-11-11-no-serde-compatible-shortest-f64-printer.md -->

> **Closed in bayan 1.11.2; retired in bodh 2.1.0 (2026-12-24, cyrius 6.7.24).** bayan 1.11.2 has both printers,
> `bayan_f64_to_json_serde` and `bayan_f32_to_json_serde`; the pin carries 1.11.7. bodh's writers call them. Every JSON
> f64 and f32 text row holds byte for byte.

## Also needed: bodh, and the f32 form (2026-12-02, cyrius 6.7.18)

bodh's JSON writes serde_json's text byte for byte (bodh ADR 0004), and three of its serialized fields are **f32**:
`ItemResponse { score: f32, confidence: f32 }` and `WorkingMemory::central_executive_load`. serde_json writes an f32
with **f32's** shortest round-trip digits: `0.1f32` is `0.1`, never the f64 widening's `0.10000000149011612`. The
printer the siblings vendor (impetus's `fmtf.cyr`, in pramana and rasayan) has an f64 form only: its
`im_shortest(bits, digits, tie_even)` takes a 53-bit significand.

bodh asks for an f32 entry point beside the f64 one this issue requests (`bayan_f32_to_json_serde`, say): the same
Burger–Dybvig search with a 24-bit significand and f32's exponent range, in serde_json's f32 layout. Until then bodh
carries its own as a stand-in (`src/fmtf32.cyr`), on the vendored core, checked against a Python model of
serde_json's f32 text on every f32 value its golden rows hold.
