<!-- Filed 2026-12-03: appended to cyrius/docs/development/issues/2026-11-12-no-f32-decimal-parse.md -->

> **Closed in cyrius 6.7.23; retired in bodh 2.1.0 (2026-12-24, cyrius 6.7.24).** cyrius 6.7.23 has `f32_parse_n`: one
> rounding, ties to even. bodh's f32 reader parses the number's own text with it. The f32 rows hold, the midpoint
> documents with them.

## Also needed: bodh (2026-12-02, cyrius 6.7.18)

bodh's JSON readers (bodh ADR 0004) read three f32 fields as serde_json does: `ItemResponse::score`,
`ItemResponse::confidence` and `WorkingMemory::central_executive_load`. That is the decimal rounded once, to the
nearest binary32. `f32_from(f64_parse_n(..))` rounds twice, so it misreads exactly the inputs this issue lists. bodh
also checks every reader row's value against the correctly rounded one (its golden rows hold the accurate value, never
an implementation's).

Until a direct decimal-to-f32 parse ships, bodh's reader resolves the f64-midpoint cases itself. Where the f64
parse lands exactly on an f32 midpoint, it compares the decimal text with the midpoint to pick the side. The same
request as pravash's (its ledger L15).
