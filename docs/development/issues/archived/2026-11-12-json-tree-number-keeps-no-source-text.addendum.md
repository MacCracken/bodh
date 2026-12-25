<!-- Filed 2026-12-03: appended to bayan/docs/development/issues/2026-11-12-json-tree-number-keeps-no-source-text.md -->

> **Closed in bayan 1.11.2; retired in bodh 2.1.0 (2026-12-24, cyrius 6.7.24).** bayan 1.11.2's number cell keeps its
> span in the source text. bodh's f32 reader takes the text from the cell, with no walk.

## Also needed: bodh (2026-12-02, bayan 1.11.1)

bodh's port reads three f32 fields as serde_json does with `float_roundtrip`: the decimal rounded once to binary32
(bodh ADR 0004, ledger L3b). Like pravash, it finds the f32 from the tree's f64. Where that f64 is exactly an f32
midpoint, the decimal's own digits decide. bodh keeps the rewritten document in its document state and finds a number
by its pre-order position (`_bdh_json_num_text`), which costs a walk of the tree and a scan of the text on every
midpoint read: 2.7 µs for `16777217.0000000000000000000001`, against 0.52 µs for `0.7`. 562 of bodh's golden f32
documents take that step. A number node that keeps its span would make it a direct read. A correctly rounded f32
parse in the stdlib would remove it (cyrius `2026-11-12-no-f32-decimal-parse`).
