<!-- Filed 2026-12-03: appended to cyrius/docs/development/issues/2026-11-13-str-builder-grow-never-frees-the-outgrown-buffer.md -->

## Also needed: bodh (2026-12-03, cyrius 6.7.18)

bodh 2.0.0's JSON writers (`src/json.cyr`, ledger L6) are pramana's, and carry its stand-in: `_bdh_json_w_reserve`
grows the caller's builder through `str_builder_add_a` before the printers run, so that `str_builder_putc`,
`_add_cstr` and `_add_int`, which end the process when they can't grow, never have to. A writer then returns
`BDH_ERR_OUT_OF_MEMORY` instead. bodh's docs tell a caller to reuse one cleared builder, since an outgrown buffer is
never freed. Non-aborting forms of those three writers would retire the reservation, and a grow that frees the old
buffer the advice.
