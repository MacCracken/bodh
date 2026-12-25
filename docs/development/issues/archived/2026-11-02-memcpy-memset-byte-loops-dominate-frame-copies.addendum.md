<!-- Filed 2026-12-03: appended to cyrius/docs/development/issues/2026-11-02-memcpy-memset-byte-loops-dominate-frame-copies.md -->

> **Closed in cyrius 6.7.19; retired in bodh 2.1.0 (2026-12-24, cyrius 6.7.24).** cyrius 6.7.19's `memcpy` moves words.
> `_bdh_copy_words` is gone, and its call sites are `memcpy`.

## Also needed: bodh (2026-12-03, cyrius 6.7.18)

bodh 2.0.0 carries pramana's word loop as its stand-in (`src/pool.cyr`, `_bdh_copy_words`, ledger L5): every f64
array the library copies goes through it, at 9 call sites. Six are JSON readers writing a struct's fields (3 to 5
words) into the caller's `out` once the whole document has read. The other three are `attention_bottleneck`'s: the
merge sort's last pass back into its index table, and the sorted indices into the caller's buffer, up to the list's
length. bodh measured nothing beyond pramana's numbers above. A `memcpy` that moves words would retire the stand-in,
with no parity change (a copy moves bits).
