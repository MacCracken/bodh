# Issues — bodh

bodh's issues folder, as every project in the ecosystem keeps one: the issues bodh raises in other repositories, and
bodh's own in the same format. An open issue's file is here; a closed one's is in `archived/`.

## Open

None: bodh waits on no other repository, and carries no stand-in (2026-12-31, bodh 2.1.1). A new gap gets a row here
(`Ledger`, `Addendum`, `Owning issue`, `bodh's stand-in`), its addendum beside this file, filed by appending it to the
owning issue, and an `UPSTREAM(Ln)` marker on its stand-in in `src/`.

## Closed, raised in bodh by others

| Issue | From | Closed by |
|---|---|---|
| [three laws beyond 1 ulp](archived/2026-12-30-kiran-three-laws-beyond-one-ulp.md) | kiran | 2.1.1 (ADR 0005) |

## Retired

What bodh's probes and its port found in the toolchain and the libraries it builds on (port plan §10, the conversion
ledger). Every gap already had an open issue in its owning repository, filed first by pramana, pravash, rasayan or
another sibling, so bodh's part was an **addendum**: bodh as a further consumer, with its own numbers, appended to the
owning issue on 2026-12-03 (cyrius 6.7.18, ganita 1.2.15, bayan 1.11.1). The copies in `archived/` keep the text as
filed, under a note on what closed it.

All twelve owning issues are closed and archived upstream, and cyrius 6.7.24, bodh's pin since 2.1.0, carries every fix
(with ganita 1.5.1 and bayan 1.11.7). So 2.1.0 retired every stand-in. `scripts/upstream_ledger.py --check` holds each
row against the pin: the fix's release must be in it, and no `UPSTREAM` marker may be left for it in `src/`.

| Ledger | Addendum | Owning issue | Fixed in | The stand-in 2.1.0 removed |
|---|---|---|---|---|
| L1 | [correctly rounded tier](archived/2026-11-09-correctly-rounded-exp-sin-cos-hypot.addendum.md) | `ganita:docs/development/issues/archived/2026-11-09-correctly-rounded-exp-sin-cos-hypot.md` | ganita 1.3.0 | the vendored `src/crmath.cyr`, `src/crmath_data.cyr` and `scripts/vendor_crmath.py` |
| L2 | [the f64 surface](archived/2026-11-11-f64-min-max-drop-nan-only-as-first-operand.addendum.md) | `cyrius:docs/development/issues/archived/2026-11-11-f64-min-max-drop-nan-only-as-first-operand.md` | cyrius 6.7.21 | `_bdh_max`, `_bdh_min`, `_bdh_clamp`, `_bdh_u64_to_f64`, `_bdh_usize_sat_add`; the `_BDH_F64_*` constants |
| L3 | [an f32 shortest printer](archived/2026-11-11-no-serde-compatible-shortest-f64-printer.addendum.md) | `bayan:docs/development/issues/archived/2026-11-11-no-serde-compatible-shortest-f64-printer.md` | bayan 1.11.2 | `src/fmtf.cyr`, `src/fmtf32.cyr` and `scripts/vendor_fmtf.py` |
| L3b | [an f32 decimal parse](archived/2026-11-12-no-f32-decimal-parse.addendum.md) | `cyrius:docs/development/issues/archived/2026-11-12-no-f32-decimal-parse.md` | cyrius 6.7.23 | the f32 reader's midpoint step in `_bdh_json_f32` (`src/json.cyr`) |
| L3b (bayan's half) | [a number node's span](archived/2026-11-12-json-tree-number-keeps-no-source-text.addendum.md) | `bayan:docs/development/issues/archived/2026-11-12-json-tree-number-keeps-no-source-text.md` | bayan 1.11.2 | `_bdh_json_num_text`'s walk of the tree and scan of the text |
| L4 | [a stable sort](archived/2026-11-11-no-stable-sort.addendum.md) | `cyrius:docs/development/issues/archived/2026-11-11-no-stable-sort.md` | cyrius 6.7.21 | the merge sort in `attention_bottleneck` (`src/cognition.cyr`) |
| L5 | [a word-moving memcpy](archived/2026-11-02-memcpy-memset-byte-loops-dominate-frame-copies.addendum.md) | `cyrius:docs/development/issues/archived/2026-11-02-memcpy-memset-byte-loops-dominate-frame-copies.md` | cyrius 6.7.19 | `_bdh_copy_words` (`src/pool.cyr`) |
| L6 | [non-aborting builder writers](archived/2026-11-13-str-builder-grow-never-frees-the-outgrown-buffer.addendum.md) | `cyrius:docs/development/issues/archived/2026-11-13-str-builder-grow-never-frees-the-outgrown-buffer.md` | cyrius 6.7.21 | `_bdh_json_w_reserve` (`src/json.cyr`) |
| L7 | [integers past 2⁶³, `-0`, raw control bytes](archived/2026-11-09-json-integer-above-i64-max-refuses-the-document.addendum.md) | `bayan:docs/development/issues/archived/2026-11-09-json-integer-above-i64-max-refuses-the-document.md` | bayan 1.11.2 | the pre-pass `_bdh_json_lift` (`src/json.cyr`) |
| L8 | [the vec capacity abort](archived/2026-11-11-vec-keeps-outgrown-buffer-and-aborts.addendum.md) | `cyrius:docs/development/issues/archived/2026-11-11-vec-keeps-outgrown-buffer-and-aborts.md` | cyrius 6.7.21 | the document-size guard in `_bdh_json_open` |
| L9 | [long exponents](archived/2026-11-17-f64-parse-drops-exponent-digits-past-six.addendum.md) | `cyrius:docs/development/issues/archived/2026-11-17-f64-parse-drops-exponent-digits-past-six.md` | cyrius 6.7.20 | the pre-pass's `_bdh_json_big_exp` |
| — | [bayan's unicode tables in every binary](archived/2026-10-31-bundle-carries-unicode-tables-into-every-binary.addendum.md) | `bayan:docs/development/issues/archived/2026-10-31-bundle-carries-unicode-tables-into-every-binary.md` | bayan 1.11.2 | none: a measured cost (`port-parity.md` §4d) |
