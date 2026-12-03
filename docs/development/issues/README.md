# Issues — bodh

bodh's issues folder, as every project in the ecosystem keeps one: the issues bodh raises in other repositories, and
bodh's own in the same format.

## Filed in other repositories (2026-12-03, bodh 2.0.0)

What bodh's probes and its port found in the toolchain and the libraries it builds on (port plan §10, the conversion
ledger). Every gap already had an open issue in its owning repository, filed first by pramana, pravash, rasayan or
another sibling, so bodh's part is an **addendum**: bodh as a further consumer, with its own numbers, in that
repository's format. Each was **filed on 2026-12-03** by appending it to the owning issue, after checking that the
issue was still open (cyrius 6.7.18, ganita 1.2.15, bayan 1.11.1) and had no bodh section: none was a duplicate. The
copies here keep the text as filed, and each file's first line names the issue it went to. A stand-in in `src/`
carries an `UPSTREAM(Ln)` marker naming its issue, and goes when the issue is fixed.

| Ledger | Addendum | Owning issue | bodh's stand-in |
|---|---|---|---|
| L1 | [correctly rounded tier](2026-11-09-correctly-rounded-exp-sin-cos-hypot.addendum.md) | `ganita:docs/development/issues/2026-11-09-correctly-rounded-exp-sin-cos-hypot.md` | `src/crmath.cyr`, `src/crmath_data.cyr` (vendored by `scripts/vendor_crmath.py`) |
| L2 | [the f64 surface](2026-11-11-f64-min-max-drop-nan-only-as-first-operand.addendum.md) | `cyrius:docs/development/issues/2026-11-11-f64-min-max-drop-nan-only-as-first-operand.md` | the `_bdh_*` helpers in `src/mathx.cyr`; the `_BDH_F64_*` constants |
| L3 | [an f32 shortest printer](2026-11-11-no-serde-compatible-shortest-f64-printer.addendum.md) | `bayan:docs/development/issues/2026-11-11-no-serde-compatible-shortest-f64-printer.md` | `src/fmtf32.cyr`, the f32 form of the Burger–Dybvig printer |
| L3b | [an f32 decimal parse](2026-11-12-no-f32-decimal-parse.addendum.md) | `cyrius:docs/development/issues/2026-11-12-no-f32-decimal-parse.md` | the JSON reader's direct decimal-to-binary32 step |
| L3b (bayan's half) | [a number node's span](2026-11-12-json-tree-number-keeps-no-source-text.addendum.md) | `bayan:docs/development/issues/2026-11-12-json-tree-number-keeps-no-source-text.md` | the f32 reader's midpoint step (`_bdh_json_num_text`, `src/json.cyr`) |
| L4 | [a stable sort](2026-11-11-no-stable-sort.addendum.md) | `cyrius:docs/development/issues/2026-11-11-no-stable-sort.md` | probe P3's merge sort in `attention_bottleneck` (`src/cognition.cyr`) |
| L5 | [a word-moving memcpy](2026-11-02-memcpy-memset-byte-loops-dominate-frame-copies.addendum.md) | `cyrius:docs/development/issues/2026-11-02-memcpy-memset-byte-loops-dominate-frame-copies.md` | `_bdh_copy_words` (`src/pool.cyr`) |
| L6 | [non-aborting builder writers](2026-11-13-str-builder-grow-never-frees-the-outgrown-buffer.addendum.md) | `cyrius:docs/development/issues/2026-11-13-str-builder-grow-never-frees-the-outgrown-buffer.md` | the writers' reservation, `_bdh_json_w_reserve` (`src/json.cyr`) |
| L7 | [integers past 2⁶³, `-0`, raw control bytes](2026-11-09-json-integer-above-i64-max-refuses-the-document.addendum.md) | `bayan:docs/development/issues/2026-11-09-json-integer-above-i64-max-refuses-the-document.md` | the pre-pass `_bdh_json_lift` |
| L8 | [the vec capacity abort](2026-11-11-vec-keeps-outgrown-buffer-and-aborts.addendum.md) | `cyrius:docs/development/issues/2026-11-11-vec-keeps-outgrown-buffer-and-aborts.md` | the document-size guard in `_bdh_json_open` |
| L9 | [long exponents](2026-11-17-f64-parse-drops-exponent-digits-past-six.addendum.md) | `cyrius:docs/development/issues/2026-11-17-f64-parse-drops-exponent-digits-past-six.md` | the pre-pass's `_bdh_json_big_exp` |
| — | [bayan's unicode tables in every binary](2026-10-31-bundle-carries-unicode-tables-into-every-binary.addendum.md) | `bayan:docs/development/issues/2026-10-31-bundle-carries-unicode-tables-into-every-binary.md` | none: a measured cost (`port-parity.md` §4d) |

The L1–L4 and L7–L9 addenda were drafted at M0 step 10 and M1 part 3b, and their wording was brought to 2.0.0 before
filing. L5 and L6, stand-ins bodh carried from pramana without a draft of its own, got theirs at filing.
