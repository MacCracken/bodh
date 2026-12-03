# Issues — bodh

bodh's issues folder, as every project in the ecosystem keeps one: the issues bodh raises in other repositories, and
bodh's own in the same format.

## Drafted for other repositories (M0 step 10, 2026-12-02)

What bodh's M0 probes found in the toolchain and the libraries it builds on (port plan §10, the conversion ledger).
Every gap already has an open issue in its owning repository, so each draft is an **addendum** adding bodh as a
consumer with its own numbers, in that repository's format. They are drafts here: **not yet filed** in the owning
repositories, which the maintainer decides. Each file's first line names the issue it appends to.

| Ledger | Draft | Owning issue | bodh's stand-in |
|---|---|---|---|
| L1 | [correctly rounded tier](2026-11-09-correctly-rounded-exp-sin-cos-hypot.addendum.md) | `ganita:docs/development/issues/2026-11-09-correctly-rounded-exp-sin-cos-hypot.md` | `src/crmath.cyr`, `src/crmath_data.cyr` (vendored by `scripts/vendor_crmath.py`) |
| L2 | [the f64 surface](2026-11-11-f64-min-max-drop-nan-only-as-first-operand.addendum.md) | `cyrius:docs/development/issues/2026-11-11-f64-min-max-drop-nan-only-as-first-operand.md` | the `_bdh_*` helpers (`tests/parity_math.cyr`, `src/mathx.cyr` from M1); the `_BDH_F64_*` constants |
| L3 | [an f32 shortest printer](2026-11-11-no-serde-compatible-shortest-f64-printer.addendum.md) | `bayan:docs/development/issues/2026-11-11-no-serde-compatible-shortest-f64-printer.md` | bodh's f32 form of the Burger–Dybvig printer (M1) |
| L3b | [an f32 decimal parse](2026-11-12-no-f32-decimal-parse.addendum.md) | `cyrius:docs/development/issues/2026-11-12-no-f32-decimal-parse.md` | a direct decimal-to-binary32 reader (M1) |
| L4 | [a stable sort](2026-11-11-no-stable-sort.addendum.md) | `cyrius:docs/development/issues/2026-11-11-no-stable-sort.md` | probe P3's merge sort (M3: `attention_bottleneck`) |

Re-checked before drafting: each owning issue is open at cyrius 6.7.18 and has no bodh section yet.

## Drafted for other repositories (M1 part 3b, 2026-12-02)

The JSON readers' stand-ins, each an addendum to an open issue that pramana, pravash or rasayan filed first. **Not yet
filed**, as above.

| Ledger | Draft | Owning issue | bodh's stand-in |
|---|---|---|---|
| L3b (bayan's half) | [a number node's span](2026-11-12-json-tree-number-keeps-no-source-text.addendum.md) | `bayan:docs/development/issues/2026-11-12-json-tree-number-keeps-no-source-text.md` | the f32 reader's midpoint step (`_bdh_json_num_text`, `src/json.cyr`) |
| L7 | [integers past 2⁶³, `-0`, raw control bytes](2026-11-09-json-integer-above-i64-max-refuses-the-document.addendum.md) | `bayan:docs/development/issues/2026-11-09-json-integer-above-i64-max-refuses-the-document.md` | the pre-pass `_bdh_json_lift` |
| L8 | [the vec capacity abort](2026-11-11-vec-keeps-outgrown-buffer-and-aborts.addendum.md) | `cyrius:docs/development/issues/2026-11-11-vec-keeps-outgrown-buffer-and-aborts.md` | the document-size guard in `_bdh_json_open` |
| L9 | [long exponents](2026-11-17-f64-parse-drops-exponent-digits-past-six.addendum.md) | `cyrius:docs/development/issues/2026-11-17-f64-parse-drops-exponent-digits-past-six.md` | the pre-pass's `_bdh_json_big_exp` |
| — | [bayan's unicode tables in every binary](2026-10-31-bundle-carries-unicode-tables-into-every-binary.addendum.md) | `bayan:docs/development/issues/2026-10-31-bundle-carries-unicode-tables-into-every-binary.md` | none: a measured cost (port-parity.md §4d) |

Re-checked before drafting: each owning issue is open at cyrius 6.7.18 (bayan 1.11.1) and has no bodh section yet.
