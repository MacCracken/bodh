<!-- Filed 2026-12-03: appended to cyrius/docs/development/issues/2026-11-11-f64-min-max-drop-nan-only-as-first-operand.md -->

> **Closed in cyrius 6.7.21; retired in bodh 2.1.0 (2026-12-24, cyrius 6.7.24).** cyrius 6.7.21 has the NaN-correct
> `f64_min` / `f64_max`, `f64_is_nan`, `f64_is_finite`, `f64_is_normal`, `f64_from_u64`, `u64_add_sat` and typed `F64_*`
> constants. bodh calls the stdlib's max, min, clamp, conversion and saturating add, and names its constants. Its three
> predicates stay by choice, not as stand-ins: they inline, and the stdlib's plain functions cost a call
> (`src/mathx.cyr`).

## Also needed: bodh (2026-12-02, cyrius 6.7.18)

bodh 1.1.0's library code (tests excluded) calls:

| Rust | Call sites |
|---|---|
| `f64::min` / `f64::max` / `clamp` | 3 / 7 / 24 |
| bodh's `clamp01` (`x.max(0.0).min(1.0)`: NaN → 0) | 2 |
| `is_finite()` / `is_nan()` / `is_normal()` | 17 / 5 / 4 |
| `usize as f64` | 31 |
| `usize::saturating_add` | 2 |
| `Iterator::sum` on f64 (folds from −0.0) | 4 |

What its golden corpus measured (bodh `docs/development/port-parity.md` §0.1, all 21,303 math rows):
- **`f64_max` / `f64_min` differ from Rust on 89 of 860 rows each**, every one a NaN second operand, the asymmetry
  this issue describes. `f64_clamp` matches all 423 of its rows.
- **`f64_from` is not `usize as f64`.** It reads a word at or above 2⁶³ as a negative i64, so 8 of 152 rows differ. A
  usize conversion needs the halved word with a sticky bit, then a doubling.
- **The stdlib's `+|` saturates signed i64**, which is not `usize::saturating_add`. An unsigned add needs the carry
  out of bit 63.
- **There is no `is_normal`**, besides the missing `is_nan` and `is_finite`.
- **The typed f64 constants:** `F64_*` are untyped words, so bodh generates its own `_BDH_F64_EPSILON`,
  `MIN_POSITIVE`, `MAX`, the infinities and NaN.

bodh's stand-ins are `_bdh_max`, `_bdh_min`, `_bdh_clamp`, `_bdh_clamp01`, `_bdh_is_nan`, `_bdh_is_finite`,
`_bdh_is_normal`, `_bdh_sum`, `_bdh_u64_to_f64` and `_bdh_usize_sat_add`, in `src/mathx.cyr`, each checked on every
class-A row on three targets. The requests:
- this issue's NaN-correct `f64_min` / `f64_max`;
- `f64_is_nan`, `f64_is_finite` and `f64_is_normal`;
- `u64_to_f64`, and an unsigned saturating add;
- typed f64 constants.

Together they would retire all of them.
