<!-- Filed 2026-12-03: appended to ganita/docs/development/issues/2026-11-09-correctly-rounded-exp-sin-cos-hypot.md -->

> **Closed in ganita 1.3.0; retired in bodh 2.1.0 (2026-12-24, cyrius 6.7.24).** ganita 1.3.0 (its ADR 0006) has the
> tier, tanh, log1p and log2 with it, and expm1; the pin's lib/ganita.cyr is 1.5.1. bodh calls `ganita_f64_<f>_cr` for
> exp, ln, pow, atan2, tanh, log1p, log2 and expm1, and carries no copy. Every class C golden row holds at 0 ulp, and
> `cr_verify.py` sweeps the pin's own functions.

## Also needed: bodh (2026-12-02, cyrius 6.7.18)

bodh (the psychology engine, ported from Rust 1.1.0 to Cyrius as 2.0.0) holds every transcendental to its correctly
rounded value, the same on every target (bodh ADR 0003). Its library calls seven, at these Rust call sites (1.1.0, tests
excluded):

| Function | Call sites | bodh needs |
|---|---|---|
| exp | 14 | correctly rounded |
| ln | 12 | correctly rounded |
| pow (powf, and one powi with a run-time exponent) | 12 | correctly rounded |
| log2 | 3 (Fitts' and Hick's laws) | correctly rounded |
| atan2 | 1 (the circumplex angle) | correctly rounded |
| tanh | 1 (z-score to valence) | correctly rounded |
| log1p | 1 (the EWMA time constant) | correctly rounded |

**What the stdlib gives today** (bodh's golden corpus, 15,538 class-C rows, against MPFR; bodh
`docs/development/port-parity.md` §0.2). No function is correctly rounded on every row:
- `f64_exp`: 72 of 2,983 rows are 1 ulp off.
- `f64_ln`: 4 of 2,711.
- ganita's pow: 248 of 2,825 rows 1 ulp off, plus `pow(−1, f64::MAX)` = +∞ (the open
  `2026-11-08-pow-minus-one-huge-even-exponent` issue).
- ganita's tanh: 44 of 1,216.
- ganita's atan2: 148 of 1,044.
- `_gn_log1p`: 3 of 1,213, and it is private.

Only `f64_log2` was exact on every row. The builtins' bits also differ by target (x87 against the aarch64 polyfill).

**bodh's stand-in:** another private copy, assembled from three siblings by a script, `bodh/scripts/vendor_crmath.py`.
- exp, ln, pow and atan2 come from kimiya 2.0.1.
- log1p and log2 come from pramana 2.0.1.
- tanh comes from ushma 2.0.0.
- 65 functions and 47 tables in all, in `src/crmath.cyr` and `src/crmath_data.cyr`.
- The script asserts that every helper ushma's and pramana's code reaches through its own copy is kimiya's, text for
  text, and keeps one copy.
- Checked by `bodh/scripts/golden/cr_verify.py`, from ushma's: 7,748,227 arguments per target over the seven
  functions, with the accurate path forced on 700,256 more. There are 0 mismatches against MPFR, and the bits and
  fast-path flags are identical on x86_64 ELF, PE and aarch64.

So bodh asks for **tanh, log1p and log2** in the correctly rounded tier, beside exp, ln, pow and atan2 (pramana asked
for log1p, tan and log2; ushma for tanh). One shared module would retire the private copies: impetus, kimiya, pravash,
ushma, pramana, rasayan and now bodh.
