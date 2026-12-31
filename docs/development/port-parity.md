# bodh port parity — measured baselines

What the port's checks measured, by milestone. The method is the port plan's ([`bodh-port-plan.md`](bodh-port-plan.md)
§3, §6); the corpus format is [`scripts/golden/README.md`](../../scripts/golden/README.md). Every golden value is the
accurate one (ADR 0001): 1.1.0's operation order in binary64, transcendentals correctly rounded by MPFR. Each section
stands as measured at its milestone; §12 is the newest.

## 0. Math check: the stdlib against Rust's f64 semantics (M0 steps 4 and 7, 2026-12-02)

Rather than a hand-read probe, the math check is the parity harness's `math` module: `tests/parity.tcyr` replays all
21,303 rows of `tests/golden/math.tsv` against the port's candidates (`tests/parity_math.cyr`, test-side until M1
moves them into `src/mathx.cyr`), with the stdlib's own counterparts as ungated shadow lines. Rust's side is the
golden rows, which `scripts/golden/validate.py` re-derives independently. Cyrius 6.7.18, x86_64 ELF; the three-target
baseline is M0 step 8.

### 0.1 Classes A and B: the helpers bodh needs

| Rust (rows) | Port candidate | Result | The stdlib's counterpart (shadow) |
|---|---|---|---|
| `f64::max`, `f64::min` (860 each) | `_bdh_max`, `_bdh_min`: a NaN second operand yields the first; equal operands (±0 against ∓0) yield the second | 860 / 860 ok | `f64_max` / `f64_min`: **89 rows differ**, every one a NaN second operand (open cyrius issue 2026-11-11). Never used |
| `f64::clamp` (423) | `_bdh_clamp`: Rust's two comparisons in Rust's order | 423 / 423 ok | `f64_clamp`: 423 / 423 identical |
| `math::clamp01` (215) | `_bdh_clamp01` = `_bdh_min(_bdh_max(x, 0.0), 1.0)`: NaN → +0 | 215 / 215 ok | none |
| `f64::is_finite`, `is_nan`, `is_normal` (56 each) | bit tests on the exponent field | 168 / 168 ok | none (the stdlib has none) |
| `f64::sum` (75) | `_bdh_sum`: folds left to right from `-0.0` | 75 / 75 ok, the sign of every zero included | none |
| `usize as f64` (152) | `_bdh_u64_to_f64`: signed below 2⁶³, the halved word with a sticky bit at or above | 152 / 152 ok | `f64_from`: **8 rows differ**, the words at or above 2⁶³ (read as negative i64s) |
| `usize::saturating_add` (48) | `_bdh_usize_sat_add`: the carry out of bit 63 | 48 / 48 ok | the stdlib's `+|` saturates **signed** i64, not usize's rule; not used |
| f32 `+`, `-` (503 each) | `var x: f32 = a;` (exact for an f32 value), add or subtract in f32, `f32_to` to widen | 1,006 / 1,006 ok | — |
| `f64::sqrt` (974), `f64::abs` (374) | the builtins `f64_sqrt`, `f64_abs` | all ok | (they are the stdlib's) |
| `powi(x, 2)` (610, class B) | `x * x` | 610 / 610 at 0 ulp | — |

What the port's helpers must do (M1, `src/mathx.cyr`), all confirmed above:
- `max` / `min`: test the second operand for NaN first, then compare; equal operands return the second.
- `clamp`: no NaN handling of its own; the comparisons pass a NaN `x` through. Rust panics when `lo > hi` or a bound
  is NaN; every bodh bound is a literal, so no call site can reach that.
- `sum`: seed with the literal `-0.0`. A `+0.0` seed would turn `sum([])` and `sum([-0.0])` into +0.
- usize arithmetic is unsigned: neither `f64_from` nor `+|` is usize's rule.
- f32: an f32 left operand reads its right operand's low 32 bits, so both operands are `f32` locals. Narrowing with
  `var x: f32 = a;` is exact for an f32 value, and `f32_to` widens.

### 0.2 Class C: the stdlib's transcendentals against the accurate value (measured, not gated)

| Rust (rows) | Measured on | 0 ulp | 1 ulp | worse | Polyfill shadow (same bits on every target) |
|---|---|---|---|---|---|
| `exp` (2,983) | `f64_exp` builtin (x87 on x86_64) | 2,911 | 72 | 0 | `_f64_exp_polyfill`: 2,772 at 0, 211 at 1 ulp |
| `ln` (2,711) | `f64_ln` builtin | 2,707 | 4 | 0 | `_f64_ln_polyfill`: 2,662 at 0, 49 at 1 ulp |
| `log2` (3,011) | `f64_log2` builtin | 3,011 | 0 | 0 | `_f64_log2_polyfill`: 3,009 at 0, 2 at 1 ulp |
| `ln_1p` (1,213) | ganita's private `_gn_log1p` | 1,210 | 3 | 0 | — |
| `tanh` (1,216) | `ganita_f64_tanh` | 1,172 | 44 | 0 | — |
| `powf` (2,825) | `ganita_f64_pow` | 2,576 | 248 | **1** | — |
| `powi` as plan D5's pow (535) | `ganita_f64_pow(x, n)` | 510 | 25 | 0 | — |
| `atan2` (1,044) | `ganita_f64_atan2` | 896 | 148 | 0 | — |

- None of them is correctly rounded on every row, and the builtins' bits differ by target (x87 on x86_64, a polyfill
  on aarch64). That is the case for ADR 0003's correctly rounded primitives. **Since M0 part 3 (§2c) the class-C rows
  run on them and are gated at 0 ulp**; this table is now the harness's ungated shadow lines, the record of what the
  correctly rounded set buys.
- The one row worse than 1 ulp: `ganita_f64_pow(-1.0, f64::MAX)` gives +∞ where the answer is 1 (every finite
  double that large is an even integer). This is ganita's open issue 2026-11-08, `pow(−1, huge)`. bodh never calls
  ganita's pow.
- These are x86_64 ELF's numbers. Where a stdlib function sits on a builtin, its bits differ on aarch64. That covers
  `f64_exp`, `f64_ln` and `f64_log2`, and ganita's atan2, which calls the `f64_atan` builtin: 158 rows at 1 ulp on
  aarch64 against 148 on x86_64. `scripts/gates.sh` exempts exactly those shadow lines from its cross-target
  comparison; every gated line is identical.

## 1. Generated constants through the compiler (M0 step 6, 2026-12-02)

`src/constants.cyr` is generated by `scripts/golden/gen.py` from `rust-old/src`. It holds the 5 public TK92
constants, the 48 AS241 coefficients and 7 Rust std float constants. The generated lookup
`tests/constants_rows.cyr` reads each back through the compiler, and the harness compares it with its golden row:
**60 / 60 bit-identical**.
- The values come from two independent readings of the Rust source: `rustsrc.py`'s line reader and
  `validate.py`'s brace-tracking token scanner. Both find the same 60.
- MIN_POSITIVE, MAX, the infinities and NaN have no short positional literal, so they are typed globals holding their
  bit patterns.
- This replaces pramana's separate `probe_tables.py`.

## 2. Baselines

### 2a. The parity harness (M0 part 2, 2026-12-02)

`cyrius test` on x86_64 ELF, plain and with `--bounds`:
`2 modules, 0 failing | rows: 5825 ok, 0 failed, 15538 measured, 0 pending, 0 accepted`.
The measured rows were §0.2's class C, on the stdlib. Part 3 gates them (§2c) and runs the harness on all three
targets (§2e).

### 2b. The oracle checks itself (M0 part 2, 2026-12-02)

- `scripts/golden/mpfr_ref.py`: all self-checks pass on MPFR 4.2.2. They cover exact results, IEEE special cases,
  subnormal and overflow rounding, `atan2`'s signed zeros and π, and sqrt against Python's.
- `scripts/golden/validate.py` re-derives all 21,363 rows: **all match**.
- A tamper test on a scratch copy corrupted the last bit of one output for each of the 23 math functions, plus one
  constant. `validate.py` reported all 24.
- `gen.py --check` regenerates byte-identical files, and `--digests` matches `scripts/golden/digests.txt`.

### 2c. The correctly rounded primitives (M0 part 3, probe P5, 2026-12-02)

`scripts/vendor_crmath.py` assembles `src/crmath.cyr` and `src/crmath_data.cyr` from three siblings' git tags:
- exp, ln, pow and atan2 from kimiya 2.0.1 (50 functions with their closure);
- log1p and log2 from pramana 2.0.1 (10);
- tanh from ushma 2.0.0 (5);
- 47 tables in all.

Every prefix is renamed to `_bdh_`. Every helper ushma's tanh and pramana's log1p/log2 reach through their own copies
is asserted to be kimiya's, text for text, and kept once. `--check` regenerates the files from the tags and compares
them.

The harness's class-C rows now run on them, gated at 0 ulp: **all 15,538 exact**, and the corpus is **21,363 ok, 0
failed, 0 measured** (`2 modules, 0 failing`).

### 2d. The dense MPFR sweep: `cr_verify.py` (M0 part 3, 2026-12-02)

`scripts/golden/cr_verify.py` is adapted from ushma's (kimiya's before it):
- kimiya's argument families and the published hard cases for exp, ln, pow and atan2, and ushma's for tanh;
- bodh's call sites for pow (TK92, Stevens, the power law, ACT-R, social impact) and atan2 (an Affect's (arousal,
  valence));
- new families for log1p and log2: the 2⁻⁶⁰ and 2⁻¹⁰ switches, the −1 end, the powers of two, the ln table's edges.

It also recomputes EXP_OVF, EXP_UNF and TANH_ONE by bisection on MPFR and finds them equal to the vendored tables.

Full run, MPFR 4.2.2:

| Function | Arguments per target | Accurate path forced | Mismatches (ELF, PE, aarch64) | Fast path fell back |
|---|---|---|---|---|
| exp | 1,096,454 | 100,045 | 0, 0, 0 | 2.9·10⁻⁴ |
| ln | 1,001,201 | 100,039 | 0, 0, 0 | 6.2·10⁻⁵ |
| pow | 1,626,099 | 100,537 | 0, 0, 0 | 1.6·10⁻⁴ |
| atan2 | 954,417 | 100,411 | 0, 0, 0 | 1.7·10⁻⁵ |
| tanh | 1,082,051 | 100,045 | 0, 0, 0 | 1.3·10⁻⁵ |
| log1p | 887,044 | 100,040 | 0, 0, 0 | 1.1·10⁻⁶ |
| log2 | 1,100,961 | 100,039 | 0, 0, 0 | 0 |

- 7,748,227 arguments per target, every result and every fast-path flag identical on the three targets.
- On the special values, glibc misrounds pow on two published hard cases and log1p at 2 and at 307. bodh's
  functions match MPFR on all of them.
- `--quick` (a seeded tenth of each family's bulk, about 776,000 arguments) is the routine gate in `scripts/gates.sh`.

### 2e. Three targets: `scripts/gates.sh` (M0 part 3, 2026-12-02)

`bash scripts/gates.sh` runs every gate, one step and one target at a time. Logs go to `build/gates/`. **All steps
exited 0 in 127 s** on 2026-12-02:
- the oracle: `gen.py`, the digests, `validate.py`, the MPFR self-checks, `vendor_crmath.py --check`, and
  `cr_verify.py --quick` on ELF, aarch64 and PE (84 s);
- the build and `distlib --check`;
- the corpus on x86_64 ELF, ELF `--bounds`, PE (wine) and aarch64 (qemu): **one parity summary line on all four**,
  `2 modules, 0 failing | rows: 21363 ok, 0 failed, 0 measured`, no warning line, and every per-function line
  identical (the builtin-backed shadow lines are exempt, §0.2);
- bench, fuzz, fmt/lint/doc on every file, vet, `deps --locked` and `cyrius audit`;
- the probes (§3).

Coverage, surface parity and the Rust-test ledger SKIP until M1 brings the first public `bdh_` function, and the
example until M6. Each is named in the run.

## 3. Probes (M0 step 9, 2026-12-02)

`bash scripts/probes/run.sh` runs P1, P2, P3 and P8 on x86_64 ELF, PE (wine) and aarch64 (qemu), one at a time, and
`--all` adds P7. P4 is the harness's `math` module (§0.1), and P5 is §2c–2d.

### P1: the result shapes (`p1_shapes.cyr`, self-checking)

All 14 checks pass on every target:
- a fallible constructor filling caller storage (`BdhX_new(out, …)`, refusing without writing, refusing a null `out`);
- an `impl` method and its mangled name `BdhProbeAffect_intensity`;
- a 16-byte struct returned by value;
- a tuple through `out` and as a multi-value return;
- the one-word `Option` (−1 for `None`);
- a caller buffer with a count, and a buffer too small;
- the value-form `Result` with an f64 payload and with an error code;
- a generated constant.

This confirms ADR 0002 rows 2–5 and 15's naming. cyrius's own repro of the small-struct `Result` miscompile still
crashes at 6.7.18 (exit 139), so the out-pointer shapes stay.

### P2: f32 (`p2_f32.py`)

`(max_score + 1 − score)` in f32 locals (`f32_from(1.0)` for the 1, `f32_to` to widen), as `score_dimension`
reverse-keys, ran on 10⁶ seeded pairs:
- Likert scales, every binade, raw bit patterns, ±0, the extremes, ±∞.
- **0 mismatches against binary32** on every target.
- The layouts are as bodh's types need: a usize, usize, f32 struct is 20 bytes, an f32 pair 8, an `f32[N]` has
  stride 4.
- One cross-target difference, benign: ∞ − ∞ gives the default NaN, with its sign set on x86_64 and clear on aarch64
  (2 rows).
  - It is the same hardware difference pramana's ADR 007 row 17 met.
  - bodh never reaches it: `score_dimension` refuses non-finite scores first, and JSON writes any NaN as `null`.
  - Class A matches any NaN with any NaN.

### P3: the stable sort (`p3_sort.py`)

A bottom-up merge sort of an index array by an f64 key, descending, with caller scratch. It is
`attention_bottleneck`'s stand-in for Rust's stable `sort_by`; the stdlib's `vec_sort_by` is unstable and Vec-only.
On 100,000 seeded arrays (4,730,589 keys, lengths 0–3,000, heavy on ties and on both zeros), **every order equals
Python's stable sort** on all three targets.

### P6: JSON (moved to M1; the writer half done at M1 part 3a, §4c)

The siblings' `fmtf.cyr` (impetus's, vendored by pramana and rasayan) prints f64 only; its `im_shortest` takes a
53-bit significand. serde_json writes bodh's three f32 fields with **f32's** shortest digits, so bodh needs an f32
entry point on the same Burger–Dybvig core (ledger L3).

Reading an f32 field through `f64_parse` then `f32_from` rounds twice (cyrius issue 2026-11-12; ledger L3b). The
byte-for-byte check needs the printer and a Python model of serde_json's f32 layout, read from its crate source as
text. Both land with M1's JSON codecs, where the probe's check becomes golden rows.

### P7: the probit's accuracy (`p7_probit.py`, a measurement)

1.1.0's AS241 probit, in its operation order on correctly rounded `ln` and `sqrt` (the value class C holds the port
to), against Φ⁻¹(p) found at 256 bits (Newton's method on MPFR's erfc), over 83,264 values of p:

| Region | p values | Max error | Correctly rounded | ≤ 1 ulp | ≤ 2 ulp |
|---|---|---|---|---|---|
| central, \|q\| ≤ 0.425 | 20,000 | 5.16 ulp | 38 % | 68 % | 94 % |
| at the 0.425 split | 802 | 3.09 ulp | 22 % | 50 % | 88 % |
| tail, r ≤ 5 | 20,000 | 4.99 ulp | 32 % | 59 % | 91 % |
| at the r = 5 split | 401 | 2.39 ulp | 35 % | 61 % | 93 % |
| far tail, r > 5 (to 5·10⁻³²⁴) | 22,002 | **5.88 ulp** | 35 % | 63 % | 90 % |
| upper tail, p > 0.925 | 20,050 | 5.26 ulp | 36 % | 66 % | 92 % |
| bodh's test values | 9 | 1.70 ulp | 5 of 9 | 6 of 9 | 9 of 9 |

AS241's rational approximations are good to about 1e-16 relative, but the Horner folds and the division round several
dozen times. So the port's value, exact against 1.1.0's algorithm, is up to 5.9 ulp from the truth. Under D4 that
is a **2.1 candidate**: a probit within 1 ulp, as pramana's T1 did for Φ (for instance, AS241 as the start of a Newton
step on a correctly rounded erfc). It is no 2.0 blocker: the port reproduces 1.1.0's function exactly.

### P8: dead-code elimination (`p8_dce.sh`)

Two consumers include `dist/bodh.cyr`, one calling exp alone and one calling all seven primitives. Both build from
the bundle alone and run on every target. On x86_64 ELF the one-call consumer is **74,840 bytes against 123,992**:
dead code is removed. On PE and aarch64 the toolchain only NOPs dead code in place ("compaction declined"), so the
files stay the same size. That is a cyrius limitation pramana's P8 met too, and it is no bodh defect.

## 4. M1, the foundation

### 4a. Part 1: errors, validators, the Rust f64 surface (2026-12-02)

**Modules:**
- `src/error.cyr`: `BDH_ERR_*` in 1.1.0's variant order, then the Cyrius-only `BUFFER_TOO_SMALL`, `OUT_OF_MEMORY` and
  `DESERIALIZE`; `bdh_err_name`, `bdh_err_message`.
- `src/validate.cyr`: 1.1.0's `validate_finite` / `_positive` / `_non_negative` / `_unit` and `finite_result`, as codes,
  in Rust's check order.
- `src/mathx.cyr`: the `_bdh_*` helpers, moved from the test side unchanged, plus `_bdh_powi` (plan D5).
- All are in `[lib]` and in `tests/lib.cyr`, which the gates keep in step.

**Golden `error.tsv`, 1,638 rows, class A:**
- the variant order (4), pinning each code to Rust's numbering;
- the Display texts (4), from the `#[error(…)]` attributes;
- each validator and `finite_result` over 326 values (both zeros, the subnormals, the unit interval's ends and their
  neighbours, four NaN patterns, a seeded sweep).

`validate.py` re-derives every row with its own reader, a line state machine against gen.py's single regex, and
bit-level verdicts. A tamper test changed a Display text, swapped the variant order and dropped a refusal, and it
reported all three.

**Harness:** `3 modules, 0 failing | rows: 23001 ok, 0 failed, 0 measured`, the same line on ELF, `--bounds`, PE and
aarch64.

**Rust tests:** `tests/error.tcyr` and `tests/mathx.tcyr` carry 11 of error.rs's and math.rs's 12 tests (36 and 21
checks).
- The message-text checks of `test_validation_messages` become variant checks (plan D6).
- `std_and_libm_paths_agree` compares bodh's one path with the stdlib's math, within its 8 ε.
- `test_error_serde_roundtrip` is deferred to part 3 (JSON).
- `scripts/rust_test_ledger.py --check`: 422 tests in all, 11 carried, 1 deferred, 410 due with their milestones.

**Surface parity:** `scripts/surface_parity.py --check` maps every public item of error.rs (math.rs has none), with
BodhError's two serde derives pending part 3.

**Coverage:** 2 of 2 public functions executed.

**Benches** (`tests/foundation.bcyr`, Cyrius only: 1.1.0 benched none of these crate-private items), per call, with
about 5 ns of the function-pointer call included:

| exp | ln | log1p | log2 | atan2 | tanh | pow (x^0.88) | validate_unit | clamp01 |
|---|---|---|---|---|---|---|---|---|
| 46 ns | 55 ns | 92 ns | 108 ns | 114 ns | 119 ns | 138 ns | 11 ns | 12 ns |

That is within kimiya's measured 39–138 ns for the method, and the cost plan §9 expects bodh's ratios to carry.

**`scripts/gates.sh`:** all steps exit 0 (56 s).

### 4b. Part 2: the work-table pool (2026-12-02)

`src/pool.cyr` is pramana 2.0.1's pool, renamed `_pmn_` → `_bdh_`. The design is kimiya's ADR 0007, plan D7:
- eight slots claimed by compare-and-swap, grown on the freelist and freeing what they outgrow;
- a block of its own past the eighth claim or over 1 MiB;
- overflow-safe size arithmetic (`_bdh_sz_add`, `_bdh_sz_mul`);
- a bump allocator over a claim, for part 3's JSON readers.

`freelist` joins `[deps] stdlib`, and `thread` joins `[test] stdlib`. The parity harness now fails a module that leaves
a slot claimed.

| Check | Result (ELF, PE, aarch64) |
|---|---|
| `tests/pool.tcyr` (37 checks): claims, reuse, growth, the 1 MiB cap, the overflow past eight, a refused claim, the bump allocator, sizes past 2⁶³ refused | all pass |
| its soak: 10⁴ claims with an allocator each | **0 bytes** of bump heap, nothing left claimed |
| `tests/pool_threads.tcyr`: four threads, three claims each against eight slots, every word tagged and read back | 15,772,362 words checked, **0 changed**, 0 failed claims, at most 8 slots held; the overflow count varies with scheduling (18,035–24,581) |

`tests/pool.bcyr`, per operation, x86_64:

| Claim and release 256 bytes (a slot hit) | Claim, bump allocator, 4 allocations, release | Nine nested claims, the ninth past the pool |
|---|---|---|
| 21 ns | 93 ns | 309 ns |

**`scripts/gates.sh`:** all steps exit 0 (70 s). The cross-target diff exempts the thread test's scheduling-dependent
info line; its checks are gated.

### 4c. Part 3a: serde_json's text (2026-12-02)

**What serde_json writes.** bodh 1.1.0's lockfile resolves serde_json 1.0.154 and zmij **1.0.23**, which writes both
float types. Read from zmij's source as text (no Rust run):
- the digits are Schubfach's shortest round-trip, the closest, a tie to the even digit;
- an f64 is positional for decimal exponents −5…15 and an f32 for −6…12, with `.0` on an integer;
- otherwise `d.ddde±x`, the exponent signed and unpadded (`e+7`, `e-45`);
- serde_json writes `null` for NaN and ±∞.

zmij 1.0.23 restructured 1.0.21's layout code, so the version matters.

**The printers:**
- `src/fmtf.cyr` is impetus 2.0.0's f64 printer, vendored by `scripts/vendor_fmtf.py`. pramana and rasayan checked it
  against serde_json byte for byte.
- `src/fmtf32.cyr` is generated by the same script. Its digit core is the f64 core with binary32's constants swapped
  in (fraction width, implicit bit, bias, the power-of-two boundary), asserted line by line on every `--check`, and its
  layout is zmij's f32 layout.

**`src/json.cyr`'s writers** are pramana 2.0.1's, minus the String, bool and matrix writers bodh doesn't need: they
reserve their worst case first, so they return OUT_OF_MEMORY instead of aborting. The f32 writer and
`bdh_err_to_json` (`{"Variant":""}`, refused for NONE and the Cyrius-only codes) are new.

**Golden `json.tsv`, 7,425 rows, class A:**
- 4,469 f64 values: every power of two, the layout edges ±1 ulp, random binades and bit patterns, bodh's constants;
- 2,807 f32 values: every power of two, the layout edges, 2,000 random bit patterns, Likert quarter points;
- 113 usizes, 25 arrays, 11 error codes.

They include 9 exact ties, where two shortest candidates are equally close. Ties go to the even digit, so 2⁻²⁵ prints
`2.9802322387695312e-8` and f32 2⁻¹² prints `0.00024414062`.

**Model 1 and model 2:**
- Model 1 (`emit/m_json.py`) finds the digits by an exact rational search of each value's rounding interval.
- Model 2 (`validate.py`) proves each text instead of recomputing it:
  - it reads back to the value;
  - no decimal with a digit fewer does (the nearest such below and above x don't);
  - it is the closer of the two same-length neighbours that read back, a tie to even;
  - its layout is zmij's.
- For f64, the digits also equal Python's `repr` on all 3,066 nonzero finite values.
- A tamper test corrupted six rows: a trailing zero, a missing exponent sign, a tie broken up for an f64 and for an
  f32, an f32 written with its widening's digits, and an error message. It reported all six, each with the right
  reason.

**Harness:** `4 modules, 0 failing | rows: 30426 ok, 0 failed, 0 measured`, one line on ELF, `--bounds`, PE and
aarch64. `tests/json.tcyr` (36 checks) covers the writers' contracts and 10⁴ writes into one builder with 0 bytes of
heap growth.

**Bench** (`tests/json.bcyr`, per write, x86_64):

| An f64 | An f32 | A usize | A two-f64 struct |
|---|---|---|---|
| 1.57 µs | 445 ns | 85 ns | 4.1 µs |

The f64 printer's bignum is the cost; rasayan measured 3.7 µs on its host.

**`scripts/gates.sh`:** all steps exit 0 (142 s), with `vendor_fmtf.py --check` added.

### 4d. Part 3b: reading serde_json's documents (2026-12-02)

**What serde_json reads.** bodh 1.1.0 depends on serde only (serde_json is a dev-dependency), so the reference is
serde_json 1.0.154's `from_slice`, read from its source as text (`de.rs`, `read.rs`), with `float_roundtrip`:
- a float is rounded once and correctly, and an f32 field's decimal straight to f32 (`single_precision`);
- an integer goes through `u64 as f64` / `i64 as f32`, one rounding too; `-0` is the float −0.0, so a usize refuses it;
- a string serde_json reads is checked (escapes, surrogate pairs, UTF-8); a skipped one only for syntax;
- every struct key is decoded and checked, the unknown ones too;
- serde derive's rules: the map form (unknown members skipped, a field twice or missing refused) or the sequence form
  of exactly the fields' count; a unit variant as `"Name"` or `{"Name":null}`; a newtype variant as `{"Name":value}`.

Without `float_roundtrip`, serde_json's parse is not correctly rounded on some decimals of 16 or more digits. bodh
records the correctly rounded value, as the sibling ports do (ADR 0004, amended).

**The readers** (`src/json.cyr`) are pramana 2.0.1's, renamed:
- the pre-pass for bayan's gaps (ledger L7: integers past 2⁶³, `-0`, raw control bytes; L9: exponents of 7 or more
  digits), and a document-size guard (L8);
- bayan's tree in a work-table arena of 24 times the text, doubling;
- readers for f64, usize, String, Vec<f64>, and serde's struct, unit-variant and newtype-variant rules.

bodh adds the f32 reader, pravash 2.0.0's midpoint step (L3b). The document keeps its rewritten text. Where the f64
nearest the decimal is exactly an f32 midpoint, the decimal's digits are compared with it as bignums, and an integer
past 2⁵³ is compared as a word. 562 golden f32 documents take the decimal step and 141 the integer one.
`bdh_err_from_json` reads a 1.x BodhError to its code, the message checked and dropped.

**Golden rows**, `json.tsv` +9,831, class A:
- 2,971 one-number documents, each read as an f64, an f32 and a usize:
  - hand edges: the range and underflow thresholds of both formats, `-0`, 2⁶³, 2⁶⁴, exponents of 7 to 9 digits, 37
    malformed documents and 6 that hold no number;
  - the shortest texts both printers write;
  - 400 random decimals of 1 to 40 digits;
  - 90 exact f64 midpoints, each also nudged up and down by one unit 24 places past its last digit;
  - two exact f32 midpoints in every third binade, nudged both ways and moved past the f64 neighbour;
  - the u64 → f32 midpoints past 2⁵³, ±1;
- one document of a million bytes (`0.` and 999,999 zeros, then `15e1000000`: 1.5), for L9's in-range path;
- 64 Vec<f64> documents and 126 BodhError documents. The BodhError set covers every variant with 24 messages:
  escapes, surrogates, invalid UTF-8 and raw controls;
- 696 Probe documents, a harness struct `{a: f64, b: f32, n: usize, v: Vec<f64>}`, and 31 Level documents
  (`{Low, Mid, High}`). The Probe set covers both forms and shuffled orders, each field missing or twice or malformed,
  27 kinds of skipped member, and 450 one-byte mutations.

Two models give each verdict:
- **Model 1** (`emit/serde_read.py`) parses a tree by serde_json's skip grammar, then applies serde's rules to it. It
  rounds by CPython's int/int division and an exact search of f32 neighbours.
- **Model 2** (`validate.py`) is pramana's type-guided stream. It rounds by `float()` and an exact rational rounding.

Each also models bayan's whole-document refusals. They agree on all 9,831 documents and on the 9 that bayan refuses
while serde_json reads them: 3 duplicate keys, 3 nestings past 128, 3 lone surrogates, all in skipped members. Those
rows keep serde_json's value; their note names ADR 0002 row 16, and the harness accepts the port's refusal there only.

**Tamper tests** (each restored):

| Change | Rows that fail |
|---|---|
| the f32 midpoint step dropped from the port | 193 |
| the u64 → f32 midpoint compare broken | 16 |
| leading whitespace refused | 7 |
| model 1's f32 ties sent to odd | 238 (`validate.py`) |

**Harness:** `4 modules, 0 failing | rows: 40248 ok, 0 failed, 0 measured, 0 pending, 9 accepted`, one line on ELF,
`--bounds`, PE and aarch64.

The writer rows are byte-identical to part 3a's: json.tsv without the reader rows renders to the committed digest.

**Tests:**
- `tests/json.tcyr` has 133 checks: the readers on each kind's edges, the f32 midpoints from both sides, u64 → f32,
  serde's struct and variant rules, the error codec, and 10⁴ reads with 0 heap bytes and no slot left claimed.
- `tests/error.tcyr` carries 1.1.0's `test_error_serde_roundtrip`, so all 12 of error.rs's and math.rs's Rust tests
  are carried.
- `tests/bodh.fcyr` fuzzes the seven readers on 21,000 mutated documents a pass. 1,999 are accepted, and every one
  round-trips. No other code appears, no slot is left claimed, and a second pass grows no heap and gives the same
  digest. It also passes under `--poison --bounds`.

**Bench** (`tests/json.bcyr`, a whole document per read, x86_64):

| An f64 (17 digits) | An f32 | An f32 at a midpoint | A four-field struct | BodhError |
|---|---|---|---|---|
| 1.14 µs | 521 ns | 2.71 µs | 4.04 µs | 1.40 µs |

**A build cost.** With `bayan` in `[deps] stdlib`, every compile takes bayan's bundle and its unicode tables in (bayan's
open issue 2026-10-31). The scaffold binary (`src/main.cyr`, which calls nothing of bayan's) grows from 31,048 to
403,240 bytes after dead-code elimination, and its build from 0.15 to 0.51 s. `dist/bodh.deps` now names bayan and
fnptr, so a consumer pays the same. Measured, not gated; an addendum is drafted (`issues/`).

**Corrected in passing.** CLAUDE.md and the plan's language review said every `var buf[N]` in a function is static.
That has not been true since Cyrius 6.3.15: an array local lives in its frame, per call and per thread, unless it is
past the ~120 KB frame budget, which the compiler warns about. Both now say so.

**`scripts/gates.sh`:** all steps exit 0 (137 s). The first run had other work beside it, and wine truncated three PE
test logs: they exited 0 with no summary, which the script reports as a failure. Run alone, every step was clean.

## 5. M2, the closed forms

### 5a. Part 1: psychophysics (2026-12-02)

**What ports.** `src/psychophysics.cyr` holds 1.1.0's nine functions: `weber_fechner`, `weber_fraction`,
`stevens_power_law`, both Fitts forms with their `_full` variants, and both Hick forms. Each runs in 1.1.0's operation
order and check order on the correctly rounded `ln`, `log2` and `pow`, and returns a value-form `Result`.

The `StevensExponent` enum, its names and its `value` table are generated into `src/psychophysics_data.cyr` from
1.1.0's text (`scripts/golden/emit/datafile.py`, which M3–M5's enums reuse). Its JSON codec is two lines over two new
shared helpers in `src/json.cyr`: `_bdh_json_w_enum` writes and `_bdh_json_read_enum` reads, by the enum's name
function and member count.

Where 1.1.0 has no `finite_result`, the port returns the non-finite value too:
- `weber_fraction` overflows to `Ok(+∞)`;
- `fitts_law` gives `Ok(+∞)` once `2 · D` overflows, and `Ok(−∞)` once `(2 · D) / W` underflows to 0;
- the `_full` forms give `Ok(NaN)` for b = 0 times an infinite ID;
- hicks gives `Ok(±∞)` for a huge b.

**Golden rows**, `psychophysics.tsv`, 19,160 in all:

| Function | Class | Rows | Ok | InvalidParameter | ComputationError |
|---|---|---|---|---|---|
| `weber_fechner` | C | 4,052 | 1,323 | 2,609 | 120 |
| `weber_fraction` | B | 630 | 476 | 154 | — |
| `stevens_power_law` | C | 4,142 | 1,393 | 2,512 | 237 |
| `StevensExponent::value` | A | 6 | 6 | — | — |
| `fitts_law` | C | 855 | 690 | 165 | — |
| `fitts_law_shannon` | C | 855 | 699 | 156 | — |
| `fitts_law_full` | C | 1,976 | 1,185 | 791 | — |
| `fitts_law_shannon_full` | C | 1,976 | 1,337 | 639 | — |
| `hicks_law` | C | 640 | 580 | 60 | — |
| `hicks_law_full` | C | 3,901 | 2,461 | 1,440 | — |
| `StevensExponent::to_json` | A | 6 | 6 | — | — |
| `StevensExponent::from_json` | A | 121 | 31 accepted | 90 `Deserialize` | — |

The grid:
- **Edges.** Every argument runs over 16 edges: ±0, ±the smallest subnormal, the largest subnormal, MIN_POSITIVE, 0.5,
  1, 2, 10¹⁰, ±MAX, ±∞, NaN and −1. The edges are crossed in full up to three arguments; a four-argument function
  crosses each pair while the other pair is held.
- **1.1.0's own test cases.**
- **Branch points**, at, one ulp below and one ulp above:
  - weber_fechner's normal-ratio test, with S / S0 at MIN_POSITIVE through exact and inexact divisions, and at
    overflow;
  - fitts_law's `2 · D` overflow and `(2 · D) / W` underflow;
  - the Shannon form's `D / W + 1` at the 1 + 2⁻⁵³ tie.
- **Seeded calls:** 300 or more per function, across the full range and a study's range.
- **ADR 0002 row 8:** 556 hicks rows have a `usize` at or past 2⁶³. Each keeps 1.1.0's result and names the row in its
  note. 1.1.0 itself refuses 168 of them, and the port refuses all 556.

**Two models.**
- **Model 1** (`emit/m_psychophysics.py`) uses Python's float operations and reads the enum with `rustsrc.py`'s
  regular expressions.
- **Model 2** (`validate.py`, about 410 lines) was written by a separate agent that had only the Rust source, the row
  format and `validate.py`, and saw neither model 1 nor the port (plan §3.2):
  - `+ − × ÷` are exact rationals rounded once, with IEEE's special values and zero signs written out by hand, which
    agree with the hardware on 82,668 operand pairs;
  - the enum and its table come from `validate.py`'s own lexer;
  - it also checks that the enum carries no `#[serde]` attribute;
  - it checks coverage: every function's error variants are reached, weber_fechner's both branches are reached, and
    the ratio sits exactly at MIN_POSITIVE and at the largest subnormal.

The two agree on all 19,160 rows. Model 2's tamper tests each failed exactly the planted row:
- a flipped bit on a weber_fechner value in each branch;
- a hicks_law −0 turned to +0;
- a `from_json` verdict reversed;
- a refusal's variant changed;
- a row-8 note dropped;
- the MIN_POSITIVE rows deleted, which the coverage check caught.

**Tamper tests on the port** (each restored):

| Change | Rows that fail |
|---|---|
| weber_fechner's `ratio >= MIN_POSITIVE` written `>` | 8 (the ratio exactly at MIN_POSITIVE) |
| fitts_law's `(2 · D) / W` regrouped as `2 · (D / W)` | 17 (12 fitts_law, 5 fitts_law_full) |

**Harness:** `5 modules, 0 failing | rows: 59020 ok, 0 failed, 0 measured, 0 pending, 397 accepted`, one line on ELF,
`--bounds`, PE and aarch64. Every psychophysics row matched on the first replay. The 397 accepted are M1's 9 bayan
refusals (row 16) and 388 hicks rows under row 8, counted quietly on their functions' lines. `scripts/gates.sh`: all
steps exit 0 (158 s), and execution coverage is 17 of 17 public functions.

**Tests:**
- `tests/psychophysics.tcyr` has 52 checks:
  - all 24 of psychophysics.rs's tests, under their Rust names, with their own tolerances, and asserting the variant
    where 1.1.0 asserts only `is_err()`;
  - the row-8 refusals, and 2⁶³ − 1 accepted;
  - a value that is no member (ADR 0002 row 17);
  - the documents' edges.
- The Rust-test ledger carries 36 of 422 tests, and surface parity maps 23 items in 3 modules.
- `tests/bodh.fcyr` adds the StevensExponent reader: 8 readers, 24,000 documents a pass, 2,025 accepted, and every one
  round-trips.

**Bench** (`tests/psychophysics.bcyr`, x86_64; the Rust column as `docs/benchmarks-rust-v-cyrius.md` takes it):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `weber_fechner(200, 100, 1)` | 8.23 ns | 103 ns | 12.5× |
| `fitts_law(256, 4)` | 5.59 ns | 35 ns | 6.3× |
| `fitts_law_shannon(256, 4)` | 5.67 ns | 130 ns | 22.9× |
| `stevens_power_law(100, 1, 0.33)` | 14.44 ns | 166 ns | 11.5× |
| `hicks_law(8, 1)` | 5.75 ns | 29 ns | 5.0× |

The ratio is the primitive's. `log2(128)` takes log2's exact-power fast path, while `log2(65)`, one `ln` and one `pow`
take the full correctly rounded path.

**P7: accuracy against the formula** (`scripts/probes/p7_closed_forms.py`, a measurement; plan D4). Class C holds the
port to 1.1.0's operation order at 0 ulp. P7 asks how far that value is from the formula's true value, computed at 256
bits from the same inputs. It measures three sets:
- a study's range: 20,000 seeded calls per function, with stimuli across eight decades and Fitts distances in pixels;
- every Ok golden row, across the full range;
- sweeps where the result nears 0.

| Function | A study's range: max (≤ 1 ulp) | Golden rows: max | Near 0 |
|---|---|---|---|
| `hicks_law` | 1.28 ulp (99.1 %) | 1.16 ulp | — |
| `hicks_law_full` | 1.50 ulp (97.4 %) | 2.68 ulp | — |
| `stevens_power_law` | 1.29 ulp (99.1 %) | 9.0·10¹⁵ ulp | — |
| `weber_fechner` | 589 ulp (95.2 %) | 8.79 ulp | 1.5·10¹⁵ ulp |
| `fitts_law` | 968 ulp (93.4 %) | 2.6·10¹² ulp | 1.3·10¹⁵ ulp |
| `fitts_law_full` | 1,530 ulp (89.3 %) | 8.4·10⁵ ulp | — |
| `fitts_law_shannon` | 360 ulp (73.7 %) | 8.7·10¹⁵ ulp | 6.5·10¹⁵ ulp |
| `fitts_law_shannon_full` | 43.9 ulp (93.6 %) | 8.0·10¹⁵ ulp | 0.58 ulp |

- **Within 1.5 ulp in a study's range:** Hick's law and Stevens' law. Each is one correctly rounded primitive and one
  or two roundings after it.
- **A rounding before the log** sets the error of the log forms where their result nears 0:
  - weber_fechner rounds S / S0, and that error is multiplied by 1/|ln(S / S0)| as S nears S0;
  - fitts_law rounds 2D / W, and log2 nears 0 as D nears W / 2;
  - the Shannon form rounds D / W + 1 before log2. Below D / W = 2⁻⁵³ that sum is exactly 1, so the result is 0 where
    the truth is D / (W ln 2).
  - Each is accurate away from that zero (the `_full` Shannon sweep at a = 0.1 stays within 0.58 ulp).
  - These are 2.1 candidates (D4), recorded in the roadmap: ln(S / S0) through log1p of the exact difference S − S0
    near 1 (Sterbenz), and the Fitts IDs through log1p (or a correctly rounded log2(1 + x)) of (2D − W) / W and D / W.
- **The full-range extremes** (10⁵ ulp and up) come from an intermediate leaving the normal range before the last
  operation:
  - a subnormal quotient, `fitts_law(5e-324, 3)`;
  - S^n underflowing to 0 before a huge k multiplies it, `stevens_power_law(2⁻¹⁰²², −MAX, 2)`;
  - D / W + 1 rounding to exactly 1 under a huge b.
  - These are 1.1.0's operation order at binary64's edges, not a port defect.

### 5b. Part 2: learning (2026-12-02)

**What ports.** `src/learning.cyr` holds 1.1.0's five functions:
- `ebbinghaus_forgetting` and its `_full` form;
- `spaced_repetition_interval`;
- `power_law_of_practice`;
- `rescorla_wagner`.

`src/learning_data.cyr` holds `ReinforcementSchedule` and its `extinction_resistance` table, generated. Its arms are not
in declaration order, and the readers key them by variant. Details that the rows pin:
- **The exponent cap.** spaced_repetition_interval's exponent `repetition − 1` saturates at i32::MAX, as 1.1.0's
  `i32::try_from(…).unwrap_or(i32::MAX)` does.
- **`powi`.** It is the correctly rounded pow (plan D5, ADR 0002 row 11).
- **u32 parameters** (`repetition`, `trial`) are refused with InvalidParameter outside [0, 2³²), before any work (ADR
  0002 row 8). No Rust value lies there, so no golden row does either; the unit tests cover it.

**Golden rows**, `learning.tsv`, 10,038 in all:

| Function | Class | Rows | Ok | InvalidParameter | ComputationError |
|---|---|---|---|---|---|
| `ebbinghaus_forgetting` | C | 906 | 753 | 153 | — |
| `ebbinghaus_forgetting_full` | C | 3,912 | 1,401 | 2,511 | — |
| `spaced_repetition_interval` | C | 925 | 688 | 141 | 96 |
| `power_law_of_practice` | C | 2,428 | 915 | 1,513 | — |
| `ReinforcementSchedule::extinction_resistance` | A | 5 | 5 | — | — |
| `rescorla_wagner` | B | 1,753 | 1,203 | 540 | 10 |
| `ReinforcementSchedule::to_json` | A | 5 | 5 | — | — |
| `ReinforcementSchedule::from_json` | A | 104 | 26 accepted | 78 `Deserialize` | — |

The grid follows part 1's rules, with these branch points:
- exp leaving the normals, reaching its last subnormal, and rounding to 0, each at, one ulp below and one ulp above;
- the exponent at 2³¹ − 1, 2³¹ and 2³¹ + 1, with eases within a few ulps of 1, where the cap shows;
- pow's overflow and underflow thresholds: 2.5⁷⁷⁴ against 2.5⁷⁷⁵, 2¹⁰²³ against 2¹⁰²⁴, and 0.5¹⁰⁷⁴ against 0.5¹⁰⁷⁵,
  which is a tie to 0;
- 1.1.0's closed-form and blocking tests, one row per trial.

**Two models.** Model 2 was again written by a separate agent from the Rust source alone, and it agrees on all 10,038
rows the first time. It also moved part 1's enum checks into one shared reader (`unit_enum_from_source`, which tracks
braces), with one `SerdeModel` branch for every fieldless enum. Its tamper tests each failed exactly the planted row:
- spaced_repetition_interval at the three exponents near the cap;
- a rescorla_wagner value, and the sign of one of its zeros;
- an ebbinghaus subnormal;
- three `from_json` verdicts;
- a swapped table arm.

Its coverage checks caught each deleted set of rows.

**Tamper tests on the port**, and a change to class B:

| Change | Rows that fail |
|---|---|
| the exponent's i32::MAX cap dropped | 28 |
| rescorla_wagner regrouped as α · (β · (λ − ΣV)) | **none** under class B's "≤ 2 ulp": 156 rows moved by 1–2 ulp and passed. With class B gated at 0 ulp: 156 |

Class B's tolerance came from the siblings, who compared against Rust's own printed bits. bodh's oracle evaluates every
class-B row in 1.1.0's operation order with IEEE operations, so any distance at all is a port defect. The harness now
takes class B's bound from a hook, `_par_b_bound`, at 0 ulp for every function. This narrows the class and never widens
it (plan §6). Every class-B row, M1's included, was already at 0 ulp.

**Harness:** `6 modules, 0 failing | rows: 69058 ok, 0 failed, 0 measured, 0 pending, 397 accepted`, one line on ELF,
`--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (123 s); execution coverage 26 of 26 public functions.

**Performance: the validators inlined.** rescorla_wagner calls no primitive, yet first ran at 47 ns against Rust's
2.88 ns. The time went to four validator calls, each calling `_bdh_is_finite`. Rewritten as single expressions,
`(1 − (finite & (x > 0))) · code` and `x − x == 0`, they take `#inline`, as pramana's checks do. They give the same
bits on every error, math and science row.

| Twin | Before | After |
|---|---|---|
| `_bdh_validate_unit` (`tests/foundation.bcyr`) | 11 ns | 4 ns |
| `learning/rescorla_wagner` | 47 ns | 22 ns |
| `learning/ebbinghaus_forgetting` | 85 ns | 64 ns |
| `learning/power_law_of_practice` | 171 ns | 157 ns |
| `psychophysics/weber_fechner` | 105 ns | 85 ns |
| `psychophysics/fitts_law` | 36 ns | 29 ns |
| `psychophysics/stevens_power_law` | 170 ns | 163 ns |
| `psychophysics/hicks_law` | 29 ns | 27 ns |

**Bench** (`tests/learning.bcyr`, x86_64):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `ebbinghaus_forgetting(1, 2)` | 5.76 ns | 64 ns | 11.1× |
| `rescorla_wagner(0.5, 0.5, 1, 0.3)` | 2.88 ns | 22 ns | 7.6× |
| `power_law_of_practice(25, 10, 0.4)` | 14.19 ns | 157 ns | 11.1× |

**Tests:**
- `tests/learning.tcyr` has 41 checks:
  - all 18 of learning.rs's tests;
  - the u32 refusals, and u32::MAX accepted;
  - the exponent's cap;
  - a value that is no member (ADR 0002 row 17);
  - the documents' edges.
- The ledger carries 54 of 422 tests, and surface parity maps 35 items in 4 modules.
- `tests/bodh.fcyr` reads 9 kinds: 27,000 documents a pass, 2,027 accepted and round-tripped.

**P7** (`p7_closed_forms.py learning`):

| Function | A study's range: max (≤ 1 ulp) | Golden rows: max |
|---|---|---|
| `spaced_repetition_interval` | 0.50 ulp (100 %) | 0.50 ulp |
| `power_law_of_practice` | 1.37 ulp (98.9 %) | 1.11 ulp |
| `rescorla_wagner` | 1.73 ulp (97.9 %) | 1.68 ulp |
| `ebbinghaus_forgetting` | 473 ulp (72.1 %) | 153 ulp |
| `ebbinghaus_forgetting_full` | 406 ulp (70.8 %) | 9.0·10¹⁵ ulp |

- **spaced_repetition_interval** is one correctly rounded pow times 1.0, so it is correctly rounded everywhere. The
  truth uses 1.1.0's capped exponent. For repetitions past 2³¹ the cap is the spec, not an error.
- **power_law_of_practice and rescorla_wagner** add one or two roundings to an exact or correctly rounded value.
- **ebbinghaus** follows exp's condition number. The quotient t / S is rounded first, and exp multiplies its relative
  error by |t / S|: up to 473 ulp at t / S ≈ 583, and about 5 ulp at t / S ≈ 10. This is a 2.1 candidate, in the
  roadmap: exp of the quotient with its exact remainder.
- **The `_full` form's full-range maximum** is MAX times exp's last subnormal, where the subnormal has only one
  significant bit.

The study's range is t from 0.01 to 1,000 days, S from 0.5 to 100, repetitions 1–30, trials 1–1,000, and α, β in
[0, 1].

### 5c. Part 3: decision (2026-12-02)

**What ports.** `src/decision.cyr` holds 1.1.0's six functions: `prospect_theory_value`, `expected_utility`,
`anchoring_bias`, `satisfice`, `regret` and `probability_weighting`. The five TK92 constants are M0's generated
`BDH_DECISION_*`. Two shapes are new:
- **A slice of pairs.** `expected_utility` takes n 16-byte (probability, utility) records (plan §8.3).
- **An `Option`.** `satisfice` returns the index, or −1 for None (ADR 0002 row 4).

A slice's pointer is checked first. A null pointer with n > 0, or a negative n, is InvalidParameter; a null pointer
with n = 0 is the empty slice. So `satisfice`, which 1.1.0 can't fail, returns a Result in the port (ADR 0002 row 18,
new).

Details the rows pin:
- x = −0 − (+0) is a gain, and pow(−0, α) keeps its sign for an odd integer α;
- the probability sum's limit is `1.0 + 1e-9` in binary64;
- `|p − 1| < EPSILON` returns 1 at p = 1 − 2⁻⁵³;
- `regret`'s `max(d, 0.0)` returns +0 for d = −0, as max's second operand;
- probability_weighting returns Ok(NaN) when both powers underflow (γ = MAX), as 1.1.0 does.

**Golden rows**, `decision.tsv`, 8,510 in all:

| Function | Class | Rows | Ok | InvalidParameter | ComputationError |
|---|---|---|---|---|---|
| `prospect_theory_value` | C | 1,010 | 766 | 207 | 37 |
| `expected_utility` | B | 679 | 516 | 160 | 3 |
| `anchoring_bias` | B | 4,514 | 1,592 | 2,922 | — |
| `satisfice` | A | 566 | 328 found, 238 None | — | — |
| `regret` | B | 659 | 572 | 87 | — |
| `probability_weighting` | C | 1,082 | 691 | 391 | — |

The lists run from empty to 64 pairs. They include 1.1.0's own cases, the check order across pairs, and running totals
exactly at the limit and a ulp either side, after one to four additions.

**Two models.** Model 2 was written by a separate agent from the Rust source alone, and it agrees on all 8,510 rows.
It reads the constants and the `1.0 + 1e-9` limit with `validate.py`'s own lexer, compares on bit patterns, and checks
token kinds strictly (an `f:0` where an `i:0` belongs fails). Its tamper tests each failed exactly the planted row:
- flipped bits in prospect_theory_value, expected_utility and probability_weighting outputs;
- the sign of regret(0, −0);
- a satisfice index;
- an `i:` changed to `f:`.

Its coverage checks caught each deleted set: the rows at the limit, at γ = 0.28, and at x = −0.

**A defect in model 1, found by a tamper test.** Swapping regret's `max(d, 0)` to `max(0, d)` passed. That swap changes
only the sign of a zero, and no row held a −0 difference. The cause: the row loop dropped repeated inputs with Python's
tuple `==`, and `0.0 == -0.0` is true there. So an input list that differed from another only in a zero's sign had been
dropped, in every M2 module, since part 1. The loop now keys on the wire text. The corpus gains those rows:

| Module | Rows before | After |
|---|---|---|
| psychophysics | 19,160 | 21,679 |
| learning | 10,038 | 11,269 |
| decision | 7,550 | 8,510 |

The port and both models match all of them, and the swapped `max` now fails its zero-sign row. §5a's and §5b's tables
hold the counts before the fix. ADR 0002 row 8 now covers 620 hicks rows, 440 of them accepted.

**Tamper tests on the port** (each restored):

| Change | Rows that fail |
|---|---|
| probability_weighting's `dist < EPSILON` written `<=` | 11 |
| regret's `max(d, 0.0)` written `max(0.0, d)` | 1 (the zero-sign row; none before the fix above) |

**Harness:** `7 modules, 0 failing | rows: 81266 ok, 0 failed, 0 measured, 0 pending, 449 accepted`, one line on ELF,
`--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (201 s, beside other builds); execution coverage 32 of
32 public functions.

**Tests:**
- `tests/decision.tcyr` has 53 checks:
  - all 24 of decision.rs's tests, including TK92's published weights and values to 6 digits;
  - the pointer and count checks;
  - the branch points.
- The ledger carries 78 of 422 tests, and surface parity maps 41 items in 5 modules.

**Bench** (`tests/decision.bcyr`, x86_64; the machine carried other builds, load average 6–10, so each is the fastest
of six runs):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `prospect_theory_value(200, 100, 0.88, 0.88, 2.25)` | 15.53 ns | 182 ns | 11.7× |
| `probability_weighting(0.3, 0.61)` | 48.21 ns | 473 ns | 9.8× |
| `expected_utility` (three pairs) | 10.97 ns | 40 ns | 3.6× |

**P7** (`p7_closed_forms.py decision`):

| Function | A study's range: max (≤ 1 ulp) | Golden rows: max |
|---|---|---|
| `regret` | 0.50 ulp (100 %) | 0.50 ulp |
| `prospect_theory_value` | 1.86 ulp (98 %+) | 1.11 ulp |
| `probability_weighting` | 4.42 ulp (83.3 %) | 4.06 ulp; 1.1·10¹² ulp at p = 1 − 2⁻⁵³ |
| `anchoring_bias` | 116 ulp (97.1 %) | 179 ulp |
| `expected_utility` | 1,200 ulp | 76.9 ulp |

- **regret** is one correctly rounded subtraction.
- **prospect_theory_value** is one correctly rounded pow of a rounded difference, times λ.
- **probability_weighting** chains three pows.
- **Cancellation** sets `expected_utility`'s error (gains and losses summed) and `anchoring_bias`'s (a + k·(t − a) when
  the result is small against a).
- **The EPSILON shortcut** at p = 1 − 2⁻⁵³ returns 1 where the true weight is about 1 − 2⁻³².

All three are 2.1 candidates in the roadmap.

### 5d. Part 4: irt (2026-12-02)

**What ports.** `src/irt.cyr` holds 1.1.0's seven functions:
- the 1PL (Rasch), 2PL and 3PL probabilities;
- item information for the 2PL and the 3PL;
- `test_information_2pl`;
- `ability_standard_error`.

It also holds the port's first struct, `BdhItemParameters` (three f64s, 24 bytes), with:
- the methods `probability` and `information`;
- serde's text written by `to_json`, a method, and read by `BdhItemParameters_from_json(out, buf, len)`, which writes
  `out` only on success (pramana's form).

Details the rows pin:
- 1.1.0's private logistic: e⁻ˣ overflows to +∞ (P = +0) below x ≈ −709.78, and 1 + e⁻ˣ rounds to 1 above x ≈ 36.7;
- guessing's half-open [0, 1), with −0 inside it;
- the 3PL information's `P < 1e-15 → Ok(0)` shortcut;
- `test_information_2pl`'s sum has no `finite_result`, so an overflowing sum is Ok(+∞);
- the items slice is checked first (ADR 0002 row 18).

**Golden rows**, `irt.tsv`, 22,759 in all:

| Function | Class | Rows | Ok | InvalidParameter | ComputationError |
|---|---|---|---|---|---|
| `rasch_probability` | C | 731 | 644 | 87 | — |
| `two_pl_probability` | C | 4,608 | 1,864 | 2,744 | — |
| `three_pl_probability` | C | 4,710 | 1,887 | 2,823 | — |
| `item_information_2pl` | C | 4,571 | 1,609 | 2,744 | 218 |
| `item_information_3pl` | C | 4,670 | 1,678 | 2,792 | 200 |
| `test_information_2pl` | C | 658 | 472 | 170 | 16 |
| `ability_standard_error` | B | 421 | 413 | 3 | 5 |
| `ItemParameters::probability` | C | 879 | 267 | 612 | — |
| `ItemParameters::information` | C | 879 | 259 | 612 | 8 |
| `ItemParameters::to_json` | A | 199 | 199 texts | — | — |
| `ItemParameters::from_json` | A | 433 | 227 read | 206 `Deserialize` | — |

The grid has these branch points:
- the logistic's edges;
- a² at and past overflow (a near √MAX);
- the 3PL's P = 1e-15 crossing, found by bisection on θ. 13 consecutive abilities straddle it, one of them giving P
  exactly 1e-15, at c = 0 and at c = 5·10⁻¹⁶. With the logistic saturated, P is exactly c, so c steps P across 1e-15
  one ulp at a time;
- Baker's (2001) 3PL table and Lord's (1980) maximum.

The item lists run from empty to 64 items: an error at the first, a middle or the last item, and sums that overflow.

The struct's documents come from the new `emit/structrows.py`, generic over a struct's fields as `emit/enumrows.py` is
over an enum's. They cover:
- both forms, in shuffled orders;
- each field missing or twice;
- M1's 27 kinds of skipped member;
- 9 bad values per f64 field;
- one-byte mutations.

9 of them hold bayan's whole-document refusals in a skipped member (ADR 0002 row 16). The corpus's accepted count grows
from 449 to 458.

**Tamper tests on the port** (each restored):

| Change | Rows that fail |
|---|---|
| item_information_3pl's `p < 1e-15` written `<=` | 1 (P exactly 1e-15) |
| item_information_2pl's `a² · P · (1 − P)` regrouped as `a² · (P · (1 − P))` | 184 (115 item, 69 test information) |

**Two models.** Model 2 was again written by a separate agent from the Rust source alone, and it agreed on every row
the first time. It proves sqrt by bracketing, not by calling it. Each to_json text is checked field by field with M1's
float-text proof, and each document is read with `SerdeModel.struct`. It reads the struct's fields, the public fns and
the `1e-15` with its own lexer. It found two gaps in model 1's grid, both now filled:
- no `ItemParameters::information` row reached its ComputationError;
- no P sat exactly one ulp below 1e-15.

Its 27 tamper tests each behaved as expected, from flipped bits to a space after a colon in a JSON text.

**Harness:** `8 modules, 0 failing | rows: 104016 ok, 0 failed, 0 measured, 0 pending, 458 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (136 s); execution coverage 40 of 40 public
functions.

**Tests:**
- `tests/irt.tcyr` has 53 checks:
  - all 23 of irt.rs's tests, including Baker's table, to 4 places, and Lord's θ_max and I_max, to 1e-12;
  - the items slice and a null item;
  - the branch points;
  - the struct's documents, written as a consumer would: a struct literal, `item.probability(θ)`, `item.to_json(sb)`.
- The ledger carries 101 of 422 tests, and surface parity maps 56 items in 6 modules.
- `tests/bodh.fcyr` reads 10 kinds: 30,000 documents a pass, 2,071 accepted and round-tripped.

**Bench** (`tests/irt.bcyr`, x86_64):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `rasch_probability(1, 0.5)` | 6.13 ns | 65 ns | 10.6× |
| `three_pl_probability(1, 0.5, 1.5, 0.25)` | 12.02 ns | 83 ns | 6.9× |
| `item_information_2pl(0, 0, 1.5)` | 5.37 ns | 37 ns | 6.9× |
| `test_information_2pl` (five items) | 39.10 ns | 419 ns | 10.7× |
| `item_information_3pl(0.5, 0, 1.2, 0.2)` | 16.96 ns | 112 ns | 6.6× |

`item_information_2pl(0, 0, 1.5)` is e⁰, the primitive's exact case.

**P7** (`p7_closed_forms.py irt`):

| Function | A study's range: max (≤ 1 ulp) |
|---|---|
| `ability_standard_error` | 1.44 ulp (98.5 %) |
| `three_pl_probability` | 3.64 ulp |
| `rasch_probability` | 5.46 ulp (94.1 %) |
| `two_pl_probability` | 10.3 ulp (80.6 %) |
| `test_information_2pl` | 266 ulp |
| `item_information_3pl` | 4.67·10⁶ ulp |
| `item_information_2pl` | 1.14·10⁷ ulp (48.7 %) |

The study's range is θ in [−4, 4], b in [−3, 3], a in [0.2, 2.5], c in [0, 0.35], 5–20 items, and TI in [0.1, 50].

- **The probabilities** carry the rounding of x = a·(θ − b) through exp, whose relative error grows with |x|.
- **The information functions** take 1 − P from the rounded P. Where P nears 1 the difference cancels:
  - at θ − b ≈ 6.8 and a ≈ 2.45, P ≈ 1 − 5.6·10⁻⁸, and P's half-ulp rounding is a 2·10⁻⁹ relative error in 1 − P,
    about 10⁷ ulp of the information;
  - once P rounds to 1, the information is 0 where the truth is a²e⁻ˣ: θ − b = 30 is 7.6·10¹² ulp off.
  - This is 1.1.0's formula, and the roadmap lists the 2.1 fix: Q = 1 − P as the logistic of −x, and P·Q as
    e⁻ˣ / (1 + e⁻ˣ)².

### 5e. Part 5: bridge (2026-12-02)

**What ports.** `src/bridge.cyr` holds 10 of 1.1.0's 11 bridges. `correlation_to_determination`, deprecated in 1.1.0
because it returned r² twice, is not carried (plan D3, ADR 0002 row 12), and the ledger retires its test. The others:
- `t_statistic_to_d_prime` and `t_statistic_to_cohens_d`;
- `variance_explained_to_reliability`;
- `correlation_effect_size`, with `EffectSize`, generated into `src/bridge_data.cyr` with its JSON codec;
- `loglog_regression_to_learning_rate`;
- `smoothing_alpha_to_stability`;
- `posterior_to_odds` and `logistic_coeff_to_odds_ratio`;
- `variance_to_arousal` and `z_score_to_valence`;
- `f_statistic_to_eta_squared`.

Most are infallible and keep 1.1.0's bare f64. The two tuple results fill the caller's `out` and return a code (ADR
0002 row 3).

**A decision: ADR 0002 row 19 (new).** Three infallible bridges take usize counts. Row 8 refuses a count at or past 2⁶³,
but a bare f64 has no Err to carry the refusal, and 1.1.0's own test calls `t_statistic_to_cohens_d(1.0, usize::MAX, 1)`.
So these read the word as the u64 it holds, as Rust reads a usize. Every 1.1.0 value is then reachable, and their golden
rows hold counts at and past 2⁶³ with no note.

Details the rows pin:
- `n1.saturating_add(n2) < 3` on u64;
- Rust's `clamp` keeps NaN, while `math::clamp01` maps it to 0;
- f64::MAX for α ≤ 0 and for p ≥ 1; +∞ for a subnormal α, where 1/α overflows (1.1.0's doc doesn't say);
- η²'s ∞/∞ = NaN when F · df_b overflows (1.1.0's value);
- η²'s `denom < 1e-15` test is kept, though df_w ≥ 1 there makes it unreachable.

**Golden rows**, `bridge.tsv`, 7,217 in all:

| Function | Class | Rows |
|---|---|---|
| `t_statistic_to_d_prime` | B | 641 |
| `t_statistic_to_cohens_d` | B | 1,319 |
| `variance_explained_to_reliability` | A | 321 |
| `correlation_effect_size` | B | 391 (365 Ok, 26 InvalidParameter) |
| `loglog_regression_to_learning_rate` | C | 668 |
| `smoothing_alpha_to_stability` | C | 424 |
| `posterior_to_odds` | B | 413 |
| `logistic_coeff_to_odds_ratio` | C | 439 |
| `variance_to_arousal` | B | 661 |
| `z_score_to_valence` | C | 423 |
| `f_statistic_to_eta_squared` | B | 1,426 |
| `EffectSize::to_json` / `from_json` | A | 4 / 87 |

The counts run over 0, 1, 2, 3, the 2⁵³ edge, 2⁶³ and 2⁶⁴ − 1. The branch points are each at, one ulp below and one ulp
above: EffectSize's 0.1, 0.3, 0.5 and |r| = 1, both signs; the smoothing and odds cut-offs; exp's and tanh's saturation.

**Tamper tests on the port** (each restored):

| Change | Rows that fail |
|---|---|
| correlation_effect_size's `|r| < 0.3` written `<=` | 2 (r = ±0.3) |
| `n1.saturating_add(n2)` written as a wrapping add | 55 |

**Two models.** Model 2, written by a separate agent from the Rust source alone, agrees on all 7,217 rows. It reads with
its own lexer EffectSize's variants, the `< 0.1 / 0.3 / 0.5` chain with each arm's category, the `> 1.0` bound and
η²'s `< 1e-15`. Its tamper tests each failed exactly the planted row or coverage item. It confirmed two things about
1.1.0 that its docs leave out: the unreachable `denom < 1e-15`, and the NaN in 45 rows where F · df_b overflows. It also
noted that the 14 `variance_to_arousal` rows with a −0 quotient rest on the project's `max` rule for zeros of opposite
sign (the second operand, +0), as every module does.

**Harness:** `9 modules, 0 failing | rows: 111233 ok, 0 failed, 0 measured, 0 pending, 458 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (152 s); execution coverage 54 of 54 public
functions.

**Tests:**
- `tests/bridge.tcyr` has 56 checks:
  - 19 of bridge.rs's 20 tests (the 20th is retired with its function);
  - the tuples' `out`;
  - a usize at 2⁶⁴ − 1;
  - EffectSize's documents and order.
- The ledger now carries 120 of 422 tests and retires 1; surface parity maps 74 items in 7 modules.
- `tests/bodh.fcyr` reads 11 kinds: 33,000 documents a pass, 2,083 accepted and round-tripped.

**Bench** (`tests/bridge.bcyr`, x86_64):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `t_statistic_to_d_prime(3.2, 40)` | 3.31 ns | 9 ns | 2.7× |
| `z_score_to_valence(1.3)` | 12.12 ns | 120 ns | 9.9× |

**P7** (`p7_closed_forms.py bridge`, the composite bridges; exp, tanh and the clamps are a single correctly rounded
primitive or exact). Inputs 1.1.0 answers with a fixed value (n = 0, F ≤ 0, α outside (0, 1)) are skipped.

| Function | A study's range: max (≤ 1 ulp) | Golden rows: max |
|---|---|---|
| `posterior_to_odds` | 0.50 ulp (100 %) | 0.50 ulp |
| `t_statistic_to_d_prime` | 1.33 ulp (98.9 %) | 1.13 ulp |
| `smoothing_alpha_to_stability` | 1.45 ulp (97.9 %) | 1.30 ulp |
| `t_statistic_to_cohens_d` | 1.74 ulp (96.7 %) | 1.39 ulp |
| `f_statistic_to_eta_squared` | 1.86 ulp (97.1 %) | 2.00 ulp |

The bridges are accurate: one or two roundings around a correctly rounded or exact primitive. 1.1.0's log1p form of the
smoothing constant keeps α down to the subnormals.

### 5f. M2 complete (2026-12-02)

| Module | Golden rows | Rust tests carried | Twins (Cyrius ÷ Rust) |
|---|---|---|---|
| psychophysics | 21,679 | 24 / 24 | 5 (4.7–23.1×) |
| learning | 11,269 | 18 / 18 | 3 (7.6–11.1×) |
| decision | 8,510 | 24 / 24 | 3 (3.6–11.7×) |
| irt | 22,759 | 23 / 23 | 5 (6.6–10.7×) |
| bridge | 7,217 | 19 / 20 (1 retired, D3) | 2 (2.7–9.9×) |

The corpus is 111,233 rows ok and 458 accepted (ADR 0002 rows 8 and 16) on ELF, `--bounds`, PE and aarch64. The ledger
carries 120 of 422 Rust tests and surface parity maps 74 items.

What M2 changed for every later milestone:
- **Shared generators:** each module's enums, tables, structs and their JSON rows come from shared generators
  (`emit/datafile.py`, `enumrows.py`, `structrows.py`, `model.py`).
- **Model 2:** each part's was written by a separate agent from the Rust source alone. Across 71,434 rows in five
  modules it found no misreading by model 1, and two thin spots in a grid.
- **Class B:** gated at 0 ulp.
- **The row loop:** it keeps signed zeros.
- **The validators:** inlined.

P7's 2.1 candidates are in the roadmap: the log forms near a zero result, the Ebbinghaus exp, the decision sums, the
weighting function's EPSILON shortcut, and IRT information's tails.

## 6. M3, cognition and memory

### 6a. Part 1: cognition (2026-12-02)

**What ports.** `src/cognition.cyr` holds 1.1.0's two structs, each with its `Default`, methods and JSON codec:
- `BdhWorkingMemory`: two usize words and an f32, 20 bytes;
- `BdhDualProcess`: two f64s.

The Defaults' values are generated into `src/cognition_data.cyr` (`emit/datafile.py` now reads `impl Default` blocks
too), and `Bdh<Type>_default(out)` writes them.

It also holds five functions:
- `cognitive_load`, over n 16-byte (intrinsic, extraneous) records;
- `attention_bottleneck`, which writes min(capacity, n) indices into the caller's `(out, cap)` (ADR 0002 row 5);
- `nback_accuracy`, `complex_span_capacity` and `updating_cost`.

Details the rows pin:
- `total_capacity`'s `usize::saturating_add`;
- `available_capacity`'s `math::clamp01` of the f32 load widened exactly, so NaN is idle;
- `speed_ratio`'s +∞ for a zero System 1 (−0 too);
- `capacity / n` at 1 and a ulp either side, through `.min(1.0)`;
- attention_bottleneck's stable descending order, ties and ±0 in index order.

Two rules are recorded:
- **ADR 0002 row 8:** the three fallible functions with a usize (attention_bottleneck's capacity, nback_accuracy's n,
  updating_cost's n_updates) refuse one at or past 2⁶³.
- **ADR 0002 row 20 (new):** an infallible method given a null struct returns its neutral value, 0 for a count and NaN
  for an f64.

**The sort.** Lists of up to 32 saliences sort in the frame by a stable insertion sort; longer ones use a bottom-up
merge sort (probe P3's) in a work-table pool claim. The golden lists run from empty to 30 items and, for the merge path,
100 to 200 items with many ties. Each path has its own stability tamper below.

**Golden rows**, `cognition.tsv`, 15,022 in all:

| Function | Class | Rows | Ok | InvalidParameter | ComputationError |
|---|---|---|---|---|---|
| `WorkingMemory::total_capacity` | A | 2,015 | 2,015 | — | — |
| `WorkingMemory::available_capacity` | B | 2,015 | 2,015 | — | — |
| `WorkingMemory::default`, `DualProcess::default` | A | 1 + 1 | 2 | — | — |
| `DualProcess::speed_ratio` | B | 558 | 558 | — | — |
| `cognitive_load` | B | 659 | 446 | 187 | 26 |
| `attention_bottleneck` | A | 370 | 358 | 12 | — |
| `nback_accuracy` | C | 3,003 | 1,160 | 1,843 | — |
| `complex_span_capacity` | B | 4,411 | 1,667 | 2,744 | — |
| `updating_cost` | B | 848 | 527 | 302 | 19 |
| `WorkingMemory::to_json` / `from_json` | A | 138 / 448 | 138 texts, 201 read | 247 `Deserialize` | — |
| `DualProcess::to_json` / `from_json` | A | 133 / 422 | 133 texts, 225 read | 197 `Deserialize` | — |

The struct rows generator now has usize and f32 fields:
- a usize reads only a JSON integer in [0, 2⁶⁴);
- an f32 is written with f32's shortest digits and read with one rounding to f32;
- a usize field's edges are 0, 2⁶⁴ − 1 and 2⁵³ + 1;
- an f32 field's edges are f32's largest value and a decimal past it but below the overflow threshold, half the
  smallest subnormal (a tie, to 0) and a value just past it, and the 16777217 midpoint nudged either way.

**Two models.** Model 2 was written by a separate agent from the Rust source alone. It reads the structs, their serde
derives and the Defaults' literals with its own lexer, each literal rounded to its field's type. It places each
attention_bottleneck index by counting, not sorting: the number of strictly greater saliences, plus the equal ones (±0
included) at lower indices. It agrees on every row. Its tamper tests each failed exactly the planted row:
- two equal-salience indices swapped, and a −0/+0 tie swapped;
- a total that wraps;
- an f32 written with f64 digits;
- flipped bits;
- both from_json verdicts;
- a row-8 note dropped.

It found two gaps in model 1's grid, now filled:
- no `cognitive_load` row refused a pair after the total had already overflowed. 1.1.0 checks finiteness only at the
  end, so InvalidParameter wins, and 3 rows now pin that;
- the struct documents had no f32 rounding edges, now the f32 kind's edge list above.

224 rows fall under ADR 0002 row 8 and 18 under row 16, so the corpus's accepted count grows from 458 to 700. The
harness now counts row 16's acceptances quietly too, on their functions' lines.

**Tamper tests on the port** (each restored):

| Change | Rows that fail |
|---|---|
| the merge sort taking the right run on equal keys (unstable) | 204 |
| the insertion sort moving an index past an equal key (unstable) | 184 |
| `total_capacity`'s saturating add written as a wrapping add | 490 (300 total, 190 available capacity) |

**Harness:** `10 modules, 0 failing | rows: 126013 ok, 0 failed, 0 measured, 0 pending, 700 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (149 s); execution coverage 63 of 63 public
functions. A first attempt had two runs of the script overlapping (a launch that didn't detach as meant). Both wrote
`build/`, and one run's `cr_verify.py` failed. Run alone, every step was clean: never two runs at once (§5 step 8).

**Tests:**
- `tests/cognition.tcyr` has 62 checks:
  - all 27 of cognition.rs's tests, on struct literals and methods as a consumer writes them;
  - the slices', buffers' and counts' checks;
  - the stable order with ties and both zeros;
  - a null struct;
  - the JSON edges: a usize refuses `1.0`, and `0.1` is read once into an f32 and written back as `0.1`.
- The ledger carries 147 of 422 tests, and surface parity maps 94 items in 8 modules.
- `tests/bodh.fcyr` reads 13 kinds: 39,000 documents a pass, 2,233 accepted and round-tripped.

**Bench** (`tests/cognition.bcyr`, x86_64):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `cognitive_load` (four tasks) | 11.63 ns | 58 ns | 5.0× |
| `attention_bottleneck` (eight saliences, capacity 3) | 42.15 ns | 130 ns | 3.1× |
| `nback_accuracy(3, 4, 0.4)` | 7.30 ns | 75 ns | 10.3× |

attention_bottleneck first ran at 259 ns with the merge sort in a pool claim. A frame table saved 31 ns, and the
insertion sort for short lists brought it to 130 ns, with the same rows passing.

**P7** (`p7_closed_forms.py cognition`, a study's range): `available_capacity` exact (0 ulp, a small integer times an
exact 1 − f32), `speed_ratio` 0.5 ulp, `complex_span_capacity` 1.28 ulp, `updating_cost` 1.49 ulp, `cognitive_load`
2.51 ulp (its sum of positive terms), `nback_accuracy` 3.46 ulp. None is a 2.1 candidate.

### 6b. Part 2: memory (2026-12-02)

**What ports.** `src/memory.cyr` holds 1.1.0's ten functions:
- ACT-R's base-level activation, spreading activation, retrieval probability and latency, and partial matching;
- the free `encoding_strength`;
- the generation, testing and encoding-specificity effects.

It also holds:
- `BdhChunkHistory`, a borrowed `(ages, n)` view (ADR 0002 row 7). Its JSON reader fills a caller buffer and refuses
  with BufferTooSmall only after the document has read, so a document serde_json refuses is refused whatever its
  length.
- `ProcessingLevel` and its table, generated into `src/memory_data.cyr` as `bdh_processing_level_encoding_strength`,
  beside the free `bdh_encoding_strength` (row 15).

Details the rows pin:
- base_level_activation's direct sum from +0, the `sum.is_finite() && sum >= f64::MIN_POSITIVE` test, and the private
  log-sum-exp fallback: `.fold(f64::NEG_INFINITY, f64::max)`, the `.sum()` from −0, and `finite_result` only there;
- partial_matching's closed similarity range [−1, 0], with −0 inside it;
- the clamps;
- no `finite_result` on partial_matching or testing_effect.

ADR 0002 gains row 21 (a bool is a word: 0 false, anything else true), and row 17 now says that a fallible function
taking an enum member refuses a non-member.

**Golden rows**, `memory.tsv`, 21,192 in all:

| Function | Class | Rows | Ok | InvalidParameter | ComputationError |
|---|---|---|---|---|---|
| `base_level_activation` | C | 701 | 497 | 199 | 5 |
| `spreading_activation` | B | 637 | 484 | 99 | 54 |
| `retrieval_probability` | C | 4,527 | 1,783 | 2,744 | — |
| `retrieval_latency` | C | 4,518 | 1,124 | 3,317 | 77 |
| `partial_matching` | B | 536 | 374 | 162 | — |
| `ProcessingLevel::encoding_strength` | A | 3 | 3 | — | — |
| `encoding_strength` | B | 1,074 | 813 | 261 | — |
| `generation_effect` | B | 816 | 642 | 174 | — |
| `testing_effect` | B | 3,390 | 2,005 | 1,385 | — |
| `encoding_specificity` | C | 4,401 | 1,657 | 2,744 | — |
| `ChunkHistory::to_json` / `from_json` | A | 101 / 415 | 101 texts, 231 read | 184 `Deserialize` | — |
| `ProcessingLevel::to_json` / `from_json` | A | 3 / 70 | 3 texts, 16 read | 54 `Deserialize` | — |

The branch points: base_level_activation's direct sum exactly at MIN_POSITIVE (one age of 2¹⁰²², and two of 2¹⁰²³,
where the two paths differ by an ulp), a ulp below, and at overflow (subnormal ages, two terms of 2¹⁰²³), each taking
the fallback. The struct rows generator gains a `Vec<f64>` field kind.

**Two models.** Model 2 was written by a separate agent from the Rust source alone. With its own lexer it reads:
- the guard, its constant checked to be 2⁻¹⁰²²;
- the fold's `(f64::NEG_INFINITY, f64::max)`, the `.sum()`, and the similarity range;
- the table.

It agrees on every row, and found no gap in model 1's grid. Its tamper tests each failed exactly the planted row:
- flipped bits on both of base_level_activation's paths, the fallback reached both from below and from +∞;
- a −0 partial-matching sum;
- a table literal;
- a ChunkHistory element;
- `5` written for `5.0`.

It notes three things about 1.1.0:
- the fallback's ComputationError needs an infinite m (decay · |ln t| past MAX), since a finite m keeps the scaled sum
  in [1, n];
- spreading_activation can never return −0;
- the ages are documented as positive but not checked on read, as ADR 0004 says.

**Tamper tests on the port** (restored): base_level_activation's `sum >= MIN_POSITIVE` written `>` fails 1 row, the
two-age history where the paths differ.

**Harness:** `11 modules, 0 failing | rows: 147196 ok, 0 failed, 0 measured, 0 pending, 709 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (173 s); execution coverage 77 of 77 public
functions.

**Tests:**
- `tests/memory.tcyr` has 53 checks:
  - all 33 of memory.rs's tests;
  - the views' and slices' checks;
  - a level that is no member;
  - a bool word of 7;
  - ChunkHistory's buffer: too small, a refused element winning over the length, the empty sequence form.
- The ledger carries 180 of 422 tests, and surface parity maps 116 items in 9 modules.
- `tests/bodh.fcyr` reads 15 kinds: 45,000 documents a pass, 2,360 accepted and round-tripped.

**Bench** (`tests/memory.bcyr`, x86_64, beside other projects' builds):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `base_level_activation` (five ages, d = 0.5) | 76.35 ns | 853 ns | 11.2× |
| `retrieval_probability(1.5, 0, 0.4)` | 7.57 ns | 76 ns | 10.0× |
| `encoding_strength(Semantic, 1.5, 0.8)` | 2.24 ns | 28 ns | 12.5× |
| `spreading_activation` (three sources) | 9.51 ns | 37 ns | 3.9× |
| `retrieval_latency(0.5, 1, 1)` | 6.67 ns | 77 ns | 11.5× |

base_level_activation is five correctly rounded `pow(t, −0.5)` calls and one `ln`: the primitives' cost.

**P7** (`p7_closed_forms.py memory`, a study's range):

| Function | Max |
|---|---|
| `encoding_specificity` | 1.34 ulp |
| `retrieval_latency` | 2.76 ulp |
| `retrieval_probability` | 16.2 ulp |
| `spreading_activation` | 2,010 ulp |
| `base_level_activation` | 3.0·10⁴ ulp |

- **retrieval_probability** carries its exponent's rounding through exp, as irt's logistic does.
- **spreading_activation** cancels when a negative base level meets a positive spread.
- **base_level_activation** takes ln of a rounded sum, which loses relative accuracy where the sum is near 1 (B near 0);
  its absolute error stays near an ulp of the sum.

The last three are 2.1 candidates in the roadmap.

### 6c. Part 3: attention (2026-12-02)

**What ports.** `src/attention.cyr` holds 1.1.0's seven functions:
- Posner cueing and its orienting effect, and inhibition of return;
- Feature Integration Theory's visual search time and the search slope;
- the attentional blink;
- Broadbent's capacity throughput.

CueValidity and SearchType, with their names, are generated into `src/attention_data.cyr`; their JSON codecs are the
shared enum helpers.

Details the rows pin:
- the Posner effect: `-benefit` for a valid cue, so a zero benefit adds −0; the RT's `<= 0.0` refusal after the
  validators, and `finite_result` after it;
- inhibition of return's `1.0 / (1.0 + exp(−((soa − crossover) / scale)))`, then `benefit · (1 − 2σ)`, with no
  `finite_result`;
- visual search's slope doubled on target-absent trials before the multiplication, and a feature search's `Ok(base_rt)`
  after the set-size check;
- the search slope's sizes converted to f64 before their difference, so 2⁵³ and 2⁵³ + 1 give 0 / 0 or x / 0 and a
  ComputationError;
- the blink's lag-1 sparing (the baseline itself, −0 included), its square as the product (ADR 0002 row 11's
  correctly rounded pow(·, 2) is that product), and `accuracy.max(0.0)`, which turns −0 into +0;
- capacity throughput's `(capacity / demand).min(1.0)`.

Three ADR 0002 rows apply, none new: row 8 (visual_search_rt's set_size, search_slope's sizes and the blink's lag at or
past 2⁶³ are refused before any work), row 17 (a validity or search type that is no member) and row 21
(target_present is a word). Rows 17 and 21 name the new functions.

**Golden rows**, `attention.tsv`, 26,075 in all:

| Function | Class | Rows | Ok | InvalidParameter | ComputationError | Row 8 |
|---|---|---|---|---|---|---|
| `posner_cueing_rt` | B | 12,731 | 2,450 | 10,266 | 15 | — |
| `orienting_effect` | B | 558 | 558 | — | — | — |
| `inhibition_of_return` | C | 5,059 | 2,076 | 2,983 | — | — |
| `visual_search_rt` | B | 3,767 | 1,383 | 2,339 | 45 | 62 |
| `search_slope` | B | 874 | 746 | 113 | 15 | 77 |
| `attentional_blink` | C | 2,297 | 967 | 1,330 | — | 13 |
| `capacity_throughput` | B | 661 | 469 | 192 | — | — |
| `CueValidity::to_json` / `from_json` | A | 3 / 70 | 3 texts, 16 read | 54 `Deserialize` | — | — |
| `SearchType::to_json` / `from_json` | A | 2 / 53 | 2 texts, 11 read | 42 `Deserialize` | — | — |

The branch points, each ±1 ulp:
- Posner's RT at 0 (a benefit equal to base_rt, from 2⁻¹⁰⁷⁴ to MAX) and at overflow (MAX + 2⁹⁷⁰, half an ulp of MAX,
  which ties up to +∞);
- the search time's overflow, with and without the doubled slope;
- the slope's colliding sizes;
- exp's overflow, last subnormal, underflow and the saturation of 1 + eˣ in IOR, and the same points of the blink's
  Gaussian at √(2x);
- the square's overflow;
- the blink's floor at 0, a ulp either side, with −0 and +0 baselines;
- the throughput's min at exactly 1.

Of the 152 rows under row 8's note, 134 diverge (the port refuses where 1.1.0 computes) and are accepted; in the other
18, 1.1.0 refuses too.

**Two models.** Model 2 was written by a separate agent from the Rust source alone. With the token scanner it reads:
- the pub fns, the two enums and their variants, and that attention.rs has no struct;
- each fn's signature, from which it derives the row's shape;
- the validator calls that open each body, in order, and every statement it transcribes, each once and in source
  order.

Its arithmetic is exact rationals rounded once per operation, with MPFR for exp and pow(·, 2). It agrees on every row
and requires 64 branch points and check-order cases, all reached: among them each fn's outcomes, a row-8 row at every
usize argument, IOR's ±0 crossover by the benefit's sign, sizes that collide as f64s (0 / 0 included), and the blink's
−0 turned into +0. It found no gap that changes a result, and named three cases the grid lacked, each giving the same
error as its neighbour; model 1's grid now holds them (17 rows):
- a non-finite rt with equal sizes in search_slope;
- a set size at or past 2⁶³ where 1.1.0's conjunction search overflows (row 8 over a ComputationError);
- a lag at or past 2⁶³ with a baseline past 1.

Its 19 tamper tests on copies of the corpus each fail: a flipped bit in five functions' rows, swapped error variants,
flipped signed zeros, a row-8 note dropped and one added, a class changed, the enums' texts and readings, an Ok row
made an error, an unknown fn, and four deletions (each a coverage fail). On a tampered copy of attention.rs its source
reading catches a swapped validator order, `-0.5` written `-0.25`, the `lag == 0` check changed, and search_slope's
parameters reordered.

**Tamper tests on the port** (each restored). Eight of nine changes fail rows:

| Change | Rows failed |
|---|---|
| Posner's `rt <= 0.0` written `<` | 81 |
| IOR's `1 − 2σ` written `(1 − σ) − σ` | 65 |
| visual search's doubled slope added twice instead | 11 |
| the slope's sizes subtracted as integers, then converted | 287 |
| the slope without `finite_result` | 9 |
| the blink's `max(acc, 0.0)` operands swapped | 4 (each a −0) |
| the blink's `(lag − c) / s` written `lag / s − c / s` | 39 |
| the blink without lag-1 sparing | 94 |

The ninth, throughput's `min(q, 1.0)` written as a compare, is an equivalent rewrite: q = capacity / demand of two
positive finite numbers is never NaN, so no row can tell them apart.

**Harness:** `12 modules, 0 failing | rows: 173137 ok, 0 failed, 0 measured, 0 pending, 843 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (384 s, under a load average of 20); execution coverage 90 of 90 public
functions.

**Tests:**
- `tests/attention.tcyr` has 57 checks:
  - all 26 of attention.rs's tests;
  - a validity and a search type that are no member, and a to_json refusal that writes nothing;
  - usize words past 2⁶³ for each of the four usize parameters;
  - a bool word of 7;
  - the signed zeros: a zero benefit, the crossover with a negative benefit (−0), lag-1 sparing of −0, and the floor
    turning −0 into +0;
  - the enums' map and string forms, a wrong case, a negative length.
- The ledger carries 206 of 422 tests, and surface parity maps 135 items in 10 modules.
- `tests/bodh.fcyr` reads 17 kinds: 51,000 documents a pass, 2,378 accepted and round-tripped.

**Bench** (`tests/attention.bcyr`, x86_64):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `posner_cueing_rt(300, Valid, 30, 50)` | 3.26 ns | 22 ns | 6.7× |
| `visual_search_rt(Conjunction, 20, 400, 25, true)` | 3.49 ns | 24 ns | 6.9× |
| `attentional_blink(3, 0.95, 0.4, 3, 1.5)` | 7.02 ns | 38 ns | 5.4× |

The first two call no primitive; the blink is one correctly rounded exp.

**P7** (`p7_closed_forms.py attention`: a study's range, the golden rows, and two sweeps near a zero result):

| Function | A study's range | Golden rows | Near zero |
|---|---|---|---|
| `posner_cueing_rt`, `orienting_effect`, `capacity_throughput` | 0.5 ulp (one rounding) | 0.5 ulp | — |
| `visual_search_rt` | 1 ulp | — | — |
| `search_slope` | 1.33 ulp | 1.45 ulp | — |
| `attentional_blink` | 2.02 ulp | 1.88 ulp | 1.6·10¹⁴ ulp |
| `inhibition_of_return` | 4.05·10⁴ ulp | 8.5·10¹⁵ ulp | 1.2·10¹⁵ ulp |

- **inhibition_of_return** cancels in `1 − 2σ` where σ nears ½: at the crossover every bit of σ's rounding is left in
  a result near 0. `1 − 2 / (1 + e^(−y))` is `−tanh(y / 2)`, so `−benefit · tanh(y / 2)` on a correctly rounded tanh
  removes it: a 2.1 candidate.
- **attentional_blink** near its floor subtracts the rounded `depth · curve` from a baseline of nearly the same size.
  The function is ill-conditioned there in its inputs; an FMA would remove the product's rounding but not exp's. It
  is recorded, not proposed.

### 6d. M3 complete (2026-12-02)

| Module | Golden rows | Rust tests carried | Twins (Cyrius ÷ Rust) |
|---|---|---|---|
| cognition | 15,022 | 27 / 27 | 3 (3.1–10.3×) |
| memory | 21,192 | 33 / 33 | 5 (3.9–12.5×) |
| attention | 26,075 | 26 / 26 | 3 (5.4–6.9×) |

The corpus is 173,137 rows ok and 843 accepted (ADR 0002 rows 8 and 16) on ELF, `--bounds`, PE and aarch64. The ledger
carries 206 of 422 Rust tests and surface parity maps 135 items in 10 modules.

What M3 changed for every later milestone:
- **Structs:** the struct rows generator takes usize, f32 and Vec<f64> fields, and each `impl Default` is generated
  (`_BDH_<S>_DEFAULT_<FIELD>`, written by `Bdh<S>_default(out)`).
- **Shapes:** a stable sort in the frame or a pool claim into `(out, cap)`, and a borrowed view whose JSON reader fills
  a caller buffer.
- **Divergences:** ADR 0002 rows 20 (an infallible method's null struct gives its neutral value) and 21 (a bool is a
  word); row 17 extended to fallible functions.
- **Model 2:** each part's was again written by a separate agent from the Rust source alone. Across 62,289 rows in
  three modules it found no misreading by model 1; the cases it found missing (two in cognition, three in attention)
  are now in the grids.
- **The harness:** row 8's and row 16's accepted rows are counted quietly.

P7's 2.1 candidates from M3 are in the roadmap: memory's base level, spread and retrieval exponent, and inhibition of
return at its crossover.

## 7. M4, inference and measurement

### 7a. Part 1: bayesian (2026-12-02)

**What ports.** `src/bayesian.cyr` holds 1.1.0's eight functions:
- Bayes' theorem, the likelihood ratio, posterior odds and the two odds conversions;
- base-rate neglect (a prior shrunk toward ½) and Edwards' conservatism (the update scaled in log-odds);
- sequential updating through an evidence list, a `(ptr, n)` view of 16-byte pairs (ADR 0002 row 18).

1.1.0's private helpers keep their names under `_bdh_bayesian_` (`logit`, `logistic`, `llr` for
`log_likelihood_ratio`, `seq_log_odds` for `sequential_update_log_odds`), so the two Rust tests that call them call
them. Its private `validate_probability` is `_bdh_validate_unit`, the same check and variant. bayesian.rs has no enum,
struct or serde type, so there is no generated file and no codec.

Details the rows pin:
- P(E) as `lh·p + lhc·(1 − p)` in that order and its `<= 0.0` refusal with no epsilon, so 1e-18 likelihoods are
  taken while two subnormal terms that round to 0 are refused;
- likelihood_ratio's `(0, 1]` test on the complement and no `finite_result` (a complement of 2⁻¹⁰⁷⁴ gives +∞);
- odds_to_probability's NaN for negative or NaN odds, 1 for +∞, and −0 for −0;
- conservatism's order: the likelihoods' impossibility is refused before the `c == 0` shortcut, which −0 also takes;
  then `logit(p) + c · llr`, ∞ − ∞ refused;
- log_likelihood_ratio's switch from `ln(ratio)` to `ln(lh) − ln(lhc)` when the ratio is not normal;
- sequential_update's odds loop while `ratio.is_normal() && odds.is_normal()`, and the log-odds path that starts again
  from the first item, so an impossible pair that ends the fast path is refused as ComputationError before a later
  invalid pair is reached.

No ADR 0002 row is new; row 18 names sequential_update.

**Golden rows**, `bayesian.tsv`, 31,671 in all:

| Function | Class | Rows | Ok | InvalidParameter | ComputationError |
|---|---|---|---|---|---|
| `bayes_posterior` | B | 6,242 | 1,987 | 4,106 | 149 |
| `likelihood_ratio` | B | 966 | 580 | 386 | — |
| `posterior_odds` | B | 671 | 423 | 235 | 13 |
| `odds_to_probability` | B | 435 | 435 (bare f64) | — | — |
| `probability_to_odds` | B | 430 | 419 | 11 | — |
| `base_rate_neglect` | B | 10,405 | 2,103 | 7,942 | 360 |
| `conservative_updating` | C | 10,602 | 2,654 | 7,599 | 349 |
| `sequential_update` | C | 1,920 | 1,001 | 823 | 96 |

The branch points, each ±1 ulp:
- P(E) at 0 by zero terms and by subnormal products rounding to 0;
- the likelihood ratio at MIN_POSITIVE and at MAX for three complements;
- the running odds at MIN_POSITIVE (two ratios of 2⁻⁵¹¹) and at MAX (two of 2⁵¹²), each then brought back;
- priors from 2⁻¹⁰⁷⁴ to 1 − 2⁻⁵³, whose logit lands on exp's branch points in the logistic;
- posterior odds at overflow;
- odds_to_probability where 1 + odds rounds (2⁵², 2⁵³).

The evidence chains include 1.1.0's own no-saturation lists (up to 800 pairs) and chains of up to 1,800 pairs that
pass the odds' overflow and come back.

**Two models.** Model 2 was written by a separate agent from the Rust source alone. With the token scanner it compares
every fn of bayesian.rs, the private helpers included, token for token with its own transcription (strings blanked, so
only the error messages may differ), checks the `use` lines and that the file has no struct, enum, impl or const, and
reads base_rate_neglect's `0.5` from the source. Its arithmetic is exact rationals rounded once per operation, with
`is_normal` and `is_nan` on the bit patterns and MPFR for ln and exp. It agrees on every row and requires 129 branch
points and check-order cases, all reached: among them the running odds landing exactly on MIN_POSITIVE (once by an
exact product, once by a round-half-even tie) and on MAX, and every refusal order in the chains. It named three cases
the grid lacked, now in it (4 rows):
- the running odds becoming the largest subnormal from two normal ratios, which takes the log path;
- the running odds exactly MAX, where the fast path completes;
- an invalid pair before an impossible one, InvalidParameter on either path.

Its tamper tests on copies of the corpus each fail: a flipped output bit on both of sequential_update's paths, in
conservative_updating and in bayes_posterior; both error variants swapped; both signs of zero flipped; a NaN's sign; an
ADR note added; a class changed; and the MIN_POSITIVE tie's rows removed (a coverage fail). On copies of bayesian.rs
its source reading catches base_rate_neglect's `0.5` changed, P(E)'s terms reordered, and the `c == 0` shortcut moved
before the llr call.

**Tamper tests on the port** (each restored). Nine of ten changes fail rows:

| Change | Rows failed |
|---|---|
| P(E)'s `<= 0.0` written `<` | 509 (bayes_posterior 149, base_rate_neglect 360) |
| P(E) regrouped as `lh·p + lhc − lhc·p` | 640 |
| log_likelihood_ratio's normal test widened to finite and non-zero | 14 |
| conservatism without the `c == 0` shortcut | 482 |
| the odds loop testing only the odds, not the ratio | 4 |
| the odds loop's result written `1 / (1 + 1/O)` | 170 |
| the log path without its NaN check | 53 |
| odds_to_probability's `odds < 0.0` written `<=` | 2 |
| probability_to_odds taking p = 1 | 1 |

The tenth, base-rate neglect's `(1 − w) · 0.5` written `0.5 − w · 0.5`, is an equivalent rewrite: halving is exact
here, so both are one rounding of ½ − w/2.

**Harness:** `13 modules, 0 failing | rows: 204808 ok, 0 failed, 0 measured, 0 pending, 843 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (248 s); execution coverage 98 of 98 public
functions.

**Tests:**
- `tests/bayesian.tcyr` has 59 checks:
  - all 29 of bayesian.rs's tests, two of them on the private helpers;
  - the evidence list's null pointer and negative count, checked before the prior;
  - −0 odds and probabilities, c = −0's shortcut, impossible evidence refused with c = 0, a +∞ likelihood ratio, and
    odds of MAX.
- The ledger carries 235 of 422 tests, and surface parity maps 143 items in 11 modules.

**Bench** (`tests/bayesian.bcyr`, x86_64, at a load average of 5; under 18 the same twins took about twice as long):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `bayes_posterior(0.01, 0.99, 0.05)` | 6.19 ns | 18 ns | 2.9× |
| `sequential_update(0.5, three pairs)` | 23.46 ns | 64 ns | 2.7× |
| `conservative_updating(0.3, 0.8, 0.2, 0.5)` | 27.84 ns | 235 ns | 8.4× |

conservative_updating is two correctly rounded `ln` and one `exp`.

**P7** (`p7_closed_forms.py bayesian`):

| Function | A study's range | Near a zero result |
|---|---|---|
| `probability_to_odds` | 0.5 ulp | — |
| `odds_to_probability` | 1.44 ulp | — |
| `base_rate_neglect` | 2.54 ulp | — |
| `bayes_posterior` | 2.66 ulp | — |
| `conservative_updating` | 5.25 ulp | 823 ulp (a prior of 10⁻²⁶⁶) |
| `sequential_update` (1–20 pairs) | 7.79 ulp | 164 ulp (1.1.0's there-and-back chains) |

- **The log-odds route** carries the log-odds' rounding times their magnitude into the logistic. conservative_updating
  always takes it, and sequential_update once the odds leave the normal range. The odds form keeps the relative
  precision: a 2.1 candidate in the roadmap.
- **The golden rows' maxima** (up to 10¹⁵ ulp) are all at subnormal likelihoods or priors, where a product underflows
  before the division.

### 7b. Part 2: perception (2026-12-02)

**What ports.** `src/perception.cyr` holds:
- `BdhSignalDetection` (two f64s) with `BdhSignalDetection_new(out, h, f)`, which fills the caller's `out` and returns
  a code (ADR 0002 row 2), and its JSON codec (a document skips `new`'s check, as 1.1.0's public fields do);
- `bdh_d_prime` and `bdh_criterion_c`, `new`'s checks then 1.1.0's private probit, `_bdh_perception_probit`.

`src/perception_data.cyr` holds GestaltPrinciple (7 members), its names and its `relative_strength` table, generated
from the source, with the enum's JSON codec. The probit's 48 AS241 coefficients were generated into
`src/constants.cyr` at M0 (`_BDH_PERCEPTION_PROBIT_<A–F>_<k>`).

The probit is Wichura's AS241 in 1.1.0's order: the central rational function in `0.180625 − q²` for `|p − ½| ≤
0.425`, else `r = √(−ln(tail))` of the nearer tail, split at `r ≤ 5`. Each of its six Horner folds is written out in
place, eight statements folding from 0 as `acc * x + c`, two roundings a step. Measured in alternation at a load
average of 5, d′(0.9, 0.1) took 155 ns with a 9-argument Horner helper, 134 ns with one function a table and 123 ns in
place. As single expressions the folds were too long for `#inline` (32 tokens) and for the formatter.

Details the rows pin: `new`'s order (both rates finite, hit rate first, then each in (0, 1), −0 refused); the splits
from both sides; 1 − p exact above ½; the far tails to 2⁻¹⁰⁷⁴ (z ≈ −38.5) and 1 − 2⁻⁵³; c's `-0.5 * (zh + zf)`.

No ADR 0002 row is new; row 2 already names `SignalDetection::new`.

**Golden rows**, `perception.tsv`, 9,686 in all:

| Function | Class | Rows | Ok | InvalidParameter |
|---|---|---|---|---|
| `SignalDetection::new` | A | 725 | 356 | 369 |
| `d_prime` | C | 4,125 | 3,756 | 369 |
| `criterion_c` | C | 4,125 | 3,756 | 369 |
| `GestaltPrinciple::relative_strength` | A | 7 | 7 | — |
| `SignalDetection::to_json` / `from_json` | A | 137 / 422 | 137 texts, 239 read | 183 `Deserialize` (9 under row 16) |
| `GestaltPrinciple::to_json` / `from_json` | A | 7 / 138 | 7 texts, 36 read | 102 `Deserialize` |

The probit's sweep, each point as `d′(p, ½)` (which is z(p) bit for bit) and `d′(½, p)`:
- `|p − ½| = 0.425` from both sides, four ulps either way of 0.925 and 0.075 and of `0.5 ± 0.425`;
- the tail split `r = 5` below ½ (64 ulps either way of e⁻²⁵) and above ½ (the 2⁻⁵³ spacing of 1 − p around it);
- powers of two from 2⁻² to 2⁻¹⁰⁷⁴, 10⁻¹ to 10⁻³²³, and 1 − 2⁻ᵏ up to 1 − 2⁻⁵³;
- 1.1.0's 999-point symmetry sweep, and symmetric pairs (p, 1 − p).

**Tamper tests on the port** (each restored). All eight changes fail rows:

| Change | Rows failed (d′ + c) |
|---|---|
| the central split `<= 0.425` written `<` | 12 |
| the tail split `r <= 5.0` written `<` | 364 |
| the central `q · A / B` written `q · (A / B)` | 1,455 |
| `0.180625 − q²` written `(0.425 − |q|)(0.425 + |q|)` | 1,985 |
| d′ written `−(zf − zh)` (the sign of a zero) | 16 |
| c written `0 − (zh + zf)/2` (the sign of a zero) | 118 |
| one coefficient (A₇ read as A₆) | 4,479 |
| the far tail's `r − 5` off by an ulp | 464 |

**Two models.** Model 2 was written by a separate agent from the Rust source alone. With the token scanner it compares
`new`, `d_prime`, `criterion_c` and `probit` (with its inner `horner`) token for token with its own transcription,
checks the `use` lines, that the file has one struct, one enum, two `impl`s and the six coefficient consts, and reads
the 48 coefficients and the probit's other literals from the source, each rounded once from its exact decimal. Its
arithmetic is exact rationals rounded once per operation, the Horner step rounding the product then the sum, with
MPFR for ln and its own bracketed sqrt. It agrees on every row and requires 119 branch points and check-order cases,
all reached. Among them, found by bisecting on the probit's own tests, the closest inputs either side of each split:
- |q| = 0.425: below ½, 0.075 is central (|q| exactly 0.425) and 0.07499999999999998 is in the tail; above ½,
  0.9249999999999999 is central and 0.925 in the tail;
- r = 5: below ½, 1.3887943864963948e-11 gives r exactly 5.0 and the next tail down is past it; above ½,
  0.999999999986112 and 0.9999999999861121.

It found no gap. It notes that the probit never returns −0, so d′ is never −0, and c = 0 is always −0. Its 14 tamper
tests on copies of the corpus each fail at the right line (a flipped bit in each probit region, both zero signs, an
error variant, new's fields, a table value, both row-16 note errors, a JSON key, a class), and on copies of
perception.rs it catches a coefficient moved by an ulp (and, as it should, not a digit change below half an ulp) and
the tail split's `<=` written `<`.

**Harness:** `14 modules, 0 failing | rows: 214485 ok, 0 failed, 0 measured, 0 pending, 852 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (231 s); execution coverage 106 of 106 public
functions.

**Tests:**
- `tests/perception.tcyr` has 37 checks:
  - all 13 of perception.rs's tests, the symmetry sweep on the private probit;
  - `new` through `out`: a refusal leaves `out` as it was, −0 refused, a null out, 2⁻¹⁰⁷⁴ taken (z ≈ −38.5);
  - a principle that is no member (NaN, a to_json refusal that writes nothing), the enum's map form, the struct's
    sequence form, a document that skips `new`'s check, a missing field.
- The ledger carries 248 of 422 tests, and surface parity maps 159 items in 12 modules.
- `tests/bodh.fcyr` reads 19 kinds: 57,000 documents a pass, 2,430 accepted and round-tripped.

**Bench** (`tests/perception.bcyr`, x86_64, at a load average of 5):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `d_prime(0.9, 0.1)` | 14.68 ns | 123 ns | 8.4× |
| `criterion_c(0.9, 0.1)` | 17.73 ns | 127 ns | 7.2× |

Both rates fall in the probit's central region: four degree-7 folds and two divisions, no ln.

**P7** (`p7_closed_forms.py perception`; the truth Φ⁻¹ at 256 bits by Newton's method on MPFR's erfc):

| Function | A study's range | The golden sweep |
|---|---|---|
| the probit, as `d′(p, ½)` | — | 5.84 ulp (1,494 points) |
| `d_prime` | 3.77 ulp | — |
| `criterion_c` | 3,090 ulp where h ≈ 1 − f | — |

- **The probit** is M0's measurement again (`port-parity.md` §3, P7: 5.9 ulp), already a 2.1 candidate.
- **d′ and c near 0** subtract two probits of nearly equal size, so they are ill-conditioned in the rates themselves;
  their absolute error stays at the probit's few ulps. Recorded, not proposed.

### 7c. Part 3: psychometrics (2026-12-03)

**What ports.** `src/psychometrics.cyr` holds 1.1.0's seven functions and two structs:
- `bdh_cronbachs_alpha(items, k, n)` and `bdh_split_half_reliability(items, k, n)` on the item matrix, a flat
  row-major f32 array of k items × n respondents (ADR 0002 row 6). The shape is checked first, as row 18's slices: a
  negative k or n, a null matrix with cells, or k·n·4 bytes past 2⁶³ − 1 is `InvalidParameter`. Then come 1.1.0's own
  checks, in its order, among them the scale-aware zero-variance test `var ≤ (4·ε·max|x|)²`. Alpha applies it to the
  totals' sample variance, split-half to each half's bare sum of squares, as 1.1.0 does;
- `bdh_likert_midpoint(lo, hi)`, exact; a word outside u32's range gives NaN (ADR 0002 row 22, new);
- `bdh_score_dimension(items, n, reverse_keyed, nr, max_score: f32)`: two slices checked first (row 18), then 1.1.0's
  checks. The reverse key `max_score + 1 − score` is two binary32 roundings in f32 locals, so it can overflow to ±∞,
  which 1.1.0 returns as is. `max_score` is the library's first f32 parameter: the caller passes an f32;
- `bdh_raw_to_t_score`, and `bdh_profile_distance` / `bdh_profile_similarity` on two `BdhBigFiveProfile` pointers (a
  null one gives NaN, row 20 extended to struct parameters);
- `BdhItemResponse` (two f32s, 8 bytes) and `BdhBigFiveProfile` (five f64s), each with JSON both ways.

`src/psychometrics_data.cyr` holds BigFiveDimension (5 members) and its names, generated, with the enum's JSON codec.

**Scratch.** The per-respondent totals (n f64s) and halves (2n) stay in the function's frame up to 1 KB, which covers
128 and 64 respondents, and come from the work-table pool past that. The golden rows cross both cut-overs, with 128,
129, 200, 300 and 1,000 respondents.

**Golden rows**, `psychometrics.tsv`, 11,025 in all, every one class B or A:

| Function | Class | Rows | Ok | Refused |
|---|---|---|---|---|
| `cronbachs_alpha` | B | 1,461 | 1,151 | 310 `MeasurementError` |
| `split_half_reliability` | B | 1,461 | 662 | 799 `MeasurementError` |
| `score_dimension` | B | 1,052 | 778 | 274 `MeasurementError` |
| `likert_midpoint` | B | 269 | 269 | — |
| `raw_to_t_score` | B | 4,500 | 1,756 | 2,744 `InvalidParameter` |
| `profile_distance` / `profile_similarity` | B | 564 / 564 | all | — |
| `BigFiveProfile::to_json` / `from_json` | A | 63 / 455 | 63 texts, 234 read | 221 `Deserialize` (9 under row 16) |
| `ItemResponse::to_json` / `from_json` | A | 87 / 440 | 87 texts, 237 read | 203 `Deserialize` (9 under row 16) |
| `BigFiveDimension::to_json` / `from_json` | A | 5 / 104 | 5 texts, 26 read | 78 `Deserialize` |

The matrix is written as Rust's `&[Vec<f32>]`: `v:k`, then each item as `v:n` and its scores (each the f32's exact
widening). The grid covers:
- 1.1.0's tests and both benches;
- every shape from 0 × 0 to 7 × 7, on Likert, quarter-point and wide-range f32 data;
- a non-finite score at each position, and ∞ and −∞ in one respondent;
- the zero-variance threshold for the totals and for each half, found by bisection over f32 bit patterns, six
  patterns either way;
- split halves whose correlation rounds to just below, at and just above −1 (40 data sets each);
- reverse keys at n, past n and at or past 2⁶³, duplicated;
- f32's 2²⁴ + 1 and its overflow;
- similarity's 1e-15 cut-off from both sides.

**Two models.** Model 2 was written by a separate agent from the Rust source alone. It compares all 14 functions,
7 public and 7 private, token for token with its own transcription. It reads the eight literals, both structs'
fields and the enum's variants from the source. Its arithmetic is exact rationals rounded once per operation, with
the reverse key in binary32. It agreed on every row of the first corpus and found no misreading by model 1, and it
listed ten inputs that no row reached, each now in the grid and required:
- the one place where `sum`'s −0.0 seed reaches an output, `profile_similarity((1, −0, −0, −0, −0), (−0, 1, 1, 1, 1))`
  = −0.0;
- `score_dimension`'s +0.0 total over −0.0 scores;
- a split-half r_half that rounds past 1;
- similarities that round past ±1, an orthogonal pair, a NaN magnitude beside one below the cut-off;
- `50 + −50 = +0.0` in the T-score, ∞ − ∞ in the distance;
- four check-order cases.

It now requires 123 branch points and check-order cases, all reached. It notes the corpus writes NaN as `fff8…` where
its model writes `7ff8…`, which class A and B allow. Mutated in its own scratch copy, it fails rows each time: the
reverse key in f64, either zero-variance test on the other normalisation, the Spearman-Brown `<`, the cut-off's `<=`,
the T-score's grouping, a 2ε tolerance.

**Tamper tests on the port** (each restored). All 15 changes fail rows:

| Change | Rows failed |
|---|---|
| the zero-variance tolerance 4ε written 2ε | 306 |
| the zero-variance `<=` written `<` | 3 |
| alpha's total variance over n, not n − 1 | 1,151 |
| the Spearman-Brown refusal `<=` written `<` | 129 |
| the reverse key in f64, not f32 | 164 |
| the reverse-key range check `>=` written `>` | 112 |
| the T-score's `10·d / sd` written `d / sd · 10` | 172 |
| similarity's cut-off `<` written `<=` | 3 |
| alpha's `k / (k − 1)` written `1 / (1 − 1/k)` | 108 |
| the distance summed from the last dimension | 59 |
| an odd item count's last item into half 2 | 112 |
| the halves' scales swapped | 187 |
| the totals' scale kept at 0 | 174 |
| `score_dimension`'s total seeded −0.0 | 1 |
| similarity's dot seeded +0.0 | 1 |

**Harness:** `15 modules, 0 failing | rows: 225492 ok, 0 failed, 0 measured, 0 pending, 870 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (201 s); execution coverage 118 of 118 public
functions.

**Tests:**
- `tests/psychometrics.tcyr` has 71 checks:
  - all 25 of psychometrics.rs's tests, the matrices written flat;
  - the matrix's shape;
  - `score_dimension`'s slices and f32: 2²⁴ + 1 = 2²⁴, so 1 reverses to 2²⁴ − 1, and f32 overflow gives Ok(+∞);
  - `likert_midpoint`'s words, the profiles' null pointers and the cut-off at exactly 1e-15;
  - the pool path at 300 respondents, and the JSON edges.
- The ledger carries 273 of 422 tests, and surface parity maps 184 items in 13 modules.
- `tests/bodh.fcyr` reads 22 kinds: 66,000 documents a pass, 2,728 accepted and round-tripped.

**Bench** (`tests/psychometrics.bcyr`, x86_64, at a load average of 4.5):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `cronbachs_alpha`, 5 × 10 | 118.70 ns | 663 ns | 5.6× |
| `profile_distance` | 2.17 ns | 20 ns | 9.2× |
| `split_half_reliability`, 10 × 50 | 255.07 ns | 1,845 ns | 7.2× |

The reliabilities first measured 775 ns and 2.82 µs. They added each item into the totals in memory, one item at a
time, then made a pass per check. Now each respondent's totals or halves are summed down the items in a local, in
1.1.0's order, so the bits are the same. `validate_sums`, the totals' sum and the zero-variance scale are taken in
that pass. Split-half sums both halves in one pass; a pass per half measured 2.35 µs. Each variant was measured in
alternation in one binary.

**P7** (`p7_closed_forms.py psychometrics`; the truths exact rationals, with one 256-bit sqrt for split-half, the
distance and the similarity):

| Function | A study's range | Notes |
|---|---|---|
| `cronbachs_alpha` | 354 ulp; 12.5 ulp where alpha ≥ 0.5 (90 % within 2) | 554 ulp over uncorrelated items (alpha ≈ 0) |
| `split_half_reliability` | 4.69 ulp | |
| `score_dimension` | 0.4 ulp | non-integer scores: f32's reverse key, by design (D8) |
| `likert_midpoint` | 0 ulp | |
| `raw_to_t_score` | 47 ulp, 99.1 % within 1 | near T = 0 |
| `profile_distance` | 1.38 ulp | |
| `profile_similarity` | 3.92 ulp | scores below 1e-154 underflow their squares |

- **Alpha near 0** and **the T-score near 0** each subtract nearly equal quantities: `1 − Σ var_i / var_total` and
  `50 + 10·(raw − mean)/sd`. Both problems are as ill-conditioned in their inputs, and the absolute error stays a few
  ulp of 1 and of 50. Recorded, not proposed, as for d′ and c near 0.
- **`score_dimension`** reverse-keys in f32, as 1.1.0 does (plan D8). On the golden rows' non-integer and extreme
  scores that is far from the exact `max + 1 − score`; on integer Likert scales it is exact.

### 7d. M4 complete (2026-12-03)

| Module | Golden rows | Rust tests carried | Twins (Cyrius ÷ Rust) |
|---|---|---|---|
| bayesian | 31,671 | 29 / 29 | 3 (2.7–8.4×) |
| perception | 9,686 | 13 / 13 | 2 (7.2–8.4×) |
| psychometrics | 11,025 | 25 / 25 | 3 (5.6–9.2×) |

The corpus is 225,492 rows ok and 870 accepted (ADR 0002 rows 8 and 16) on ELF, `--bounds`, PE and aarch64. The ledger
carries 273 of 422 Rust tests and surface parity maps 184 items in 13 modules.

What M4 changed for every later milestone:
- **f32:** the item matrix is a flat f32 array, and `max_score` the first f32 parameter. f32 arithmetic happens only
  in f32 locals.
- **Accumulation order:** a sum Rust builds item by item into a per-respondent `Vec` may be taken one respondent at a
  time, in the same order, with the later checks folded into that pass.
- **Divergences:** ADR 0002 row 22 (an infallible u32 function gives NaN for a word that is no u32). Rows 6, 18 and
  20 extended to the matrix's shape, `score_dimension`'s slices and struct parameters.
- **Model 2:** each part's was written by a separate agent from the Rust source alone. Across 52,382 rows in three
  modules it found no misreading by model 1. The cases it found missing (three in bayesian, ten in psychometrics)
  are now in the grids.

P7's 2.1 candidates from M4 are in the roadmap: the Bayesian log-odds route near a zero result, and M0's probit.
Psychometrics adds none.

## 8. M5, affect, motivation and social

### 8a. Part 1: emotion (2026-12-03)

**What ports.** `src/emotion.cyr` holds:
- `BdhAffect` (two f64s) with `BdhAffect_new(out, valence, arousal)` (both validated, then clamped to [-1, 1]) and the
  methods `distance`, `intensity`, `angle` (the correctly rounded `atan2(arousal, valence)`, class C) and `blend`;
- `bdh_basic_emotion_canonical_affect(v, out)` and `bdh_classify_emotion(affect)`, the nearest canonical affect by
  1.1.0's strict `<` from f64::MAX in its order Happiness, Sadness, Anger, Fear, Disgust, Surprise;
- `BdhAppraisalDimensions` (five f64s) and `bdh_appraise(dims, out)`;
- `bdh_regulate(affect, strategy, effort, out)` on the generated effectiveness table;
- `bdh_yerkes_dodson` and `bdh_mood_congruent_bias`;
- JSON for both structs; the two enums' codecs.

An Affect result fills the caller's `out`, written last, so `out` may be an input (ADR 0002 row 2). 1.1.0 passes an
Affect by value; the port passes a pointer (row 20 extended): a null one is refused where the function is fallible
and gives NaN from a measure, and Happiness from the classifier, as a NaN affect does in 1.1.0. Row 17 names
`regulate` and `canonical_affect`. No ADR 0002 row is new.

`src/emotion_data.cyr` holds BasicEmotion (6 members) and RegulationStrategy (5), their names and the effectiveness
table, generated. `BasicEmotion::canonical_affect` is a `match self` of `Affect { … }` literals, a table shape the
generator did not read before: `rustsrc.method_struct_table` reads it, and `datafile.py` writes one private table a
field (`_bdh_basic_emotion_canonical_affect_valence(v)`, `_arousal(v)`) and one constant a member and field
(`_BDH_BASIC_EMOTION_CANONICAL_AFFECT_<MEMBER>_<FIELD>`). The classifier's six steps are written out on the constants.

**Golden rows**, `emotion.tsv`, 21,632 in all:

| Function | Class | Rows | Ok | Refused |
|---|---|---|---|---|
| `Affect::new` | A | 938 | 851 | 87 `InvalidParameter` |
| `Affect::distance` / `intensity` | B | 494 / 972 | all | — |
| `Affect::angle` | C | 972 | all | — |
| `Affect::blend` | B | 412 | 388 | 24 `InvalidParameter` |
| `BasicEmotion::canonical_affect` | A | 6 | 6 | — |
| `classify_emotion` | A | 9,819 | all | — |
| `appraise` | B | 944 | 919 | 25 `InvalidParameter` |
| `RegulationStrategy::effectiveness` | A | 5 | 5 | — |
| `regulate` | B | 662 | 572 | 90 `InvalidParameter` |
| `yerkes_dodson` | B | 4,582 | 1,838 | 2,744 `InvalidParameter` |
| `mood_congruent_bias` | B | 563 | 525 | 38 `InvalidParameter` |
| `Affect::to_json` / `from_json` | A | 87 / 422 | 87 texts, 233 read | 189 `Deserialize` (9 under row 16) |
| `AppraisalDimensions::to_json` / `from_json` | A | 63 / 455 | 63 texts, 233 read | 222 `Deserialize` (9 under row 16) |
| `BasicEmotion::to_json` / `from_json` | A | 6 / 121 | 6 texts, 31 read | 90 `Deserialize` |
| `RegulationStrategy::to_json` / `from_json` | A | 5 / 104 | 5 texts, 26 read | 78 `Deserialize` |

The classifier's grid: a 49 × 49 lattice of [-1.2, 1.2]²; every boundary between two canonical emotions, the points
on it found exactly in rationals where those two are the nearest, then six ulps either way in each coordinate; the five
corners where three meet; past f64::MAX's distance (Happiness) and NaN (Happiness); the origin (Disgust).

**bhava's call shapes** (port plan §2 item 8). 1,217 rows carry a `bhava: <fn>` note: bhava's
`src/psychology.rs` calls (2.0.0's, unchanged in 2.1.0, the version bhava 3.0 ports), on its own f32 arithmetic widened
and clamped:

| bhava's fn | Rows | The call |
|---|---|---|
| `affect_from_mood` | 332 | `Affect::new(((joy − frustration + trust) / 3) as f32, arousal)` |
| `classify_mood` | 332 | `classify_emotion` of that affect |
| `affect_from_appraisal` | 200 | `appraise` with novelty 1 − likelihood, coping 0.5 or −0.2 |
| `yerkes_dodson_performance` | 155 | `yerkes_dodson` on three f32s |
| `mood_congruent_bias` | 198 | weight 0.5, a memory at arousal 0 |

**Two models.** Model 2 was written by a separate agent from the Rust source alone. It compares every emotion.rs
function, error.rs's validators and math.rs's `sqrt` and `atan2` shims token for token with its own transcription. It
reads the twelve canonical values, the appraisal weights, the effectiveness table, both structs' fields and both enums'
variants from the source. Its arithmetic is exact rationals rounded once per operation, with MPFR's atan2. It computes
the canonical positions' Voronoi diagram exactly (10 adjacent pairs, 5 vertices) and requires both sides of each
boundary, a row where two distances tie and the earlier emotion wins, and the rows near each vertex.

It agreed on every row of the first corpus and found no misreading by model 1. It listed 19 inputs that no row
reached, each now in the grid and required:
- `mood_congruent_bias` with a −0.0 base gives −0.0, which a clamp written as max/min loses (it gives +0.0);
- at arousal +0.0 the f64 Happiness|Disgust boundary sits 31 ulps below the exact bisector, outside the six-ulp
  sweep;
- the final clamp at and one ulp either side of 0 and 1, an overflow to −∞, an infinite distance capped;
- the appraisal's arousal one ulp inside ±1 and its −0.0 fields, regulate's effort one ulp below 0 and a subnormal
  product, intensity's squares summing past f64::MAX, and three check-order cases.

It now requires 308 branch points and check-order cases, all reached, and each of bhava's five noted shapes.

**Tamper tests on the port** (each restored). All 13 changes fail rows:

| Change | Rows failed |
|---|---|
| the classifier's ties to the later emotion (`<=`) | 1,015 |
| Anger and Fear stepped in the other order | 88 |
| Anger's step reading Fear's valence | 2,396 |
| blend as `(1 − t)·s + t·o` | 62 |
| blend without its t clamp | 173 |
| appraise's valence as `0.5·(p + g)` | 23 |
| regulate as `v − v·reduction` | 119 |
| yerkes_dodson's floor as `perf < 0` (a NaN stays) | 176 |
| mood bias without `min(…, 1)` | 4 |
| mood bias's clamp without its upper bound | 164 |
| mood bias clamped as `min(max(x, 0), 1)` | 1 |
| angle's arguments swapped | 913 |
| `new` without the arousal clamp | 188 |

The `0.5·(p + g)` tamper first passed. Halving a subnormal rounds (ties to even), so `0.5·p + 0.5·g` and
`0.5·(p + g)` differ only when both are subnormal, and the grid varied one dimension at a time. Pairs of subnormal
pleasantness and goal conduciveness are now in it. The max/min clamp fails on model 2's −0.0 row alone.

**Harness:** `16 modules, 0 failing | rows: 247106 ok, 0 failed, 0 measured, 0 pending, 888 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (230 s); execution coverage 134 of 134 public
functions. A first run failed one step: under wine, `tests/bayesian.tcyr` exited 0 having printed nothing. The file is
unchanged since M4 part 1 and passed three runs on its own under wine, and the full rerun was green.

**Tests:**
- `tests/emotion.tcyr` has 120 checks:
  - all 30 of emotion.rs's tests;
  - the Affect results through `out`: a refusal leaves `out` as it was, −0 keeps its sign through the clamp, `blend`
    into self or other, `regulate` in place;
  - null structs, members that are no member, and the JSON edges.
- The ledger carries 303 of 422 tests, and surface parity maps 220 items in 14 modules.
- `tests/bodh.fcyr` reads 26 kinds: 78,000 documents a pass, 2,981 accepted and round-tripped.

**Bench** (`tests/emotion.bcyr`, x86_64, at a load average of 3):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `yerkes_dodson(0.7, 0.5, 0.4)` | 2.78 ns | 21 ns | 7.6× |
| `appraise` | 6.44 ns | 30 ns | 4.7× |
| `classify_emotion((−0.6, 0.7))` | 13.46 ns | 39 ns | 2.9× |

`classify_emotion` first measured 90 ns, a loop calling the two generated table functions a step. Written out on the
generated constants it measured 41 ns against 90 in alternation, the same rows.

**P7** (`p7_closed_forms.py emotion`; the truths exact rationals, with a 256-bit sqrt or atan2; an Affect result
measured a field at a time; the study's inputs carry full 53-bit significands):

| Function | A study's range |
|---|---|
| `Affect::angle` | 0.5 ulp (one correctly rounded atan2) |
| `Affect::distance` / `intensity` | 1.49 / 1.07 ulp |
| `Affect::blend` | 6,660 ulp where the result nears 0 |
| `appraise` | valence 0.5 ulp; arousal 332 ulp where it nears 0 |
| `regulate` | 3.19 ulp |
| `yerkes_dodson` | 511 ulp where performance nears 0 |
| `mood_congruent_bias` | 1.82 ulp |

- **blend, the appraisal's arousal and yerkes_dodson near a zero result** each subtract nearly equal quantities
  (`s + t·(o − s)`, `0.6·n − 0.4·c`, `1 − q`). Each problem is as ill-conditioned in its inputs there, and the
  absolute error stays a few ulp of the operands. Recorded, not proposed.
- **distance and intensity** square without scaling, so fields past 1e154 overflow and below 1e-154 underflow; an
  Affect built by `new` lies in [-1, 1]².

### 8b. Part 2: stress (2026-12-03)

**What ports.** `src/stress.cyr` holds:
- `BdhSecondaryAppraisal` (three f64s) and `bdh_stress_intensity(primary, secondary)`: the threat level times one
  minus the mean of the three components, each clamped to [0, 1] first;
- `bdh_coping_effectiveness(strategy, controllability)`: problem- and emotion-focused coping share problem-focused
  coping's average effectiveness as their peak, so their fits mirror each other around controllability 0.5;
- `bdh_resource_depletion` and `bdh_burnout_risk` on the correctly rounded exp (class C), and
  `bdh_stress_performance`;
- JSON for the struct; the two enums' codecs.

The appraisal travels by pointer, and a null one or an enum value that is no member is refused before any work (ADR
0002 rows 17 and 20, which now name them). No ADR 0002 row is new.

`src/stress_data.cyr` holds PrimaryAppraisal (5 members) and CopingStrategy (4), their names and the
`average_effectiveness` table, generated. `stress_intensity`'s threat levels are a `let threat_level = match primary
{ … };` inside a free function, a table shape the generator did not read before: `rustsrc.fn_match_table` reads it,
and `datafile.py` writes it as `_bdh_primary_appraisal_threat_level(v)`.

**Golden rows**, `stress.tsv`, 17,033 in all:

| Function | Class | Rows | Ok | Refused |
|---|---|---|---|---|
| `stress_intensity` | B | 1,277 | 1,229 | 48 `InvalidParameter` |
| `CopingStrategy::average_effectiveness` | A | 4 | 4 | — |
| `coping_effectiveness` | B | 644 | 608 | 36 `InvalidParameter` |
| `resource_depletion` | C | 4,885 | 989 | 3,896 `InvalidParameter` |
| `stress_performance` | B | 4,820 | 1,082 | 3,738 `InvalidParameter` |
| `burnout_risk` | C | 4,706 | 1,650 | 3,056 `InvalidParameter` |
| `SecondaryAppraisal::to_json` / `from_json` | A | 64 / 433 | 64 texts, 208 read | 225 `Deserialize` (9 under row 16) |
| `PrimaryAppraisal::to_json` / `from_json` | A | 5 / 104 | 5 texts, 26 read | 78 `Deserialize` |
| `CopingStrategy::to_json` / `from_json` | A | 4 / 87 | 4 texts, 21 read | 66 `Deserialize` |

The grid covers:
- the 16 edges at each argument with the others typical, and a cross of the eight that matter;
- each clamp from both sides;
- the coping crossover, six ulps either side of 0.5: the two strategies tie from one ulp below to one above, and
  problem-focused coping wins from two above;
- the range's ends, ±0 included;
- a zero performance (deviation = ±spread) and its NaN from 0 · ∞, and exponents past exp's underflow.

**Full significands.** Two of the first tamper tests passed: the coping sum written `c1 + (c2 + c3)`, and the
emotion-focused fit written `1 − 0.5c`. Both change a rounding only where `(a + b) + c` and `a + (b + c)`, or `1 − c`,
are inexact. The seeded grids draw from `Rng.uniform`, `lo + (hi − lo) · k · 2⁻⁵³`, which in [0, 1] carries at most
52 significant bits below ½. Three such values sum exactly, and `1 − c` is exact, so no reordering met a rounding.
Each function's grid now adds seeded values with full 53-bit significands. Those reorderings differ on 96 and 32 of
400 such inputs; the two tampers now fail 37 and 4 rows. Every earlier module's seeded grids draw from the same
`Rng.uniform`; the shared generator now gives full significands, and every module is regenerated (§8g).

**Two models.** Model 2 was written by a separate agent from the Rust source alone. It compares every stress.rs
function, error.rs's validators and `finite_result`, and math.rs's exp and powi shims token for token with its own
transcription, and parses each function's check order from it. It reads every literal and table from the source:
the threat levels arm by arm, the `/ 3.0`, the nine fit literals, the effectiveness table. Its arithmetic is exact
rationals rounded once per operation, with MPFR's exp, and `powi(x, 2)` checked against MPFR's pow(x, 2) on every row.

It agreed on every row of the first corpus and found no misreading by model 1. Independently, it found the two
reorderings the tampers had exposed: no Ok row separated the coping sum's order or the emotion-focused fit's form.
It listed six more:
- a negative peak beyond the spread, Ok and positive;
- two −0.0 performances the floor makes +0.0;
- a subnormal square, and burnout's subnormal exp;
- a −0.0 coping sum.

Each is now in the grid and required. It now requires 214 branch points and check-order cases, all reached. It
asserts on every row that `resource_depletion`'s `finite_result` can never fire (e^(≤ 0) ≤ 1). It also asserts
that `coping_effectiveness`'s and `burnout_risk`'s clamps never move a value, and that every refusal is
`InvalidParameter`, so the check order is unobservable here.

**Tamper tests on the port** (each restored). All 11 changes fail rows:

| Change | Rows failed |
|---|---|
| every appraisal read as a threat | 962 |
| the coping sum as `c1 + (c2 + c3)` | 37 |
| coping's mean as `× 0.3333333333333333` | 200 |
| perceived control unclamped | 180 |
| controllability's range `<` written `<=` | 8 |
| the emotion-focused fit as `1 − 0.5c` | 4 |
| avoidance's fit as `0.7 − 0.4c` | 101 |
| depletion's stress level unclamped | 175 |
| performance's square as `dev² / spread²` | 84 |
| performance's floor as `perf < 0` (a NaN stays) | 103 |
| burnout's exposure as `i · (d / r)` | 138 |

Four more were left out because they are equivalent rewrites:
- moving the exponent's negation (negation is exact);
- dropping `finite_result` (it never fires);
- dropping burnout's `max(0)`, or its clamp (with a non-negative exposure the risk is already in [0, 1]).

**Harness:** `17 modules, 0 failing | rows: 264130 ok, 0 failed, 0 measured, 0 pending, 897 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (242 s); execution coverage 147 of 147 public
functions.

**Tests:**
- `tests/stress.tcyr` has 46 checks:
  - all 24 of stress.rs's tests;
  - the appraisal by pointer and members that are no member;
  - the edges 1.1.0's code fixes: controllability −0 inside the range, one ulp past 1 refused, a negative intensity
    counted as 0, e^−1000 underflowing to a finite 0, and 0 · −∞ floored to 0;
  - the JSON edges.
- The ledger carries 327 of 422 tests, and surface parity maps 244 items in 15 modules.
- `tests/bodh.fcyr` reads 29 kinds: 87,000 documents a pass, 3,059 accepted and round-tripped.

**Bench** (`tests/stress.bcyr`, x86_64, at a load average of 4):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `stress_intensity(Threat, (0.3, 0.4, 0.5))` | 2.48 ns | 38 ns | 15.3× |
| `burnout_risk(0.7, 5.0, 1.0)` | 7.46 ns | 78 ns | 10.5× |
| `resource_depletion(1.0, 0.6, 4.0, 0.1)` | 7.84 ns | 83 ns | 10.6× |

The three clamps written inline as two comparisons each measured 30 ns against 37 and were not taken: every module
keeps one clamp, `_bdh_clamp`.

**P7** (`p7_closed_forms.py stress`; the truths exact rationals, with a 256-bit exp of the exact exponent):

| Function | A study's range | Notes |
|---|---|---|
| `stress_intensity` | 6.77 ulp | |
| `coping_effectiveness` | 1.31 ulp | |
| `resource_depletion` | 71.8 ulp | exp of the rounded product `rate · stress · duration` |
| `stress_performance` | 1,720 ulp | where performance nears 0 |
| `burnout_risk` | 2.66·10⁴ ulp | every bit lost for an exposure below 2⁻⁵³ |

- **`burnout_risk` near a zero exposure** is a 2.1 candidate. `1 − e^(−x)` cancels, though the risk itself (≈ x) is
  well-conditioned: at an exposure of 10⁻ᵏ the result is 0 or noise. The fix is `−expm1(−x)` (shipped in 2.1.0, §12).
- **`resource_depletion`** carries its exponent's two roundings times the exponent. That is the Ebbinghaus pattern
  already in the roadmap, where the fix is the product kept exact into exp.
- **`stress_performance` near a zero performance** subtracts nearly equal quantities (`1 − q²` at q ≈ 1). The problem
  is as ill-conditioned in its inputs there. Recorded, not proposed.

### 8c. Part 3: motivation (2026-12-03)

**What ports.** `src/motivation.cyr` holds:
- `BdhBasicNeeds` (three f64s) with the methods `satisfaction` and `most_deprived`, `bdh_predict_motivation(needs)`
  and `bdh_relative_autonomy_index`;
- `bdh_expectancy_value`, and `BdhTaskValue` (four f64s) with the method `net_value`;
- `bdh_flow_state`, `bdh_classify_flow_channel` and `bdh_goal_gradient`;
- JSON for both structs; the three enums' codecs.

Nothing here calls a transcendental: every row is class A or B at 0 ulp. The structs travel by pointer. ADR 0002
row 20 now states the rule its infallible functions follow: a null struct reads as one whose fields are NaN. So
`satisfaction` and `net_value` give NaN, `most_deprived` Relatedness and `predict_motivation` IntrinsicMotivation, as
1.1.0 does for NaN needs. No ADR 0002 row is new. `src/motivation_data.cyr` holds NeedType (3), MotivationType (6;
its derived `Ord` is the members' integer order) and FlowChannel (4), generated.

**Golden rows**, `motivation.tsv`, 10,086 in all:

| Function | Class | Rows | Ok | Refused |
|---|---|---|---|---|
| `BasicNeeds::satisfaction` / `most_deprived` | B / A | 1,185 / 1,185 | all | — |
| `predict_motivation` | A | 1,185 | all | — |
| `relative_autonomy_index` | B | 578 | 560 | 18 `InvalidParameter` |
| `expectancy_value` | B | 825 | 634 | 191 `InvalidParameter` |
| `TaskValue::net_value` | B | 674 | all | — |
| `flow_state` | B | 1,286 | 864 | 422 `InvalidParameter` |
| `classify_flow_channel` | A | 1,286 | all | — |
| `goal_gradient` | B | 587 | 552 | 35 `InvalidParameter` |
| `BasicNeeds::to_json` / `from_json` | A | 64 / 433 | 64 texts, 224 read | 209 `Deserialize` (9 under row 16) |
| `TaskValue::to_json` / `from_json` | A | 63 / 444 | 63 texts, 235 read | 209 `Deserialize` (9 under row 16) |
| the three enums' `to_json` / `from_json` | A | 13 / 278 | 13 texts, 68 read | 210 `Deserialize` |

The grid has seeded values with full 53-bit significands from the start (§8b), alongside `Rng.uniform`'s. It covers:
- every tie and NaN placement of `most_deprived`;
- `classify_flow_channel` at 0.5 from both sides;
- the [0, 1] and [0, 1) ranges at their ends, −0 included;
- `predict_motivation` at each band's lower bound from both sides, the needs' mean landing exactly on 0.15, 0.3,
  0.45 and 0.6. **It can never land on 0.8.** Hitting `fl(0.8)` needs a sum s with |s − 3·fl(0.8)| ≤ 3·2⁻⁵⁴, but
  3·fl(0.8) is an odd multiple of 2⁻⁵² and the doubles near 2.4 are multiples of 2⁻⁵¹. So the reachable means
  either side are 0x3fe9999999999999 and 0x3fe999999999999b, and a port writing `sat <= 0.8` for `sat < 0.8` cannot
  be told apart by any input. Model 2 proved this independently.

**Two models.** Model 2 was written by a separate agent from the Rust source alone. It compares every motivation.rs
function and error.rs's validators token for token with its own transcription. It reads every literal from the source
and parses each function's check order from the text. Its arithmetic is exact rationals rounded once per operation in
Rust's association, and 1.1.0's own test assertions run against it. Mutated in its own copy (18 plausible mis-ports),
it fails rows each time. It agreed on every row of the first corpus and found no misreading by model 1. It listed 26
inputs that no row reached, each now in the grid and required:
- the autonomy index at `(f64::MAX, 0, 0, f64::MAX)`: both doubled terms overflow, and ∞ − ∞ is Ok(NaN), which a
  port adding `finite_result` would refuse;
- the goal gradient's boost overflowing against a ±0 base, 0 · ∞ = NaN;
- needs whose exact mean is 0.8's binary64 but whose rounded mean falls below it (IntegratedRegulation);
- sums that overflow only in Rust's order, means that underflow ÷ 3, and check orders where progress is out of range
  as well.

It now requires 314 branch points and check-order cases, all reached.

**Tamper tests on the port** (each restored). All 13 changes fail rows; the first twelve did on the first corpus:

| Change | Rows failed |
|---|---|
| satisfaction summed `a + (c + r)` | 146 |
| most_deprived's ties not to autonomy (`<`) | 172 |
| most_deprived checking competence first | 191 |
| predict_motivation's 0.3 band as `<=` | 12 |
| the autonomy index as `2(i − e) + d − j` | 275 |
| the net value as `(s − 3c) / 3` | 409 |
| flow's intensity as `c/2 + s/2` | 2 |
| flow's range `<` written `<=` | 32 |
| the flow channel's 0.5 as `>` | 27 |
| the gradient's denominator as `1 − (p − 1e-6)` | 210 |
| progress 1 accepted (`>` for `>=`) | 2 |
| the autonomy index refusing a non-finite result | 10 |
| the gradient as `base + base · boost` | 153 |

**Harness:** `18 modules, 0 failing | rows: 274198 ok, 0 failed, 0 measured, 0 pending, 915 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (305 s); execution coverage 164 of 164 public
functions.

**Tests:**
- `tests/motivation.tcyr` has 70 checks:
  - all 28 of motivation.rs's tests;
  - null structs read as NaN fields;
  - the edges 1.1.0's code fixes: three-way ties, 0.5 counted high, a NaN counted low, −0 inside the range, the
    1e-6 cap near the goal;
  - the JSON edges.
- The ledger carries 355 of 422 tests, and surface parity maps 283 items in 16 modules.
- `tests/bodh.fcyr` reads 34 kinds: 102,000 documents a pass, 3,245 accepted and round-tripped.

**Bench** (`tests/motivation.bcyr`, x86_64, at a load average of 4):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `flow_state(0.7, 0.8)` | 2.39 ns | 19 ns | 7.9× |
| `goal_gradient(0.7, 1.0, 1.5)` | 3.23 ns | 24 ns | 7.4× |

**P7** (`p7_closed_forms.py motivation`; the truths exact rationals; the study's inputs carry full significands):

| Function | A study's range |
|---|---|
| `BasicNeeds::satisfaction` | 1.67 ulp |
| `relative_autonomy_index` | 4,100 ulp where the index nears 0 |
| `expectancy_value` | 0.5 ulp (one product) |
| `TaskValue::net_value` | 8,190 ulp where the net value nears 0 |
| `flow_state` | 2.35 ulp |
| `goal_gradient` | 2.23 ulp |

The autonomy index and the net value subtract nearly equal sums near a zero result, and both problems are as
ill-conditioned in their inputs there. Recorded, not proposed.

### 8d. Part 4: social (2026-12-03)

**What ports.** `src/social.cyr` holds:
- `bdh_asch_conformity(group_size, unanimity, max_conformity, k)` on the correctly rounded exp;
- `bdh_social_impact` and `bdh_social_impact_diffusion` on the correctly rounded pow, with 1.1.0's private
  `validate_impact_exponent` as `_bdh_social_impact_exponent`;
- `BdhCovariationInfo` (three f64s) with `bdh_kelley_attribution(info)` and
  `bdh_fundamental_attribution_error(info, bias, out)`;
- `bdh_social_comparison_shift`;
- JSON for the struct; the two enums' codecs.

A count at or past 2⁶³ is refused before any work (ADR 0002 row 8). The attribution error fills the caller's
`out`, written last, so it may be the info (row 2). A null info gives Internal from `kelley_attribution`, what NaN
fields give (row 20). No ADR 0002 row is new. `src/social_data.cyr` holds AttributionType (3) and ComparisonDirection
(3), and `social_comparison_shift`'s `let weight = match direction` table (−0.7, −0.3, −0.6), generated.

**Golden rows**, `social.tsv`, 6,363 in all:

| Function | Class | Rows | Ok | Refused |
|---|---|---|---|---|
| `asch_conformity` | C | 590 | 522 | 68 `InvalidParameter` |
| `social_impact` | C | 724 | 546 | 175 `InvalidParameter`, 3 `ComputationError` |
| `social_impact_diffusion` | C | 724 | 530 | 194 `InvalidParameter` |
| `kelley_attribution` | A | 1,811 | all | — |
| `fundamental_attribution_error` | B | 474 | 439 | 35 `InvalidParameter` |
| `social_comparison_shift` | B | 1,397 | 857 | 534 `InvalidParameter`, 6 `ComputationError` |
| `CovariationInfo::to_json` / `from_json` | A | 64 / 433 | 64 texts, 225 read | 208 `Deserialize` (9 under row 16) |
| the two enums' `to_json` / `from_json` | A | 6 / 140 | 6 texts, 32 read | 108 `Deserialize` |

88 rows hold a count at or past 2⁶³ with 1.1.0's own value, noted ADR 0002 row 8; where 1.1.0 computes a value
there, the harness accepts the port's refusal (44 rows). 184 rows are noted `bhava: attribution_type`: bhava's call
(2.0.0's, unchanged in 2.1.0), each score clamped to [0, 1] before `kelley_attribution`.

**Two models.** Model 2 was written by a separate agent from the Rust source alone. It compares every social.rs
function, the private exponent check, error.rs's validators and `finite_result`, and math.rs's `exp` and `powf`
shims token for token with its own transcription. It reads every literal and the weight table from the source and
parses each function's check order from the text. Its arithmetic is exact rationals rounded once per operation, in
the source's association, with MPFR's exp and pow. It agreed on every row of the first corpus. It ran 20 plausible
mis-ports against the corpus; all but one were caught. The miss was a truncating `usize as f64`: every Asch row past
2⁵³ saturated the group effect at 0 or 1. It listed 14 inputs that no row reached, each now in the grid and
required:
- `asch_conformity(2⁵³ + 3, 1, 1, 2⁻⁵³)`: 2⁵³ + 3 converts to 2⁵³ + 4 (ties to even), the one count a truncating
  conversion changes;
- the attribution error on a subnormal (2⁻¹⁰⁷⁴ · 0.5 is a tie to +0.0, which `x − x · bias` would not give) and on
  the least normal, and consistency passed through untouched;
- 1.1.0's own `social_impact_diffusion(20.0, 1, 0.5)`, where 1.1.0's test feeds `social_impact(10.0, 4, 0.5) = 20`
  and model 1 had fed 10;
- six check orders.

It now requires 308 branch points and check-order cases, all reached.

**Tamper tests on the port** (each restored). All 13 changes fail rows:

| Change | Rows failed |
|---|---|
| Asch's product as `max · (size · u)` | 121 |
| Asch's unanimity range `<` written `<=` | 2 |
| impact without its n = 0 shortcut (`−0 · 0^t`) | 1 |
| the impact exponent's `> 1` written `>= 1` | 33 |
| impact without `finite_result` | 3 |
| diffusion as `total · n^−t` | 169 |
| Kelley's consistency `<` written `<=` | 121 |
| Kelley's `&&` written `||` | 484 |
| the attribution error as `c − c · b` | 171 |
| the bias range `>` written `>=` | 5 |
| Downward's check `<=` written `<` | 16 |
| the comparison without `finite_result` | 6 |
| every direction weighted as Upward | 510 |

Dropping the row 8 refusal is no golden-row tamper: the port would then give 1.1.0's own value, which the row holds.
`tests/social.tcyr` checks it.

**Harness:** `19 modules, 0 failing | rows: 280508 ok, 0 failed, 0 measured, 0 pending, 968 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (265 s); execution coverage 177 of 177 public
functions.

**Tests:**
- `tests/social.tcyr` has 60 checks:
  - all 23 of social.rs's tests;
  - counts at or past 2⁶³ refused, 2⁶³ − 1 taken;
  - the attribution error through `out`: a refusal leaves `out` as it was, in place, −0 bias;
  - a null info, the 0.5 thresholds, a direction that is no member, both `ComputationError`s;
  - the JSON edges.
- The ledger carries 378 of 422 tests, and surface parity maps 307 items in 17 modules.
- `tests/bodh.fcyr` reads 37 kinds: 111,000 documents a pass, 3,309 accepted and round-tripped.

**Bench** (`tests/social.bcyr`, x86_64, at a load average of 6.5, the faster of two runs):

| Twin | Rust | Cyrius | Ratio |
|---|---|---|---|
| `asch_conformity(5, 1.0, 0.37, 0.3)` | 8.80 ns | 86 ns | 9.8× |
| `social_impact(10.0, 5, 0.5)` | 15.04 ns | 183 ns | 12.2× |
| `social_impact_diffusion(10.0, 8, 0.5)` | 14.93 ns | 174 ns | 11.7× |

With these, all 48 of 1.1.0's benches have their Cyrius twin.

**P7** (`p7_closed_forms.py social`; the truths exact, with a 256-bit exp or pow):

| Function | A study's range |
|---|---|
| `asch_conformity` | 2.29 ulp; every bit lost for a small k · n (k = 10⁻ᵉ, n = 1 sweep) |
| `social_impact` / `social_impact_diffusion` | 1.32 / 1.34 ulp |
| `fundamental_attribution_error` | 1.43 ulp |
| `social_comparison_shift` | 1.17 ulp |

`asch_conformity`'s `1 − e^(−k · n)` cancels for a small k · n, as `burnout_risk`'s does, where the result (≈ k · n ·
max · u) is well-conditioned. It joins that 2.1 candidate in the roadmap: `−expm1`. (Shipped in 2.1.0, §12.)

### 8e. Part 5: development (2026-12-03)

**What ports.** `src/development.cyr` holds Piaget's and Erikson's stages:
- `bdh_piaget_stage_typical_age_range(v, out)` and `bdh_erikson_stage_typical_age_range(v, out)`, 1.1.0's `(f64,
  f64)` into the caller's two-f64 `out` (ADR 0002 row 3);
- `bdh_piaget_stage_from_age(age)` and `bdh_erikson_stage_from_age(age)`, the stage or −1 for None (row 4);
- both enums' JSON codecs.

Nothing here computes: every row is class A. No ADR 0002 row is new. `src/development_data.cyr` holds PiagetStage
(4) and EriksonStage (8), their derived `Ord` the members' integer order, and both `typical_age_range` tables.
These are a `match self` of tuple literals, the third table shape M5 taught the generator: `rustsrc.method_tuple_table`
reads it, and `datafile.py` writes one table an element.

**Golden rows**, `development.tsv`, 1,638 in all:

| Function | Rows | Ok | None |
|---|---|---|---|
| `PiagetStage::typical_age_range` / `EriksonStage::typical_age_range` | 4 / 8 | all | — |
| `PiagetStage::from_age` | 668 | 656 | 12 |
| `EriksonStage::from_age` | 704 | 692 | 12 |
| `PiagetStage::to_json` / `from_json` | 4 / 87 | 4 texts, 21 read | 66 `Deserialize` |
| `EriksonStage::to_json` / `from_json` | 8 / 155 | 8 texts, 41 read | 114 `Deserialize` |

The grid covers:
- each stage boundary, the half-open ranges' ends (port plan §2 item 2), at and four ulps either side;
- `age < 0.0 || !age.is_finite()`'s edges: −0 accepted, ±2⁻¹⁰⁷⁴, ±∞, NaN, a sign-set NaN and a signalling NaN;
- the open last stage up to f64::MAX, and seeded ages over a lifetime.

**Two models.** Model 2 was written by a separate agent from the Rust source alone. It matches the whole of
development.rs above its tests token for token with its own transcription: both enums' derives and variants, every
range arm, and each `from_age` guard and chain. It reads all 36 literals from the source and checks every assertion
of 1.1.0's tests against its model. It confirmed that each `from_age` threshold equals the matching range bound, and
that the ranges are non-empty, half-open and contiguous in both enums. It agreed on every row of the first corpus
and found no misreading by model 1. Its two gaps, a NaN with the sign bit set (as `0.0 / 0.0` gives on x86) and a
signalling NaN, are now rows. It requires 106 branch points, all reached.

**Tamper tests on the port** (each restored). All 8 changes fail rows:

| Change | Rows failed |
|---|---|
| Piaget's 2 written `<=` | 1 |
| Piaget refusing age 0 (`<=` in the guard) | 2 |
| Piaget without the finiteness check | 1 |
| Erikson refusing −0 (by the sign bit) | 1 |
| Erikson's 12 read as 11 | 14 |
| Erikson's last two stages swapped | 421 |
| Piaget's range as (max, min) | 4 |
| Erikson's max read from the min table | 8 |

Each boundary tamper fails on the boundary row itself, as a half-open range check should.

**Harness:** `20 modules, 0 failing | rows: 282146 ok, 0 failed, 0 measured, 0 pending, 968 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (305 s); execution coverage 187 of 187 public
functions.

**Tests:**
- `tests/development.tcyr` has 47 checks:
  - all 11 of development.rs's tests, the contiguity loops among them;
  - the range through `out`, members that are no member, −0, the least negative subnormal, ±∞, f64::MAX, an ulp
    below a boundary;
  - the JSON edges.
- The ledger carries 389 of 422 tests, and surface parity maps 323 items in 18 modules.
- `tests/bodh.fcyr` reads 39 kinds: 117,000 documents a pass, 3,321 accepted and round-tripped.

1.1.0 has no development bench, and nothing here computes, so there is no twin and no P7 entry.

### 8f. M5 complete (2026-12-03)

| Module | Golden rows | Rust tests carried | Twins (Cyrius ÷ Rust) |
|---|---|---|---|
| emotion | 21,632 | 30 / 30 | 3 (2.9–7.6×) |
| stress | 17,033 | 24 / 24 | 3 (10.5–15.3×) |
| motivation | 10,086 | 28 / 28 | 2 (7.4–7.9×) |
| social | 6,363 | 23 / 23 | 3 (9.8–12.2×) |
| development | 1,638 | 11 / 11 | — (no 1.1.0 bench) |

The corpus is 282,146 rows ok and 968 accepted (ADR 0002 rows 8 and 16) on ELF, `--bounds`, PE and aarch64. The
ledger carries 389 of 422 Rust tests, surface parity maps 323 items in 18 modules, and all 48 of 1.1.0's benches have
their Cyrius twin.

What M5 changed for every later milestone:
- **Generated tables:** three more source shapes are read and generated: a `match self` of struct literals
  (`canonical_affect`, also as constants for code that steps through the members), a `let … = match` table inside a
  free function (the threat levels, the comparison weights), and a `match self` of tuple literals (the age ranges).
- **Struct results and references:** an Affect, a CovariationInfo or a tuple fills the caller's `out`, written last.
  ADR 0002 row 20 now states the rule for infallible functions: a null struct reads as one whose fields are NaN.
- **Seeded values with full significands:** `Rng.uniform`'s values carry at most 52 significant bits below ½, so a sum
  of three in [0, 1], or `1 − c`, never rounds. Two stress tampers passed until each grid added full 53-bit
  significands, from motivation on from the start. The shared generator now gives every module's seeded values full
  significands (§8g).
- **bhava's call shapes:** 1,401 rows across emotion and social carry a `bhava: <fn>` note, bhava's own calls on its
  own f32 arithmetic (2.0.0's, unchanged in 2.1.0, the version bhava 3.0 ports).
- **Model 2:** each part's was written by a separate agent from the Rust source alone. Across 56,752 rows in five
  modules it found no misreading by model 1, and every part's gaps (19, 8, 26, 14, 2) are now in the grids. It
  independently found the two stress reorderings the tampers had exposed, and proved that the needs' mean cannot equal
  0.8.

P7's 2.1 candidates from M5 are in the roadmap. `1 − e^(−x)` in `burnout_risk` and `asch_conformity` loses every bit
for a small x, though the result is well-conditioned; the fix is `−expm1` (shipped in 2.1.0, §12).
`resource_depletion`'s rounded exponent follows the Ebbinghaus pattern.

### 8g. The seeded grids' full significands (2026-12-03)

**What changed.** `Rng.unit` (`scripts/golden/emit/grids.py`), behind every module's seeded values, returned
`k · 2⁻⁵³`. Below ½ that carries at most 52 significant bits, so a sum of three seeded values in [0, 1], or `1 − u`,
is exact: a port that reassociates them meets no rounding on a seeded row. Two stress tampers passed that way (§8b).
`Rng.unit` now rounds 106 random bits once to binary64 (CPython's `int / int` is correctly rounded), so every seeded
value has a full 53-bit significand at any magnitude. The per-module workarounds stress, motivation, social and
development had carried are gone; their seeded values now come from `Rng.uniform` alone. Every module is regenerated.

**The direct test.** With the two stress rows model 2 had added for those reorderings taken out, so that only seeded
rows could catch them, the coping sum written `c1 + (c2 + c3)` fails 33 rows and the emotion-focused fit written
`1 − 0.5c` fails 1. On the old generator the same setup failed 0 and 0.

**Earlier modules.** Four reassociations, tried on the old grids and the new, were caught both times by their edge
and special-value rows (failed rows before → after):
- `rescorla_wagner` as `α·(β·gap)`: 156 → 144;
- `spreading_activation` seeded with the base level: 100 → 98;
- `cognitive_load` adding intrinsic and extraneous loads separately: 122 → 105;
- alpha as `(k·rest)/(k − 1)`: 278 → 281.

The two tampers earlier parts recorded as passing remain equivalent rewrites, whatever the inputs: halving is
exact, and so is throughput's compare.

**Both models.** Every row of every module matches model 2. One required branch point lost its row:
`split_half_reliability` with r_half exactly +0.0, which a dyadic seeded matrix had reached. An explicit matrix whose
halves have zero covariance (`[1, 2, 3, 4]` against `[1, 2, 2, 1]`) now holds it. Row counts move where seeded values
deduplicate differently: bridge 7,219, cognition 15,018, psychometrics 11,027, social 6,356.

**Harness:** `20 modules, 0 failing | rows: 282137 ok, 0 failed, 0 measured, 0 pending, 970 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (317 s); execution coverage 187 of 187 public
functions.

## 9. M6, the 2.0.0 release

### 9a. Part 1: the integration and doc tests (2026-12-03)

**The tests.** 1.1.0's `tests/integration.rs` (31 tests) and its crate docs' example (`src/lib.rs`, one doc test) call
the crate as a consumer does, across modules. `tests/integration.tcyr` carries each as a group,
`integration::<Rust name>` and `lib::doc_test_1`, with 1.1.0's reference values and tolerances. It includes the
library through `tests/lib.cyr`, `[lib]`'s modules in the order `dist/bodh.cyr` bundles them. The arguments take the
port's shapes (ADR 0002): a ChunkHistory is a view of its ages, a slice of pairs is `(ptr, n)` of 16-byte records, an
Affect or a CovariationInfo fills the caller's `out`, a struct travels by pointer, and the Big Five scores are an
`f32` array. All 32 groups pass on the first run, with no warning.

**The ledger** (`scripts/rust_test_ledger.py --check`) is complete: of 1.1.0's 422 tests, 421 are carried, 1 is
retired (`bridge::test_correlation_to_determination`, plan D3), and none is deferred or due.

**The surface-parity map.** `scripts/surface_parity.py --write` now records the table it checks in
[`surface-parity.md`](surface-parity.md), so the map outlives `rust-old/`; `--check` fails when the file is stale. Of
1.1.0's 323 public items in 18 modules:
- 156 functions, types and methods map to Cyrius symbols, and two to a decision: `error::Result` is the value-form
  Result, and `correlation_to_determination` is not carried (plan D3);
- the 66 `Serialize` and `Deserialize` derives map to the 33 types' JSON codecs (ADR 0004);
- the 99 `Debug`, `Clone` and `PartialEq` derives, and BodhError's `Error`, map to a decision (plan D11: no `Debug`;
  a member or a code is a word; a struct compares by its fields).

The crate root, `lib.rs`, declares the modules and re-exports `BodhError`, and has no public item of its own.

**A gate that could not fail.** `scripts/gates.sh` ran `surface_parity.py` without `--check`, so the step exited 0
whatever the map held, and its filter (`MISSING|STALE|UNKNOWN`) matched neither the script's `UNMAPPED` lines nor its
`FAILED:` lines. Today's map has no failure, so the gap hid nothing, but the gate did not hold the map. The step
now passes `--check` and shows those lines. Tampers: a stale `surface-parity.md` and a deleted SURFACE entry
(`development::PiagetStage.from_age`) each exit 1.

**Harness:** `20 modules, 0 failing | rows: 282137 ok, 0 failed, 0 measured, 0 pending, 970 accepted`, one line on
ELF, `--bounds`, PE and aarch64, and the 32 new groups pass on all four. `scripts/gates.sh`, with the surface check
enforced: all steps exit 0 (357 s); execution coverage 187 of 187 public functions.

### 9b. Part 2: the example (2026-12-03)

**The program.** `docs/examples/basic.cyr` ports `rust-old/examples/basic.rs`, statement for statement, on the
`[lib]` bundle (`include "dist/bodh.cyr"`), as a consumer builds it. Its six lines print Fitts' law, Hick's law, the
Ebbinghaus curve, a prospect-theory gain and loss, d′ and a Piaget stage. Rust's `.unwrap()` becomes the value, or
the error's message on stderr and exit 1 where Rust panics: with a width of 0 it prints `error: invalid parameter` and
exits 1. Rust's `{x:.p}` is the stdlib's `fmt_float_buf`. The Option's `{:?}` is `Some(Name)` or `None`, from
`from_age`'s −1 for None (ADR 0002 row 4).

**The printer.** Rust's `{x:.p}` rounds the double's exact value half to even. `fmt_float_buf` rounds the once-rounded
product (x − ⌊x⌋) · 10^p half away from zero, so on an exact tie (0.125 at two decimals: Rust `0.12`) or within an ulp
of one the two can differ. They give the same digits for any value clear of a tie, and the example's seven values are
at least 0.03 of a last-digit unit from one. The first model (`emit/example.py`) refuses a value within 10⁻⁶ of a tie,
so a change that brought one closer would stop gen.py instead of passing on a coincidence. Rasayan's example carries
an exact bignum printer for the same `{x:.p}`; here the stdlib's is enough, and the example stays a consumer's
program.

**The expected output** has two readings, as the corpus does:
- **Model 1.** `gen.py` writes `docs/examples/basic.expected` from `emit/example.py`: basic.rs's calls on the first
  model's functions, each modelled line checked against the source text.
- **Model 2.** `validate.py`'s `check_example`, written by a separate agent barred from `emit/`, `gen.py`'s example
  code, `basic.cyr` and `src/`. It parses basic.rs generically (`fn main` alone; each statement a `let` of one bodh
  call on literals, with or without `.unwrap()`, or a `println!` of `{name:.P}` and `{name:?}`; anything else is a
  failure), finds each call's golden row (exactly one, never an error), and formats it exactly with `Fraction`.
  Tampers: a changed digit, an extra statement, an unknown format spec, a changed argument and an `.unwrap()` added
  to `from_age` each fail. Its formatter agrees with `Decimal`'s half-even rounding on 20,000 random doubles at
  precisions 0–24, ties included.

So every value the example prints is a golden row: `development.tsv` gains `PiagetStage::from_age(5.0)` (1,638 →
1,639 rows), the one call no grid reached. The other six were already rows.

**The gate.** `scripts/gates.sh` builds the example on x86_64 ELF, PE (wine) and aarch64 (qemu), one at a time, with
no warning line, and compares each output with `basic.expected` byte for byte. All three were identical on the first
build.

**Harness:** `20 modules, 0 failing | rows: 282138 ok, 0 failed, 0 measured, 0 pending, 970 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (360 s), the example identical on all three
targets; execution coverage 187 of 187 public functions.

### 9c. Part 3: the migration guide and the documents (2026-12-03)

**The migration guide**, `docs/guides/migration-2.0.md`, maps 1.1.0's API onto 2.0.0's in seven sections: getting
the library, the names (the rule, and every struct and enum by module), calls and results, JSON, accuracy, what is
removed, and performance. Every ADR 0002 row, 1 to 22, is cited where it applies. Its facts were checked against the
port, not written from the plan:
- **Snippets:** its seven Cyrius blocks, run in order as one function on `dist/bodh.cyr`, compile warning-free and
  give the values the text states: `fitts_law(256, 4)` 7, `satisfice` Ok(1), `expected_utility` 25,
  `attention_bottleneck` Ok(2) with indices 2 and 1, Cronbach's alpha 0.9474, base-level activation −0.8033, and the
  Affect's JSON `{"valence":0.5,"arousal":-0.25}`. The README's quick start and getting-started's blocks were compiled
  the same way.
- **Claims:** `likert_midpoint(1, 5)` is 3.0, and `a.distance(0)` is NaN (row 20). The stdlib heap starts on first
  use (`alloc` calls `alloc_init`), so the guide asks for no initialization: a JSON round trip with no `alloc_init`
  succeeds. The 48 bench twins take 2.7–23.1 times Rust's time.
- **One trap kept out of the guide:** `println(bdh_err_name(v))` prints a number, since `println` dispatches on the
  callee's `: i64` return type to `println_int`. The guide names an error without printing it.

**The documents.** README, `docs/guides/getting-started.md` and CONTRIBUTING described the Rust crate, or porting it;
they now describe the Cyrius library, its first program and its gates. SECURITY names its supported versions.

**The surface map's constants.** Writing the names section found that `scripts/surface_parity.py` lists no
`pub const` item. 1.1.0 has five, all in decision.rs (`TK92_ALPHA`, `TK92_LAMBDA`, `TK92_GAMMA_GAINS`,
`TK92_GAMMA_LOSSES`, `PROBABILITY_WEIGHTING_MIN_GAMMA`). `src/constants.cyr` ports each as `BDH_DECISION_*`, and
`constants.tsv` checks each value, so nothing was missing from the port, only from the map. The script now lists a
top-level `pub const` and reads `const` symbols from `src/`: 328 items in 18 modules, 0 failures. Tampers: a deleted
entry is UNMAPPED, and a misspelt symbol (`BDH_DECISION_TK92_LAMBDAX`) fails as one `src/` doesn't define. 1.1.0 has
no other public item kind the scanner misses: no `pub static`, `pub use` outside lib.rs, or exported macro.

**Harness:** `20 modules, 0 failing | rows: 282138 ok, 0 failed, 0 measured, 0 pending, 970 accepted`, one line on
ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (275 s); the example identical on all three
targets, surface parity 328 items with 0 failures, the ledger 421 of 422 carried.

### 9d. Part 4: the release, and M6 complete (2026-12-03)

**CI** (`.github/workflows/ci.yml`), after pramana's, with four jobs and no Rust:
- **checks:**
  - `cyrius deps --locked`, fmt, lint (`--exit-with-count`), `doc --check` and vet over every source, probe and
    example;
  - a warning-free build and `distlib --check`;
  - `tests/lib.cyr` against `[lib]`;
  - `cyrius fuzz --poison --bounds`;
  - surface parity and the ledger with `--check`;
  - the two vendor checks, which report "unverified" without the siblings.
- **corpus:** MPFR's self-checks, then `gen.py`. The tree must then be exactly the commit, so every generated source
  and `basic.expected` must be current. Then the digests as recorded, and `validate.py`. The corpus goes to the test
  jobs as an artifact, so `gen.py` and `validate.py` both run before any `cyrius test`.
- **test:** a matrix of x86_64 ELF, bounds-checked ELF, aarch64 (qemu-user) and PE (wine, by a binfmt entry). Each
  runs the whole suite, failing on any `warning:`, and builds and runs the example against `basic.expected` on ELF,
  aarch64 and PE. Execution coverage (`--exec --min 80`) runs on ELF.
- **bench:** every bench builds and runs; its numbers go to the job summary, not a gate.

Every job installs the toolchain from `cyrius.cyml`'s pin through `.github/actions/setup-cyrius`, the one copy of
the installer step, so no YAML names a version. `release.yml` uses the same action, and now also checks the lock and
the bundle before it builds. The Rust workflows were moved into `rust-old/.github/` at M0 step 1, where GitHub never
runs them, so no Rust job remains. They go with `rust-old/`.

**What was checked here.** The three YAML files parse. The checks job's fmt, lint, doc and vet commands, run under
bash as CI runs them, exit 0. Lint's `--exit-with-count` exits 1 on a trailing space or a line past 120 columns, and
`doc --check` exits 1 on an undocumented function, even beside documented files, so each fails its step on a defect. The
`tests/lib.cyr` step and the example step, taken from the YAML and run verbatim, pass, the example identical on ELF,
aarch64 and PE. The release body's extraction finds the `[2.0.0]` section. GitHub's runners themselves are not run
from here: the first push runs them.

**The version.** `VERSION` is 2.0.0, which `cyrius.cyml` reads (`${file:VERSION}`). `cyrius distlib --all`
regenerates `dist/bodh.cyr`, whose only change is its version line, and `cyrius deps --locked` still resolves.
`CHANGELOG.md`'s port section is now `[2.0.0] - 2026-12-03`, under a fresh `[Unreleased]`. It opens with what checks
the port and a **Breaking** section (the language, ADR 0002's shapes, accuracy, what is removed, JSON), each pointing
to the migration guide. The tag is the maintainer's to push.

**A count corrected.** The corpus is 283,108 rows. The port matches 282,138 bit for bit; the other 970 are refusals
the harness accepts only where a row's note names ADR 0002 row 8 (a count at or past 2⁶³) or row 16 (a JSON document
bayan refuses whole). Part 3's README and migration guide said "282,138 rows" for the corpus, and now give both
numbers.

**M6 complete.**

| Deliverable (plan §7) | Where |
|---|---|
| the Rust-test ledger complete | 421 of 422 carried, 1 retired (§9a) |
| the surface-parity diff | `surface-parity.md`, 328 items, 0 failures (§9a, §9c) |
| `docs/benchmarks-rust-v-cyrius.md` | 48 of 48 twins, 2.7–23.1× Rust (M2–M5) |
| `docs/examples/basic.cyr` and its gated `.expected` | identical on three targets, both models agreeing (§9b) |
| `docs/guides/migration-2.0.md` | every ADR 0002 row cited, every snippet compiled (§9c) |
| README and getting-started | rewritten, snippets compiled (§9c) |
| the Rust CI job removed; the Cyrius CI on three targets | above |
| `VERSION` 2.0.0 | above |

**The port, complete.** 20 golden modules, 283,108 rows from two independent models. The port matches 282,138 bit
for bit on x86_64 ELF, `--bounds`, PE and aarch64, and the other 970 are accepted under ADR 0002 rows 8 and 16.
- **Rust tests:** 421 of 1.1.0's 422 carried, 1 retired.
- **Surface:** all 328 public items mapped.
- **Benches:** all 48 twinned.
- **Execution coverage:** 187 of 187 public functions.
- **The example:** 1.1.0's output, byte for byte.

The 2.1 candidates P7 found (ebbinghaus's quotient, `−expm1` for `1 − e^(−x)`, the log-odds route near 0,
`resource_depletion`'s exponent) are in the roadmap.

**Harness, at 2.0.0:** `20 modules, 0 failing | rows: 282138 ok, 0 failed, 0 measured, 0 pending, 970 accepted`, one
line on ELF, `--bounds`, PE and aarch64. `scripts/gates.sh`: all steps exit 0 (303 s), `dist/bodh.cyr` current at
2.0.0, the example identical on three targets, surface parity 328 items, the ledger 421 of 422.

## 10. 2.0.1, P(-1) (2026-12-03)

CLAUDE.md's P(-1) pass over 2.0.0: the gates as the sweep, a benchmark baseline, then four reviews by independent
agents, each given the code and not this session's conclusions, and each finding checked here before acting on it.

**Security** (the JSON readers, the pool, the f32 path, the slice and matrix functions). One real finding. bodh's
refusal of a document nested past 128 containers rested on bayan's `_JP_MAX_DEPTH`, a writable global. With it raised
by other code in the process, a 64,000-level document (128 KB) overflowed the stack (SIGSEGV), and `_bdh_json_num_pos`
lost its recursion bound. Fixed in the pre-pass, which counts containers outside strings and refuses the 129th:
bayan's rule, the same code, on the same documents. Two notes need no change: `_bdh_im_json_nonfinite`, a counter
nothing reads, races under threads, in a vendored file whose change goes upstream; `_bdh_json_name_index` would read a
null name only for an enum that isn't contiguous, and every generated one is. Checked sound:
- the pre-pass's 2n + 32 bound;
- the arena sizes against the document guard, and every claim given back on every path;
- the bump allocator's alignment (its round-up now guarded against a size near 2⁶³);
- the f32 midpoint path under four threads;
- every `*_from_doc` writing `out` only after the whole document reads;
- the writers' reservations;
- the pool's compare-and-swap;
- the matrix shape checks;
- 117,000 fuzzed documents a pass, poisoned and bounds-checked.

**Unreached paths** (null pointers, non-members, null structs, bool words, out-of-range counts, against ADR 0002 rows
8 and 17–22). No wrong result. Doc findings, fixed:
- the L4 stand-in had no `UPSTREAM` marker, and the `scripts/upstream_ledger.py` the plan's §10 promised never existed
  (both now do, and the check also found L3b's bayan half unmarked);
- row 20's general null-struct rule misdescribed `profile_similarity`;
- row 17's list missed the two `typical_age_range` functions;
- four functions lacked `#pure` and one `#must_use`;
- `_bdh_f32_add`'s comment named a caller it doesn't have.

The idiom differences it noted are equivalent and stay:
- two NaN tests;
- the duplicated logistic, which mirrors 1.1.0's two private copies;
- a defensive branch in `_bdh_json_vec_f64`.

**Performance.** Eight changes that keep every bit. Each was first proven in a sandbox copy of `src/`, where the
golden replay gave `282138 ok, 970 accepted`, unchanged, then checked again here:
- **the validators and `_bdh_is_finite` / `_bdh_is_normal`** as integer tests on the f64's bits. The `non_negative`
  and `unit` forms were rewritten here as signed compares, shorter than the reviewer's xor form, which ran past 120
  columns. All nine changed helpers were compared word for word with their 2.0.0 forms on 24 special words and
  2,000,000 random ones, with NaN payloads, subnormals, ±0 and the neighbours of 1.0: 0 mismatches;
- **`_bdh_is_nan`** as `x != x` under `#inline`;
- **`_bdh_clamp01`** as two compares (with constant bounds no NaN branch of `_bdh_max` / `_bdh_min` fires);
- **d′ and c's probits** with their four central Horner folds interleaved, each fold's operations on the same
  operands in the same order;
- **Cronbach's alpha** with two items' variances and two respondents' totals at once, and split-half's inner loop
  bounded by a pointer;
- **`f64_from`** at 15 sites where a count is already refused below 0 (each guard checked here; two are private
  helpers whose every caller refuses n < 2);
- **enum membership** as a range check in attention and memory, written in place rather than as the reviewer's
  helpers in the generated `_data.cyr` files, which `gen.py` would overwrite.

The reviewer's bit-select `_bdh_max0` / `_bdh_min1` measured mixed at the twin level and were not taken. Before and
after, on this machine: 39 of 57 benches faster by more than 3 %, the twins at 2.1–20.1× Rust from 2.7–23.1×
(`docs/benchmarks-rust-v-cyrius.md`, 2.0.1's note). The untouched primitives move ±4 % with their callers' layout.

**External research** (accuracy practice, the model limitations, coverage against R's psych and mirt, the ACT-R
manual, SDT and psychophysics references) went into the roadmap. It corrects three of the old fixes with
measurements, against MPFR at 320–600 bits:
- the decision sums need a compensated dot product (Dot2): a compensated sum of rounded products leaves
  `expected_utility` at 1.9·10¹⁷ ulp, Dot2 at 5.9;
- the IRT fix needs an exact argument: 15.4 → 4.6 ulp;
- the probit's Newton step needs a double-double residual: 4.4 ulp in the centre on a binary64 erfc, ≤ 0.50
  everywhere with one.

It also shows that ACT-R's base level near B = 0 is ill-conditioned (cond ≈ d / |B|), so forward stability, not
1 ulp, is its target.

**Harness, at 2.0.1:** `20 modules, 0 failing | rows: 282138 ok, 0 failed, 0 measured, 0 pending, 970 accepted`, one
line on ELF, `--bounds`, PE and aarch64, as at 2.0.0. `scripts/gates.sh`: all steps exit 0 (607 s at a load average
of 15), with the new conversion-ledger step (12 rows, 14 notes). A first run, made while two other repositories' gates
ran wine at the same time, lost six PE test files to the known flake: exit 0 with no output, as at M5 (§8a). All six
passed alone (392 checks), and the full rerun on a machine free of other gates was clean.

## 11. 2.0.2, bhava's re-pin (2026-12-08)

A patch from a survey of what bhava 3.0 (the Cyrius port of bhava 2.1.0, which pins bodh under its feature
`psychology`) needs from its siblings, each finding re-checked by an independent verifier. Every figure below was
measured here on cyrius 6.7.18. "The bundle-only program" includes `dist/bodh.cyr` and calls nothing in it, built with
`CYRIUS_DCE=1` on x86_64 ELF (`build/sizes/`, not committed); "bhava's program" also calls `base_level_activation` on
ages (10, 100, 1000) at 0.5 and `retrieval_probability(1, 0.5, 0.4)` and checks both results' bits.

**Static data: kimiya 2.0.2's `const` tables.** Re-vendored by `scripts/vendor_crmath.py` from kimiya `2.0.2`
(`a4e70e2`), pramana `2.0.2` (`1b34d37`) and ushma `2.0.1` (`34682f4`), together. The six tables bodh reads are kimiya's
lines byte for byte but the name, word-identical to 2.0.1's arrays (checked word by word), with the 41 scalars
unchanged. Against 2.0.1's vendored code only the table reads and the NaN branches change (checked line by line). A
first, trial re-vendor on kimiya 2.0.2 alone had to strip pramana 2.0.1's and ushma 2.0.0's `&` reads in the script: a
downstream workaround, so it was held back until both siblings fixed them at their sources. Today's script refuses a
copied `&` read and any ushma copy that isn't kimiya's text. The stdlib leaves alone hold 8,968 B of `.bss` and
365,230 B of `.rodata` (bayan's Unicode tables, ledger row —).

| Bundle-only program | 2.0.1 | 2.0.2 |
|---|---|---|
| `.bss` (static data) | 50,224 | 10,320 |
| `.rodata` | 367,149 | 407,027 |
| `.text` | 60,656 | 27,360 |
| file | 479,168 | 446,376 |

With a second vendor's renamed copy of kimiya 2.0.2's `src/mathx_data.cyr` in the same program, `_BDH_CR_EXP_T`,
`_LN_ACC` and `_ATAN_T` equal their copies' addresses, and `.rodata` grows by 13,476 B (to 420,503): the four tables
bodh doesn't read (SC_T, TWOPI, EXPUX_C, EXP10UX_C), not the six it does.

**DCE: no function pointer to a reader.** cycc 6.7.18 seeds every `&f` as a root wherever it sits, so 2.0.1's 38 (14
readers, 19 name functions, `_bdh_json_enum_doc`, the bump allocator's 4) kept the JSON readers and bayan's parser in
every program. Three forms measured, bundle-only `.text`:
- 2.0.1, `&f` at all 38 sites: 60,656 B;
- the cyrius issue's workaround, a closure `|d, c| f(d, c)` at each: 36,904 B. DCE lists the same 2,163 functions dead
  as with the sites zeroed, but cycc does not compact a function that holds a closure literal, so the 38 hosts stay
  (zeroing the 4 bump closures, the 19 name closures or the 15 reader closures takes 656, 5,536 and 4,360 B off);
- direct calls (2.0.2): each reader opens, reads and closes itself, and an enum fills its name table itself:
  27,360 B. The bump allocator's 4 `&f` stay, bayan's Allocator interface needs them: 1,000 B over zeroing them too.

bhava's program: `.text` 101,208 → 71,944 B (with the t^(-1/2) path's code), `.bss` 50,224 → 10,320 B, file 520,128 →
491,432.

**base_level_activation at d = 0.5.** `_bdh_cr_rsqrt` (`src/mathx.cyr`, ADR 0003's 2.0.2 amendment). `cr_verify.py`'s
`rsqrt` sections, 1,033,545 arguments a target: every binade with the subnormals (700,000 + 30,000), the powers of 2,
u within 3,000 ulps of 1, 2 and 4 and those scaled across the range, the 137,428 arguments (of 300,000 drawn in
[1, 4), and those scaled) whose candidate RN(1/RN(√u)) is not the correctly rounded value, exact squares' reciprocals,
and ACT-R ages in seconds. On x86_64 ELF, PE and aarch64: 0 mismatches against MPFR, 0 differences from
`_bdh_cr_pow(t, -0.5)`, 0 mismatches on the exact path forced on 100,015, and the same bits on all three. Tamper checks: a carry dropped from the integer product passes `cr_verify`
(it decides only within about 2^-106 of a midpoint) and fails `tests/mathx.tcyr`'s modular check (199,981 of 200,000
products); the filter's tolerance widened fails 8,221 arguments; the upper midpoint moved fails 1,265 on the forced
exact path. One more mutant, the lower midpoint's half gap at y = 1/2, is equivalent: r > 1/2 never steps below it.

Timing (`build/rsq/`, 10⁶ calls, load average about 10): pow(20, −0.5) 152 ns, `_bdh_cr_rsqrt(20)` 66 ns, one exact
comparison 29 ns, ln 59 ns. `memory/base_level_activation` (5 ages at 0.5), four interleaved runs against 2.0.1 at load
average 5: 775–786 → 439–449 ns.

**The corpus.** bhava's memory, cognition and psychometrics calls are noted rows, each family on its own seed so the
grids' seeded rows don't move: 2.0.1's rows are all still there, inputs and outputs identical (keyed by fn and
inputs), and 210 are new; 3 of the 213 noted rows were already in the grids and gain the note. The replay: 282,348
ok, 0 failed, 970 accepted.

## 12. 2.1.0, cyrius 6.7.24 and `1 − e^(−x)` (2026-12-24)

The pin moves from cyrius 6.7.18 to 6.7.24 (ganita 1.2.15 → 1.5.1, bayan 1.11.1 → 1.11.7), which carries the fix for
every row of the conversion ledger, so each stand-in goes ([`issues/README.md`](issues/README.md)). Two functions take
their `1 − e^(−x)` from expm1 (ADR 0005). Everything here is measured on cyrius 6.7.24, with 6.7.18's baseline taken
from an untouched copy of 2.0.2 on the same day.

**The stand-ins, retired with no value moved.** The primitives are ganita's `ganita_f64_<f>_cr`; `max`, `min`, `clamp`,
`usize as f64`, the saturating add and the f64 constants the stdlib's; the JSON printers bayan's; the f32 parse
cyrius's `f32_parse_n`; a list past 32 saliences sorts through `sort_stable_words`; copies are `memcpy`. The corpus
shows it: but for the two functions below, every one of 2.0.2's 283,318 rows is still there with its inputs and value,
and every row 2.0.2 matched bit for bit still matches.

`cr_verify.py` now sweeps the pin's own functions, expm1 among them, and recomputes the thresholds where ganita's exp,
expm1 and tanh switch path. The full run takes 10,052,824 arguments a target through the eight functions and
`_bdh_cr_rsqrt` (expm1 1,271,052 of them): 0 mismatches against MPFR on x86_64 ELF, PE and aarch64, the same bits and
flags on all three, and 0 mismatches with the accurate path forced on about 100,000 arguments a function.

**What a JSON document may hold.** One thing more than before: a repeated key in a member serde_json skips, which bayan
1.11.1 refused and an option of 1.11.7 leaves to the reader. 42 golden rows, three for each of 14 struct readers, move
from "accepted refusals" to a match, and none moves the other way. A number past f64's range there read in 2.0.2 too,
and still does, by bayan's other option. A lone surrogate escape and nesting past 128 levels stay ADR 0002 row 16.

A string there that is not UTF-8 read in 2.0.2 as well: bayan 1.11.1 passed the bytes on. bayan refuses one anywhere
since 1.11.2 (its ADR 0015), so the reader parses such a document a second time, from a copy with those bytes marked,
and refuses a marked string only where serde_json reads it (ADR 0004). Outside the corpus, 1,100,000 generated documents
for five readers, over a quarter of them not UTF-8, give model 1's answer. 2.0.2 read the first 200,000 of them the same
but for 1,717 it refused, each with a repeated key.

| The tree's memory, in bytes per byte of text | Measured |
|---|---|
| nested empty arrays, `[[[…]]]` | 40 |
| a wide array of empty arrays, `[[],[],…]` | 37 |
| `[[0],[0],…]` | 34 |
| a wide array of digits, `[0,0,…]` | 28 |

The arena starts at 24 times the text and doubles while bayan runs out, so each of these reads within two claims.

**`1 − e^(−x)`, rounded once.** `burnout_risk` and `asch_conformity` compute `0 − expm1(−x)`. Both oracle models were
rewritten, apart: gen.py on MPFR's expm1, validate.py on a series and Python's decimal arithmetic. No other function's
value moved.

| | `burnout_risk` | `asch_conformity` |
|---|---|---|
| golden rows | 4,706 | 590 |
| moved | 275 | 47 |
| … nearer their true value / farther | 256 / 19 | 43 / 4 |
| the moved rows' largest error, before → after | 9.0·10¹⁵ → 1.21 ulp | 8.9·10¹⁵ → 1.18 ulp |
| P7, a study's range, before → after | 2.66·10⁴ → 1.70 ulp | 2.29 → 1.71 ulp |
| P7, the sweep to 10⁻²⁹⁷ | every bit lost → 0.45 ulp | every bit lost → 0.65 ulp |

"9·10¹⁵ ulp" is a result of 0 where the true value is a normal number. The 23 rows that moved away had had two
roundings cancel: they went from at most 0.5 ulp to at most 1.1. 24 of `burnout_risk`'s rows stay past 2 ulp, all with
a product `i · d` that is subnormal, 0 or infinite before the division by r (ADR 0005).

Published values hold the change from outside: `1 − 1/e` is OEIS A068996's, 0.6321205588285576784…, and at an exposure
of 2⁻³⁰ the risk is 2⁻³⁰ − 2⁻⁶¹, the double nearest `x − x²/2` (`tests/stress.tcyr`, `tests/social.tcyr`).

**Sizes** (x86_64 ELF, `CYRIUS_DCE=1`; the programs are §11's):

| Program | | 2.0.2, cyrius 6.7.18 | 2.1.0, cyrius 6.7.24 |
|---|---|---|---|
| the scaffold, `src/main.cyr` | file | 403,240 | 16,888 |
| bundle-only | `.text` | 27,360 | 13,576 |
| | file | 446,376 | 16,816 |
| bhava's program | `.text` | 71,944 | 47,400 |
| | file | 491,432 | 83,120 |

6.7.18 kept bayan's Unicode tables, 365,230 B, in every program that named bayan (ledger row —); bayan carries small
tables of its own since 1.11.2, and cyrius 6.7.21 drops the globals and tables only dead code uses.

**The probes** (`scripts/probes/run.sh`), on x86_64 ELF, PE and aarch64: P1's 14 shapes pass; P2's 1,000,000 f32 pairs
match binary32; P3 runs `bdh_attention_bottleneck` over 100,000 lists (4,730,589 keys) and every order is the stable
model's; P8's one-function and eight-function programs run, 45,944 and 118,256 B on ELF. The small-struct `Result`
repro no longer builds: cyrius 6.7.21 refuses it.

**The gates.** The harness gives one line on ELF, `--bounds`, PE and aarch64: `20 modules, 0 failing | rows: 285370 ok,
0 failed, 0 measured, 0 pending, 928 accepted`. Every step of the CI workflow exits 0 without a warning: 24 test files
(1,297 checks beside the harness, on four builds), coverage 187 of 187 functions executed, and model 2 re-deriving
every row.

## 13. 2.1.1, three laws below 1 ulp (2026-12-31)

kiran holds every function below 1 ulp and found three of bodh's past it, near W = 2D by any number of ulps
([issue](issues/archived/2026-12-30-kiran-three-laws-beyond-one-ulp.md)). `src/mathx.cyr` has two helpers for them,
`_bdh_log2_quotient` and `_bdh_exp_neg_quotient` (ADR 0005), which keep what the quotient's rounding drops. Both oracle
models were rewritten, apart: gen.py in the same f64 operations with MPFR's expm1, validate.py on exact rationals, with
its own expm1. They agree on every row, and the port matched both on the first replay.

| | `fitts_law` | `hicks_law` | `ebbinghaus_forgetting` |
|---|---|---|---|
| golden rows, 2.1.0 → now | 886 → 1,192 | 656 → 756 | 937 → 1,237 |
| moved, of 2.1.0's | 160 | 113 | 91 |
| … nearer their true value / farther / ±∞ before | 54 / 0 / 106 | 112 / 1 / 0 | 90 / 1 / 0 |
| the moved rows' largest error, before → after | 2.6·10¹² → 0.50 ulp | 1.27 → 0.50 ulp | 228 → 0.60 ulp |
| P7, a study's range, before → after | 968 → 0.52 ulp | 1.28 → 0.50 ulp | 473 → 0.73 ulp |
| P7, the sweep near 0 | 1.3·10¹⁵ → 0.50 ulp | — | — |

- **The new rows**, on random streams of their own so that no older row changes: 2D from a quarter off W to one ulp;
  a `b` whose product is subnormal; t / S from 0 to 760 at any S.
- **The gate**: `validate.py` holds each of the three's golden rows below 1 ulp from the exact value, which it takes from
  Python's decimal arithmetic at 60 digits, MPFR aside.
- **The `_full` forms** add or multiply once more. 539 of their 11,223 rows move. `fitts_law_full` stays as conditioned
  as a + b · ID is, and `ebbinghaus_forgetting_full` loses what a subnormal retention loses before the strength
  multiplies it.

