# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.1.1] - 2026-12-31 — Fitts', Hick's and Ebbinghaus' laws below 1 ulp

kiran, porting its component for how somebody thinks, holds every function below 1 ulp from the exact value and found
three of bodh's past it. No public name, signature or check order changes, and bhava calls none of the three.

### Changed

- **`bdh_fitts_law`, `bdh_hicks_law` and `bdh_ebbinghaus_forgetting` keep what a rounding dropped** (ADR 0005, ADR 0002
  row 24). Each rounded a quotient or a logarithm that a later step magnifies.
  - **Fitts**: the index near W = 2D was only its quotient's rounding error, off by any number of ulps. For D = 1.5 and W
    one ulp above 3 it is −2.1356·10⁻¹⁶ bits, where 2.1.0 gave −1.6017·10⁻¹⁶. Within 0.6 ulp now at every D and W. Over a
    study's range: 968 → 0.52 ulp.
  - **Fitts, `Ok(±∞)`**: a 2D past the largest f64, or a 2D / W past the least or the largest, gives its logarithm:
    D = 10³⁰⁰ and W = 10⁻³⁰⁰ are 1,994.16 bits, where 2.1.0 gave infinity.
  - **Ebbinghaus**: exp magnified the quotient's rounding by t / S, up to 502 ulp. At most 0.75 ulp now, and 0.88 for a
    subnormal retention. Where t is an exact multiple of S it stays the correctly rounded value. Over a study's range:
    473 → 0.73 ulp.
  - **Hick**: two roundings, 1.28 ulp, are one: 0.50.
  - 364 of the three functions' 2,479 golden rows move: 256 nearer their true value, 106 from ±∞ to a number, and 2
    farther, to 0.60 ulp at most. The `_full` forms take them along, and 539 of their 11,223 rows move. No other
    function's value moves.

### Added

- **A gate at 1 ulp**: `validate.py` holds every golden row of the three below 1 ulp from the exact value, by Python's
  decimal arithmetic at 60 digits. 706 golden rows where they were worst: 2D next to W, t / S from 0 to 760 at any S, and
  slopes so small that the time is subnormal.
- **Tests and benches** at arguments whose logarithm is no whole number, or whose quotient has a remainder.

### Performance

- 2.1.0's sources and 2.1.1's in alternation, six rounds, the fastest, at a load average of 18 to 23:
  `bdh_ebbinghaus_forgetting(10, 3)` 72 → 149 ns and (1, 2) 74 → 108; `bdh_hicks_law(7, 0.155)` 142 → 174 and (8, 1) 41 →
  43; `bdh_fitts_law(256, 5)` 149 → 144 and (256, 4) 45 → 40.

## [2.1.0] - 2026-12-24 — cyrius 6.7.24, every stand-in retired, and `1 − e^(−x)`

The toolchain moves from cyrius 6.7.18 to 6.7.24, whose stdlib (with ganita 1.5.1 and bayan 1.11.7) has every fix bodh
was waiting for, so each stand-in it carried for one is gone. It is also the first release of the 2.1 line, which alone
may change outputs: two functions keep the bits that a cancellation took. No public name, signature or check order
changes. A consumer that builds with bodh's bundle needs cyrius 6.7.23 or later (`f32_parse_n`), and `cyrius deps`
vendors two more stdlib leaves, `ganita` and `sort`.

### Changed

- **`bdh_burnout_risk` and `bdh_asch_conformity` round their `1 − e^(−x)` once** (ADR 0005, ADR 0002 row 23). Each
  computed e^(−x), rounded it, then subtracted it from 1, so a small x lost its bits, all of them below 2⁻⁵³. Now each
  is `0 − expm1(−x)` with ganita's correctly rounded expm1.
  - A burnout risk at an exposure of 2⁻⁶⁰ is 2⁻⁶⁰, where 2.0 gave 0. At an exposure of 0 it is still +0.
  - Against the true value (probe P7), over a study's range of inputs: `burnout_risk` 2.66·10⁴ → 1.70 ulp,
    `asch_conformity` 2.29 → 1.71 ulp. For x = 10⁻¹ down to 10⁻²⁹⁷: 0.45 and 0.65 ulp.
  - 322 of the two functions' 5,296 golden rows move, 299 of them nearer their true value. The other 23, where 2.0's
    two roundings happened to cancel, go from at most 0.5 ulp to at most 1.1. No other function's value moves: every
    other row has 2.0.2's inputs and value.
  - bhava 3.0 calls neither function, so its golden rows are untouched.
- **A JSON document reads in one more case, as serde_json reads it** (ADR 0002 row 16). A key repeated in a member the
  type doesn't have, or a key of no field given twice, no longer refuses the document: 42 golden rows, three for each of
  14 struct readers, move from an accepted refusal to a match, and none moves the other way. Nesting past 128 levels and
  a lone surrogate escape still refuse a document anywhere, as bayan does.
- **cyrius 6.7.24** (`cyrius.cyml`, `cyrius.lock`, `lib/`).
- **The conversion ledger is empty** (`docs/development/issues/README.md`). Its twelve gaps, L1 to L9 and bayan's
  Unicode tables, are closed upstream and in the pin. Their addenda are in `docs/development/issues/archived/`, each
  with a note on what closed it. `scripts/upstream_ledger.py --check` now holds every retired row's fix against the pin,
  and fails if one is missing, if a marker is left in `src/`, or if the owning issue is open again.
- **CI installs the toolchain from a downloaded script.** The setup action piped `curl` into `sh`, which runs half a
  script when the connection drops; it now downloads the installer whole, with retries, then runs it.
- **The LICENSE notice now says version 3 only**, as the manifest always did. `CLAUDE.md` and `CONTRIBUTING.md` say
  GPL-3.0-only too.

### Added

- **ADR 0005**, the accuracy rule of the 2.1 line: remove every rounding that a later step magnifies, hold a
  well-conditioned function at ≤ 2 ulp, and an ill-conditioned one at k·cond·u.
- **Tests:** the two functions near 0 against values from outside the repository (1 − 1/e is OEIS A068996's; x − x²/2 at
  2⁻³⁰); what a skipped JSON member may hold; a string that is not UTF-8, skipped and read; a document whose tree
  outgrows its first arena; a string builder that can't grow; `bdh_attention_bottleneck` on lists of 30 to 1,000, heavy
  with ties. 2,980 golden rows for expm1.
- **`cr_verify.py` sweeps expm1** and the pin's own primitives (`lib/ganita.cyr`) instead of a vendored copy:
  10,052,824 arguments a target, 0 mismatches against MPFR on x86_64, aarch64 and Windows.

### Removed

- **The stand-ins**, with no value moved by any of them:
  - `src/crmath.cyr`, `src/crmath_data.cyr` and `scripts/vendor_crmath.py`: the transcendentals are ganita's correctly
    rounded tier, `ganita_f64_<f>_cr`, from the same sources (ADR 0003's amendment);
  - `src/fmtf.cyr`, `src/fmtf32.cyr` and `scripts/vendor_fmtf.py`: the JSON number printers are bayan's (ADR 0004's
    amendment);
  - in `src/json.cyr`, the pre-pass over the text, the document-size guard, the f32 reader's midpoint step and the
    writers' reservation;
  - `_bdh_max`, `_bdh_min`, `_bdh_clamp`, `_bdh_u64_to_f64`, `_bdh_usize_sat_add`, `_bdh_copy_words`, the
    `_BDH_F64_*` constants and `attention_bottleneck`'s merge sort: the stdlib's now.

  All of them were private (`_bdh_*`). A program that called one anyway finds the public form in ganita, bayan or the
  stdlib.

### Performance

- **Speed** (2.0.2 on cyrius 6.7.18 against 2.1.0, run in alternation on a loaded machine, each figure the fastest of 21
  to 51 rounds; `docs/benchmarks-rust-v-cyrius.md`). All 48 twins of 1.1.0's benches are faster, a median of 0.69 times
  2.0.2's time, from 0.50 (`prospect_theory_value`, 373 → 185 ns) to 0.89 (`attentional_blink`, 66 → 58 ns).
  `burnout_risk` 126 → 105 ns, `asch_conformity` 139 → 106. The JSON readers and writers gain more: an f64's text
  3,604 → 1,520 ns, reading an f64 2,496 → 889, a four-field struct 9,549 → 4,692.
- **Size** (x86_64 ELF, `CYRIUS_DCE=1`). A program that includes `dist/bodh.cyr` and calls nothing in it: 446,376 →
  16,816 B. With bhava's two memory calls: 491,432 → 83,120 B. Most of it is bayan's Unicode tables, 365,230 B, which
  cyrius 6.7.18 kept in every program that named bayan. `dist/bodh.cyr` itself is 6,951 lines, from 10,436.

### Fixed

- **Docs that had gone stale:** the migration guide on what dead-code elimination keeps; `CLAUDE.md`'s toolchain
  workarounds, all three fixed by 6.7.24; ADR 0002 on a struct in a `Result`, which cyrius 6.7.21 refuses at compile
  time; row counts in `scripts/golden/README.md`; bhava's pin, 2.0.2.
- **Probes:** P3 runs `bdh_attention_bottleneck` itself, not a copy of a sort it no longer has; P7 takes the true value
  of `1 − e^(−x)` from expm1 (at 256 bits the subtraction is 0 below 2⁻²⁵⁶); P8 calls bodh's own functions; the
  small-struct check reads a compile-time refusal as such.

## [2.0.2] - 2026-12-08 — for bhava's re-pin

A patch for bhava 3.0, the Cyrius port of bhava 2.1.0, which pins bodh under its `psychology` feature and re-pins this
release. No public API changes, and every 2.0.1 golden row keeps its bits: the corpus is 282,348 rows ok (210 of them
new) and 970 accepted on x86_64 ELF, PE and aarch64. What bhava does at its re-pin is under **For bhava's re-pin**, at
the end.

### Changed

- **The correctly rounded primitives come from kimiya 2.0.2, pramana 2.0.2 and ushma 2.0.1** (`src/crmath.cyr`,
  `src/crmath_data.cyr`; ADR 0003's 2026-12-08 amendment). The three tags move together: `scripts/vendor_crmath.py`
  copies from kimiya's tag `2.0.2` (`a4e70e2`), pramana's `2.0.2` (`1b34d37`) and ushma's `2.0.1` (`34682f4`), and
  gathers kimiya's `const` items with its `var`s. Each fix is the sibling's own, from its tag: the script patches no
  sibling's code. It refuses any copied `&` read of a const table, and any ushma copy of a kimiya helper or table that
  differs from kimiya's text. Against today's tags both checks pass with nothing to refuse: 65 functions, 47 tables
  and constants.
  - **The tables are `const` string literals.** The six tables bodh reads (exp's and ln's, and atan2's for
    `BdhAffect_angle`: 39,872 B) are each kimiya's line byte for byte, with only the name renamed; the 41 scalars stay
    `var`s. A const has no storage. The compiler counts no string literal as static data and stores identical literals
    once, so a program that also holds bhava's or another sibling's copy of kimiya 2.0.2's tables stores the bytes
    once. Measured on cyrius 6.7.18, x86_64 ELF, with a program that includes only `dist/bodh.cyr` and its stdlib
    leaves: static data (`.bss`) **50,224 → 10,320 B**, with the tables as 39,878 B of `.rodata`. With a second
    vendor's renamed copy of kimiya 2.0.2's tables in the same program, the six tables bodh shares resolve to the same
    addresses, and `.rodata` grows only by the four that bodh lacks (13,476 B). The words are 2.0.1's arrays', checked
    word by word.
  - **A signaling NaN gives a quiet NaN.** Every NaN branch bodh vendors now returns `x + x` (`x + y` for pow and
    atan2), as glibc does, keeping the NaN's sign and payload: kimiya's exp, ln, pow and atan2, pramana's log1p and
    log2, and ushma's tanh. `pow(sNaN, ±0)` and `pow(+1, sNaN)` are a quiet NaN, no longer 1, and atan2 of two NaNs
    keeps the hardware's pick. No golden row passes a signaling NaN to a primitive, the harness matches any NaN, and
    nothing in bodh relied on the old bits. Against 2.0.1's vendored code, nothing changes but the table reads and
    these NaN branches (checked line by line), so every non-NaN result keeps its bits. `cr_verify.py`'s full run
    agrees: 7,748,227 arguments a target over the seven vendored functions, 0 mismatches against MPFR on x86_64 ELF,
    PE and aarch64, the same bits on all three.
- **No function pointer keeps the JSON readers alive.** This touches `src/json.cyr` and the twelve modules with a
  reader. Dead-code elimination in cyrius 6.7.18 keeps every function whose address is taken, even when only a dead
  function takes it (cyrius issue `2026-12-07-dce-roots-an-address-taken-in-a-dead-fn`, open). 2.0.1 took 38: 14
  readers, 19 name functions, the enum reader and the bump allocator's 4. So every program that included bodh kept
  about 33 KB of JSON code. Now each `Bdh<Type>_from_json` and `bdh_<enum>_from_json` opens the document, calls its
  reader and closes it directly. An enum fills its name table from its name function and calls the new
  `_bdh_json_read_unit`. `_bdh_json_decode` and `_bdh_json_read_enum` keep their pointer forms for the tests and the
  fuzzer. Every document reads as before (the corpus's JSON rows, `tests/json.tcyr`, the fuzzer).
  - Measured on x86_64 ELF, with a program that includes `dist/bodh.cyr` and calls nothing in it: `.text` **60,656 →
    27,360 B**; the stdlib leaves alone are 24,736. Of the 2,624 B that stay, 1,000 B are the bump allocator's four
    callbacks, whose addresses bayan's Allocator interface needs. PE and aarch64 replace dead code with NOPs, so their
    files keep their size.
  - The issue's workaround, a closure in place of `&f`, measured 36,904 B: cycc keeps any function that holds a
    closure literal uncompacted, so the 38 functions holding one stayed. Direct calls need neither the workaround nor
    a ledger row.
- **bhava's call shapes in the corpus** (port plan §2 item 8, now closed). 213 rows carry a `bhava: <call>` note, 210
  of them new: bhava 2.1.0's doc examples, tests and bench, then seeded calls of the same shape, each on its own seed
  so the grids' seeded rows are unchanged. By call:
  - `base_level_activation`, 65: ages in seconds, decay 0.5;
  - `retrieval_probability`, 63: noise 0.4, finite inputs;
  - `cognitive_load`, 41;
  - `trait_reliability`, 44: `cronbachs_alpha` on f32 matrices.

  bhava applies no arithmetic before these calls. Every 2.0.1 row is still there with its outputs: memory 21,192 →
  21,318 rows, cognition 15,018 → 15,059, psychometrics 11,027 → 11,070. `validate.py` checks each note's call and
  shape and requires every call. The emotion and social rows, from 2.0.0, now name the calls as bhava 2.1.0 makes
  them, unchanged since 2.0.0.

### Performance

- **`base_level_activation` at decay 0.5**, ACT-R's default and bhava's every call, computes each term as a correctly
  rounded t^(-1/2), `_bdh_cr_rsqrt` (`src/mathx.cyr`), where it called `pow(t, -0.5)`. A correctly rounded value is
  unique, so the bits are pow's. The function's comment gives the argument:
  - a candidate RN(1/RN(√u)) on the exponent-reduced u in [1, 4);
  - a filter on the residual 1 − y²u, computed from error-free products to within 2^-46 ulps;
  - an exact integer test of the neighbouring midpoints wherever the filter can't decide.

  Checked:
  - `cr_verify.py`'s `rsqrt`, full: 1,033,545 arguments a target against MPFR and against `_bdh_cr_pow(t, -0.5)`, 0
    mismatches and 0 differences on x86_64 ELF, PE and aarch64, with the same bits on all three. The arguments include every binade, the subnormals, the
    137,428 whose candidate is wrong, and the exact path forced on 100,015.
  - The corpus's 92 rows at decay 0.5, at 0 ulp.
  - `tests/mathx.tcyr`: the integer product over its whole domain, modulo three primes. A dropped carry fails it,
    which `cr_verify.py` can't see (a low limb decides only within about 2^-106 of a midpoint); a widened filter or a
    moved midpoint fails `cr_verify.py`.

  `memory/base_level_activation` (5 ages): **775–786 → 439–449 ns** (1.76×; four interleaved runs against 2.0.1,
  load average 5), from 10.3× Rust 1.1.0's 76.35 ns to 5.8×. One t^(-1/2) takes 66 ns, against 152 ns for pow.
- **The JSON readers** call their reader directly, one indirect call fewer: no measurable change. Medians of four
  interleaved runs against 2.0.1 (load average 10–24): `BdhAffect_from_json` 4.49 → 4.54 µs,
  `bdh_basic_emotion_from_json` 1.12 → 1.13 µs.

### Fixed

- **The upstream ledger's gate** (`scripts/upstream_ledger.py --check`) failed on 2.0.1's tree. On 2026-12-07 ganita
  1.3.0 and bayan 1.11.2 closed and archived five of bodh's issues: L1, L3, L3b's bayan half, L7, and bayan's Unicode
  tables. Neither release is in the cyrius 6.7.18 pin, which carries ganita 1.2.15 and bayan 1.11.1, so the stand-ins
  stay. `docs/development/issues/README.md` lists the five under "Closed upstream, not in the pin". The script checks
  each row against `lib/<repo>.cyr`'s version and fails once the pin carries the fix. L1's note in the vendored files
  says so.
- **Docs.**
  - The migration guide said "Dead-code elimination keeps only what a program calls", which is false at 6.7.18. It
    now says what stays (globals, and any function whose address is taken), with 2.0.2's numbers.
  - CLAUDE.md, the README and `state.md` name bhava 3.0 as a consumer: it pins this port under its `psychology`
    feature.
  - The roadmap notes that two of its changes reach bhava's calls: 2.1 wave a (`retrieval_probability`, and the base
    level near B = 0, 7.0·10⁹ → 8.6·10⁸ ulp) and 2.4's deprecations. Its new consumer rule asks that such changes
    ship opt-in or be announced to bhava first.

### For bhava's re-pin

- Re-pin bodh to tag `2.0.2` and re-vendor `lib/bodh.cyr`. Nothing at the call sites changes: the names, signatures
  and check order are the same, and so is every non-NaN result's bits.
- bodh's static data in a psychology build falls by 39,904 B (50,224 → 10,320 B, ELF). The saving across the two
  libraries needs bhava's own kimiya tables in kimiya 2.0.2's `const` form, copied byte for byte. Then exp's and ln's
  four tables (33,512 B) are stored once between bhava and bodh. atan2's two (6,360 B, read only by
  `BdhAffect_angle`) are shared with any sibling that vendors kimiya's atan2.
- bhava's own NaN handling around bodh's calls is unaffected: bodh's primitives now quiet a signaling NaN, as glibc
  does.
- bhava's `psychology/base_level_activation` twin (5 ages, decay 0.5) should drop as bodh's own twin does
  (bodh's: 775 → 439 ns).

## [2.0.1] - 2026-12-03 — P(-1) hardening

A P(-1) pass over 2.0.0 (CLAUDE.md): a security review, a review of every path the golden corpus can't reach, a
performance review and external research, each by an independent reviewer and each finding checked here. It found no
wrong result and no crash from any input bodh's API can be handed. Every golden row is bit for bit as in 2.0.0, and no
API changes.

### Security

- **The JSON readers bound their own nesting depth** (`src/json.cyr`). Their refusal of a document nested past 128
  containers rested on bayan's `_JP_MAX_DEPTH`, a writable global. Code elsewhere in the process that raised it
  removed the refusal, and a deep enough document then overflowed the stack: 64,000 levels, a 128 KB document, ended
  the process with SIGSEGV. The pre-pass now counts open containers outside strings and refuses the 129th, bayan's own
  rule, whatever the global says. Every document is read or refused as before. `tests/json.tcyr` checks 128 and 129
  levels under bayan's cap and with it raised to 10⁸, and the 64,000-level document; with the bound lifted the test
  fails, then crashes.

### Performance

Eight changes, each result bit for bit as before (the golden corpus on three targets; the changed helpers compared
word for word on 2,000,000 random and every special f64). The twins run at **2.1–20.1× Rust, from 2.7–23.1×**, and 39
of 57 benches are faster by more than 3 % (`docs/benchmarks-rust-v-cyrius.md`):
- the validators, `_bdh_is_finite` and `_bdh_is_normal` test the f64's bits as integers, and `_bdh_is_nan` is
  `x != x` under `#inline`: `rescorla_wagner` 21 → 15 ns, `cognitive_load` 55 → 41, `posner_cueing_rt` 21 → 16;
- d′ and c run their two probits' four Horner folds side by side, each fold's operations unchanged: d′ 121 → 68 ns,
  c 125 → 71;
- Cronbach's alpha takes two items' variances and two respondents' totals at once, and split-half's inner loop is
  bounded by a pointer: alpha 657 → 528 ns, split-half (10 × 50) 1,836 → 1,691;
- `_bdh_clamp01` is two compares (12 → 5 ns); a count already known non-negative converts with `f64_from` (hicks_law
  26 → 22 ns); enum membership is a range check in attention and memory, as everywhere else (visual_search_rt 25 →
  16 ns, with the validators).

### Fixed

- **Upstream markers.** The stand-ins for ledger L4 (the stable sort in `attention_bottleneck`) and L3b's bayan half
  (`_bdh_json_num_text`) carry their `UPSTREAM` notes. The port plan's `scripts/upstream_ledger.py --check`, which
  never existed, now does: every note in `src/` must name a row of the ledger in `docs/development/issues/README.md`,
  and every row must have a note. It runs in `scripts/gates.sh` and CI.
- **Attributes:** `#pure` on `bdh_coping_effectiveness`, `_bdh_f32_add`, `_bdh_f32_sub` and `_bdh_powi`, and
  `#must_use` on `_bdh_json_num_text`.
- **The bump allocator** (`src/pool.cyr`) tests a size against the room before rounding it up, so a size near 2⁶³
  can't wrap; bayan's requests never come near it.
- **Docs:**
  - [ADR 0002](docs/adr/0002-port-api-divergences.md) row 17 lists both `typical_age_range` functions among those
    that refuse a non-member.
  - Row 20's general null-struct rule now covers only the functions it doesn't list, since `profile_similarity` gives
    NaN for a null profile, its listed value. The migration guide says the same.
  - `_bdh_f32_add`'s comment no longer claims `score_dimension` calls it.

### Changed

- **Upstream issues filed** (`docs/development/issues/README.md`): bodh's twelve addenda are appended to their owning
  issues in cyrius, ganita and bayan. Each issue was checked first: still open, and no bodh section, so none is a
  duplicate. The ten drafted at M0 and M1 were brought to 2.0.0's state, and L5 and L6, stand-ins bodh carried
  without a draft, got theirs.
- **The roadmap** (`docs/development/roadmap.md`) drops the finished port and plans the 2.x lines:
  - 2.0.x upkeep, with the upstream requests 2.1 needs;
  - 2.1 accuracy, in four waves by dependency;
  - 2.2 measurement and player modelling;
  - 2.3 decision and learning dynamics;
  - 2.4 affect and social, where the known model limitations become new functions;
  - 3.0, which removes what those deprecate.

  The external review corrects three of the old roadmap's fixes with measurements: the decision sums need a
  compensated dot product, the IRT fix needs an exact argument, and the probit's Newton step needs a double-double
  residual.

## [2.0.0] - 2026-12-03 — the Cyrius port

bodh 2.0.0 is the Rust crate 1.1.0 ported to Cyrius under the [port plan](docs/development/bodh-port-plan.md). It has
every model, default, constant and validation rule of 1.1.0, in 1.1.0's operation order and check order, and every
transcendental correctly rounded, so it gives the same bits on every target. Rust 1.1.0 was the functional spec,
frozen in `rust-old/`; the oracle is Python with MPFR, and no Rust runs in the tooling
([ADR 0001](docs/adr/0001-cyrius-port-with-python-oracle.md)). The port is checked against 1.1.0 by:
- **Golden rows:** 283,108 from two independent Python models, replayed on x86_64 ELF, PE and aarch64: 282,138 bit
  for bit, and 970 refusals ADR 0002 rows 8 and 16 record (a count at or past 2⁶³, a JSON document refused whole).
- **Rust tests:** 421 of 1.1.0's 422, carried; the one retired tested the removed `correlation_to_determination`.
- **Public surface:** all 328 public items mapped (`docs/development/surface-parity.md`).
- **Benches:** all 48 twinned, at 2.7–23.1 times Rust's time (`docs/benchmarks-rust-v-cyrius.md`).
- **The example:** its output is 1.1.0's, byte for byte.

The Rust crate stays at 1.1.0 and gets no further releases.

### Breaking

- **The language.** bodh is a Cyrius library: a `[deps.bodh]` entry and `include "lib/bodh.cyr"`, in place of the
  Cargo crate. The [migration guide](docs/guides/migration-2.0.md) maps every part of 1.1.0's API onto 2.0.0's.
- **The API shapes** ([ADR 0002](docs/adr/0002-port-api-divergences.md), rows 1–22):
  - errors are `BDH_ERR_*` codes in a value-form `Result`, with no message;
  - struct and tuple results fill the caller's `out`;
  - `None` is −1;
  - slices are a pointer and a count, checked first;
  - the item matrices are flat f32;
  - names carry the `bdh` prefix.
- **Accuracy.** Every transcendental is correctly rounded
  ([ADR 0003](docs/adr/0003-correct-rounding-is-the-accuracy-target.md)), so results can differ from 1.1.0's in the
  last bit wherever the host's libm misrounded; `spaced_repetition_interval` uses `pow` where 1.1.0 used `powi`.
- **Removed:** `bridge::correlation_to_determination` (use `bdh_correlation_effect_size`); the Cargo features and the
  `no_std` build (one bundle); derived `Debug` (`bdh_<enum>_name`).
- **JSON** is serde_json's text, byte for byte ([ADR 0004](docs/adr/0004-serde-compatible-json.md)). An error is
  written with an empty message. A document whose skipped members hold a duplicate key, nesting past 128 levels or a
  lone surrogate escape is refused.

### Changed

- M0 steps 0–2: the Rust benchmark column recorded on 1.1.0's sources; `cyrius port` scaffold, with the Rust crate,
  its workflows, scripts, README and architecture overview moved to `rust-old/`; `CLAUDE.md` translated to Cyrius;
  ADRs 0001–0004 accepted (the port, the API divergences, correct rounding, serde_json-compatible JSON).
- M0 steps 3–7: the full `cyrius.cyml` (dead-code elimination, `[lib]` → `dist/bodh.cyr`); the oracle,
  `scripts/golden/` (Python 3 standard library and MPFR, no Rust): the format-1 corpus `constants.tsv` (60 rows) and
  `math.tsv` (21,303), generated and never committed, with its digests committed, and re-derived by an independent
  second model (`validate.py`); `src/constants.cyr` generated from `rust-old/src`; the parity harness
  (`tests/parity.tcyr`, from rasayan's) with the math check as its `math` module: Rust's f64 semantics reproduced by
  the `_bdh_*` candidates on every class-A and -B row, where the stdlib's `f64_max` / `f64_min` and `f64_from` differ
  (`docs/development/port-parity.md`); CI generates the corpus before testing and runs the reference checks.
- M0 steps 8–10:
  - **Correctly rounded primitives** (ADR 0003, amended). `src/crmath.cyr` and `src/crmath_data.cyr` are vendored
    by `scripts/vendor_crmath.py` from the git tags of kimiya 2.0.1 (exp, ln, pow, atan2), pramana 2.0.1 (log1p,
    log2) and ushma 2.0.0 (tanh): 65 functions and 47 tables. The corpus's class-C rows now run on them, gated at
    0 ulp: 21,363 rows ok, 0 measured.
  - **`scripts/golden/cr_verify.py`.** 7,748,227 arguments per target against MPFR, 0 mismatches, identical bits on
    x86_64 ELF, PE and aarch64.
  - **`scripts/gates.sh`.** Every gate, one target at a time.
  - **The probes** (`scripts/probes/`), on three targets:
    - P1, the result shapes;
    - P2, f32 against binary32 on 10⁶ pairs;
    - P3, a stable sort on 10⁵ arrays;
    - P7, the probit's accuracy: up to 5.9 ulp, a 2.1 candidate;
    - P8, dead-code elimination.
  - **Five upstream addenda** drafted in `docs/development/issues/`.
- M1 part 1:
  - **Modules:** `src/error.cyr` (`BDH_ERR_*` in 1.1.0's variant order, `bdh_err_name`, `bdh_err_message`),
    `src/validate.cyr` (1.1.0's validators and `finite_result` as codes, in its check order) and `src/mathx.cyr` (the
    Rust f64 surface helpers, and `_bdh_powi`, plan D5).
  - **Golden rows:** `error.tsv`, 1,638 rows. The corpus is 23,001 rows, all ok on three targets.
  - **Rust tests:** 11 of 12 carried; the ledger and surface-parity scripts are now gates.
  - **Benches:** `tests/foundation.bcyr`.
- M1 part 2: the work-table pool, `src/pool.cyr` (pramana 2.0.1's; kimiya ADR 0007). Scratch tables are claimed and
  given back instead of allocated per call; tests cover reuse, growth, overflow, four racing threads, and a soak with
  0 bytes of heap growth, on three targets.
- M1 part 3a: serde_json's text.
  - **f64 printer:** `src/fmtf.cyr`, vendored from impetus 2.0.0.
  - **f32 printer:** `src/fmtf32.cyr`, generated as that printer's binary32 transcription, with zmij 1.0.23's f32
    layout.
  - **Writers:** `src/json.cyr`'s writers and `bdh_err_to_json`.
  - **Golden rows:** `json.tsv`, 7,425 rows, each proved by the second model. The corpus is 30,426 rows, all ok on
    three targets.
- M1 part 3b: reading serde_json's documents ([ADR 0004](docs/adr/0004-serde-compatible-json.md), amended).
  - **Readers:** `src/json.cyr` reads each kind 1.1.0's types hold by serde's derive rules, as serde_json 1.0.154
    with `float_roundtrip` does (every float correctly rounded, an f32 field once to f32). They run on bayan's tree in
    a work-table arena, after pramana's pre-pass for bayan's gaps. `bdh_err_from_json` reads a 1.x BodhError
    document to its code.
  - **The f32 reader** adds pravash's midpoint step (ledger L3b): where the f64 nearest a decimal is exactly an f32
    midpoint, the decimal's digits decide.
  - **Divergence:** bayan refuses three things in a member serde_json skips: a duplicate key, nesting past 128
    levels, a lone surrogate escape ([ADR 0002](docs/adr/0002-port-api-divergences.md) row 16).
  - **Golden rows:** `json.tsv` gains 9,831 documents, from two independent Python models of serde_json. The corpus
    is 40,248 rows ok and 9 accepted (ADR 0002 row 16) on three targets. 1.1.0's `test_error_serde_roundtrip` is
    carried, so all 12 of error.rs's and math.rs's Rust tests are.
  - **Fuzzing:** `tests/bodh.fcyr` fuzzes the readers: 21,000 documents a pass, every accepted one round-tripping.
  - **Dependencies:** `bayan` and `fnptr` join `[deps]`. bayan carries its unicode tables into every binary (its open
    issue): the scaffold binary grows from 31 KB to 403 KB.
  - **Ledger:** L7–L9 added; five upstream addenda drafted in `docs/development/issues/`.
  - **Docs:** `CLAUDE.md` and the plan no longer say an array local is static. It has lived in its frame since Cyrius
    6.3.15.
- M2 part 1: psychophysics.
  - **Module:** `src/psychophysics.cyr` ports 1.1.0's `weber_fechner`, `weber_fraction`, `stevens_power_law`,
    `fitts_law`, `fitts_law_shannon`, their `_full` forms, `hicks_law` and `hicks_law_full`. Each keeps 1.1.0's
    operation and check order, on the correctly rounded ln, log2 and pow, and returns a value-form `Result`.
  - **Generated enum:** `src/psychophysics_data.cyr` holds `BdhStevensExponent`, `bdh_stevens_exponent_name` and
    `bdh_stevens_exponent_value`, generated from 1.1.0's text by the new `scripts/golden/emit/datafile.py`, which M3–M5's
    enums reuse.
  - **JSON:** `bdh_stevens_exponent_to_json` and `bdh_stevens_exponent_from_json`, on two new shared helpers in
    `src/json.cyr` for any fieldless enum.
  - **Divergences** ([ADR 0002](docs/adr/0002-port-api-divergences.md)):
    - row 8 applies to `hicks_law`'s `usize` at or past 2⁶³;
    - new row 17: an enum is an integer, and a value that is no member gets 0 from the name function, NaN from the
      value function, and a refusal from the writer.
  - **Golden rows:** `psychophysics.tsv`, 19,160 rows. A second model in `validate.py`, written by a separate agent
    from the Rust source alone, agrees on every row. The corpus is 59,020 rows ok and 397 accepted on three targets.
  - **Tests:** all 24 of psychophysics.rs's tests are carried in `tests/psychophysics.tcyr`, and the fuzz harness reads
    StevensExponent.
  - **Benches:** 5 twins, 29–166 ns, 5.0–22.9× Rust's time, in the new benchmark record
    `docs/benchmarks-rust-v-cyrius.md`.
  - **P7** (`scripts/probes/p7_closed_forms.py`): Hick's and Stevens' laws are within 1.5 ulp of their formula in a
    study's range. The log forms round their argument before the log and lose accuracy where their result nears 0, a
    2.1 candidate in the roadmap.
- M2 part 2: learning.
  - **Module:** `src/learning.cyr` ports `ebbinghaus_forgetting`, its `_full` form, `spaced_repetition_interval`,
    `power_law_of_practice` and `rescorla_wagner`. `src/learning_data.cyr` holds `BdhReinforcementSchedule` and
    `bdh_reinforcement_schedule_extinction_resistance`, generated, and the enum's JSON codec is in `src/learning.cyr`.
  - **Spaced repetition:** the exponent saturates at i32::MAX as in 1.1.0, and `powi` is the correctly rounded pow
    (ADR 0002 row 11). A u32 parameter outside [0, 2³²) is refused (ADR 0002 row 8).
  - **Golden rows:** `learning.tsv`, 10,038 rows, and model 2 agrees on every one. The golden emitters share one
    model of 1.1.0's validators, primitives and enum rows (`scripts/golden/emit/model.py`, `enumrows.py`). The corpus
    is 69,058 rows ok and 397 accepted on three targets.
  - **Parity policy:** class B (arithmetic) is gated at 0 ulp instead of "≤ 2 ulp, expected 0". The inherited
    tolerance passed a rescorla_wagner with its products regrouped on 156 rows, which now fail. Every class-B row was
    already at 0 ulp.
  - **Tests:** all 18 of learning.rs's tests are carried in `tests/learning.tcyr`, and the fuzz harness reads
    ReinforcementSchedule.
  - **P7:** spaced repetition is correctly rounded, and the power law and Rescorla-Wagner are within 1.8 ulp of their
    formula. The Ebbinghaus curve carries the quotient's rounding times |t / S|, up to 473 ulp: a 2.1 candidate.
- M2 part 3: decision.
  - **Module:** `src/decision.cyr` ports `prospect_theory_value`, `expected_utility`, `anchoring_bias`, `satisfice`,
    `regret` and `probability_weighting`. A slice of (probability, utility) pairs is n 16-byte records, and
    `satisfice`'s `Option<usize>` is −1 for None.
  - **New divergence:** a slice's pointer is checked first, so `satisfice` returns a Result
    ([ADR 0002](docs/adr/0002-port-api-divergences.md) row 18).
  - **Golden rows:** `decision.tsv`, 8,510 rows, and model 2 agrees on every one. The corpus is 81,266 rows ok and 449
    accepted on three targets.
  - **Tests:** all 24 of decision.rs's tests are carried in `tests/decision.tcyr`, TK92's published values included.
  - **P7:** regret is correctly rounded and prospect theory within 1.9 ulp. The decision sums' cancellation and the
    weighting function's EPSILON shortcut are 2.1 candidates.
- M2 part 4: irt.
  - **Module:** `src/irt.cyr` ports the 1PL, 2PL and 3PL probabilities, item and test information, and
    `ability_standard_error`.
  - **The first struct:** `BdhItemParameters`, with its methods (`probability`, `information`, `to_json`) and
    `BdhItemParameters_from_json`, serde's text both ways.
  - **Golden rows:** `irt.tsv`, 22,759 rows, the struct's documents from the new `scripts/golden/emit/structrows.py`.
    The corpus is 104,016 rows ok and 458 accepted on three targets.
  - **Tests:** all 23 of irt.rs's tests are carried in `tests/irt.tcyr`, Baker's 3PL table and Lord's maximum
    included. The fuzz harness reads ItemParameters.
  - **P7:** the item information functions lose up to 1.1·10⁷ ulp where P nears 1. They take 1 − P from the rounded P,
    which is 1.1.0's formula and a 2.1 candidate in the roadmap.
- M2 part 5: bridge. **M2 is complete.**
  - **Module:** `src/bridge.cyr` ports 10 of the 11 bridges; `correlation_to_determination` is not carried (plan D3,
    ADR 0002 row 12). `src/bridge_data.cyr` holds `BdhEffectSize`, generated, and its JSON codec is in
    `src/bridge.cyr`.
  - **Shapes:** `correlation_effect_size` and `loglog_regression_to_learning_rate` fill a caller's `out`.
  - **New divergence row:** the three infallible bridges with a usize read it as the u64 Rust holds, keeping their
    bare f64 ([ADR 0002](docs/adr/0002-port-api-divergences.md) row 19).
  - **Golden rows:** `bridge.tsv`, 7,217 rows, and model 2 agrees on every one. The corpus is 111,233 rows ok and 458
    accepted on three targets.
  - **Tests:** 19 of bridge.rs's 20 tests are carried in `tests/bridge.tcyr`, and its deprecated function's test is
    retired. The fuzz harness reads EffectSize.
  - **P7:** every composite bridge is within 2 ulp of its formula.
- M3 part 1: cognition.
  - **Module:** `src/cognition.cyr` ports `cognitive_load`, `attention_bottleneck`, `nback_accuracy`,
    `complex_span_capacity` and `updating_cost`, and the structs `BdhWorkingMemory` and `BdhDualProcess` with their
    methods, `Bdh<Type>_default(out)` (the values generated into `src/cognition_data.cyr`) and JSON both ways.
  - **attention_bottleneck:** sorts stably, as Rust's `sort_by` does, and writes into the caller's `(out, cap)`.
  - **New divergence:** an infallible method given a null struct returns 0 or NaN
    ([ADR 0002](docs/adr/0002-port-api-divergences.md) row 20).
  - **Golden rows:** `cognition.tsv`, 15,022 rows. The struct rows generator takes usize and f32 fields. The corpus is
    126,013 rows ok and 700 accepted on three targets.
  - **Tests:** all 27 of cognition.rs's tests are carried in `tests/cognition.tcyr`, and the fuzz harness reads both
    structs.
- M3 part 2: memory.
  - **Module:** `src/memory.cyr` ports ACT-R's base-level activation (with 1.1.0's log-sum-exp fallback), spreading
    activation, retrieval probability and latency, partial matching, `encoding_strength`, and the generation, testing
    and encoding-specificity effects.
  - **Types:** `BdhChunkHistory` is a borrowed view of the caller's ages, its JSON reader filling a caller buffer.
    `src/memory_data.cyr` holds `BdhProcessingLevel` and its table, generated.
  - **Divergence rows:** [ADR 0002](docs/adr/0002-port-api-divergences.md) row 21 is new: a bool is a word. Row 17 is
    extended: a fallible function refuses an enum non-member.
  - **Golden rows:** `memory.tsv`, 21,192 rows. The struct rows generator takes a Vec<f64> field. The corpus is
    147,196 rows ok and 709 accepted on three targets.
  - **Tests:** all 33 of memory.rs's tests are carried in `tests/memory.tcyr`, and the fuzz harness reads ChunkHistory
    and ProcessingLevel.
  - **P7:** the base level's and the spread's sums near zero and the retrieval gate's exponent are 2.1 candidates.
- M3 part 3: attention. **M3 is complete.**
  - **Module:** `src/attention.cyr` ports Posner cueing and the orienting effect, inhibition of return, visual search
    and its slope, the attentional blink and capacity throughput. `src/attention_data.cyr` holds `BdhCueValidity` and
    `BdhSearchType`, generated, with their JSON codecs.
  - **Divergence rows:** none new. [ADR 0002](docs/adr/0002-port-api-divergences.md) rows 8 (a usize at or past 2⁶³),
    17 (an enum non-member) and 21 (a bool word) now name attention's functions.
  - **Golden rows:** `attention.tsv`, 26,075 rows. The corpus is 173,137 rows ok and 843 accepted on three targets.
  - **Tests:** all 26 of attention.rs's tests are carried in `tests/attention.tcyr`, and the fuzz harness reads
    CueValidity and SearchType.
  - **P7:** inhibition of return cancels at its crossover, up to 4·10⁴ ulp in a study's range; its tanh form is a 2.1
    candidate.
- M4 part 1: bayesian.
  - **Module:** `src/bayesian.cyr` ports Bayes' theorem, the likelihood ratio, posterior odds and the odds conversions,
    base-rate neglect, conservative updating in log-odds, and sequential updating, with 1.1.0's switch from the odds
    product to log-odds when the odds leave the normal range. The evidence list is a `(ptr, n)` view of pairs.
  - **Divergence rows:** none new; [ADR 0002](docs/adr/0002-port-api-divergences.md) row 18 names
    `sequential_update`.
  - **Golden rows:** `bayesian.tsv`, 31,671 rows, with evidence chains of up to 1,800 pairs. The corpus is 204,808
    rows ok and 843 accepted on three targets.
  - **Tests:** all 29 of bayesian.rs's tests are carried in `tests/bayesian.tcyr`.
  - **P7:** the log-odds route near a zero result (823 ulp for a prior of 10⁻²⁶⁶) is a 2.1 candidate.
- M4 part 2: perception.
  - **Module:** `src/perception.cyr` ports signal detection: `SignalDetection::new` (into the caller's `out`, ADR 0002
    row 2), d′ and the criterion c on 1.1.0's AS241 probit (its 48 coefficients generated into `src/constants.cyr` at
    M0), and the SignalDetection JSON codec. `src/perception_data.cyr` holds `BdhGestaltPrinciple` and its
    `relative_strength` table, generated, with its JSON codec.
  - **Golden rows:** `perception.tsv`, 9,686 rows. The corpus is 214,485 rows ok and 852 accepted on three targets.
  - **Tests:** all 13 of perception.rs's tests are carried in `tests/perception.tcyr`, and the fuzz harness reads
    SignalDetection and GestaltPrinciple.
- M4 part 3: psychometrics. **M4 is complete.**
  - **Module:** `src/psychometrics.cyr` ports Cronbach's alpha and split-half reliability (with 1.1.0's scale-aware
    zero-variance test), the Likert midpoint, Big Five scoring with f32 reverse-keying, the T-score, and profile
    distance and similarity. `BdhItemResponse` (two f32s) and `BdhBigFiveProfile` (five f64s) have JSON codecs both
    ways. `src/psychometrics_data.cyr` holds `BdhBigFiveDimension`, generated, with its JSON codec.
  - **The item matrix:** a flat row-major f32 array of k items × n respondents, `(items, k, n)`, its shape checked
    first ([ADR 0002](docs/adr/0002-port-api-divergences.md) row 6). The per-respondent totals and halves use the
    caller's frame up to 128 and 64 respondents, and the work-table pool past that.
  - **Divergence rows:** row 22 is new: `likert_midpoint` gives NaN for a word that is no u32. Row 20 is extended to
    struct parameters: a null profile gives NaN. Row 18 names `score_dimension`'s two slices.
  - **Golden rows:** `psychometrics.tsv`, 11,025 rows. The corpus is 225,492 rows ok and 870 accepted on
    three targets.
  - **Tests:** all 25 of psychometrics.rs's tests are carried in `tests/psychometrics.tcyr`, and the fuzz harness reads
    ItemResponse, BigFiveProfile and BigFiveDimension.
- M5 part 1: emotion.
  - **Module:** `src/emotion.cyr` ports Russell's circumplex (`BdhAffect` with `_new`, `distance`, `intensity`, `angle`
    on the correctly rounded atan2, and `blend`), Ekman's basic emotions and `classify_emotion`, Scherer's
    `appraise` (`BdhAppraisalDimensions`), Gross's `regulate`, the Yerkes-Dodson law and mood-congruent bias, with JSON
    for both structs. `src/emotion_data.cyr` holds `BdhBasicEmotion` and `BdhRegulationStrategy`, generated, with
    their JSON codecs, the effectiveness table, and the canonical affects as tables and constants.
  - **Generated tables:** a `match self` that returns a struct literal (`BasicEmotion::canonical_affect`) is now read
    from the source and generated, one table and one constant a field.
  - **Struct results:** `Affect::new`, `blend`, `canonical_affect`, `appraise` and `regulate` fill the caller's `out`,
    written last, so it may be an input ([ADR 0002](docs/adr/0002-port-api-divergences.md) row 2).
  - **Divergence rows:** none new. Row 20 now covers an Affect passed by pointer where 1.1.0 passes it by value; a
    null one gives NaN, and Happiness from the classifier, as a NaN affect does. Row 17 names `regulate` and
    `canonical_affect`.
  - **Golden rows:** `emotion.tsv`, 21,632 rows, with bhava's six call shapes as noted rows (2.0.0's, which 2.1.0,
    the version bhava 3.0 ports, makes unchanged). The corpus is
    247,106 rows ok and 888 accepted on three targets.
  - **Tests:** all 30 of emotion.rs's tests are carried in `tests/emotion.tcyr`, and the fuzz harness reads Affect,
    AppraisalDimensions, BasicEmotion and RegulationStrategy.
- M5 part 2: stress.
  - **Module:** `src/stress.cyr` ports Lazarus & Folkman's `stress_intensity` (`BdhSecondaryAppraisal`, by pointer),
    `coping_effectiveness` with its goodness-of-fit crossover at controllability 0.5, Hobfoll's `resource_depletion`
    and `burnout_risk` on the correctly rounded exp, and `stress_performance`, with JSON for the struct.
    `src/stress_data.cyr` holds `BdhPrimaryAppraisal` and `BdhCopingStrategy`, generated, with their JSON codecs, the
    average effectiveness table and the threat levels.
  - **Generated tables:** a `let <binding> = match <var> { … }` table inside a free function (`stress_intensity`'s
    threat levels) is now read from the source and generated.
  - **Divergence rows:** none new; [ADR 0002](docs/adr/0002-port-api-divergences.md) rows 17 and 20 name the
    appraisal and the two enums.
  - **Golden rows:** `stress.tsv`, 17,033 rows. The corpus is 264,130 rows ok and 897 accepted on
    three targets.
  - **Tests:** all 24 of stress.rs's tests are carried in `tests/stress.tcyr`, and the fuzz harness reads
    SecondaryAppraisal, PrimaryAppraisal and CopingStrategy.
  - **P7:** `burnout_risk`'s `1 − e^(−x)` near a zero exposure (every bit lost below 2⁻⁵³) and `resource_depletion`'s
    rounded exponent are 2.1 candidates.
- M5 part 3: motivation.
  - **Module:** `src/motivation.cyr` ports self-determination theory (`BdhBasicNeeds` with `satisfaction` and
    `most_deprived`, `predict_motivation`, the relative autonomy index), Eccles' expectancy-value model (`BdhTaskValue`
    with `net_value`), Csikszentmihalyi's `flow_state` and `classify_flow_channel`, and Hull's `goal_gradient`, with
    JSON for both structs. `src/motivation_data.cyr` holds `BdhNeedType`, `BdhMotivationType` (its derived `Ord` the
    members' integer order) and `BdhFlowChannel`, generated, with their JSON codecs.
  - **Divergence rows:** none new. [ADR 0002](docs/adr/0002-port-api-divergences.md) row 20 states the rule the
    infallible functions follow: a null struct reads as one whose fields are NaN.
  - **Golden rows:** `motivation.tsv`, 10,086 rows, every one class A or B. The corpus is 274,198 rows ok and
    915 accepted on three targets.
  - **Tests:** all 28 of motivation.rs's tests are carried in `tests/motivation.tcyr`, and the fuzz harness reads
    BasicNeeds, TaskValue, NeedType, MotivationType and FlowChannel.
- M5 part 4: social.
  - **Module:** `src/social.cyr` ports Asch conformity on the correctly rounded exp, Latané's `social_impact` and
    `social_impact_diffusion` on the correctly rounded pow, Kelley's `kelley_attribution` (`BdhCovariationInfo`, by
    pointer) and `fundamental_attribution_error` (into the caller's `out`), and Festinger's
    `social_comparison_shift`, with JSON for the struct. `src/social_data.cyr` holds `BdhAttributionType` and
    `BdhComparisonDirection`, generated, with their JSON codecs and the comparison weights.
  - **Divergence rows:** none new. [ADR 0002](docs/adr/0002-port-api-divergences.md) row 8 refuses a count at or past
    2⁶³; rows 2, 17 and 20 name the attribution error, the direction and the info.
  - **Golden rows:** `social.tsv`, 6,363 rows, with bhava's `attribution_type` call as noted rows (2.0.0's, unchanged
    in 2.1.0, the version bhava 3.0 ports). The corpus
    is 280,508 rows ok and 968 accepted on three targets.
  - **Tests:** all 23 of social.rs's tests are carried in `tests/social.tcyr`, and the fuzz harness reads
    CovariationInfo, AttributionType and ComparisonDirection.
  - **Bench:** every one of 1.1.0's 48 benches now has its Cyrius twin.
- M5 part 5: development. **M5 is complete.**
  - **Module:** `src/development.cyr` ports Piaget's and Erikson's stages: each `typical_age_range` into the caller's
    two-f64 `out` ([ADR 0002](docs/adr/0002-port-api-divergences.md) row 3) and each `from_age`, the stage or −1 for
    None (row 4). `src/development_data.cyr` holds `BdhPiagetStage` and `BdhEriksonStage` (their derived `Ord` the
    members' integer order), generated, with their JSON codecs and both age-range tables.
  - **Generated tables:** a `match self` of tuple literals (`typical_age_range`) is now read from the source and
    generated, one table an element.
  - **Golden rows:** `development.tsv`, 1,638 rows, every one class A, each stage boundary at and a few ulps either
    side. The corpus is 282,146 rows ok and 968 accepted on three targets.
  - **Tests:** all 11 of development.rs's tests are carried in `tests/development.tcyr`, and the fuzz harness reads
    PiagetStage and EriksonStage.
- M6 part 1: the integration and doc tests.
  - **Tests:** all 31 of 1.1.0's integration tests (`rust-old/tests/integration.rs`) are carried in
    `tests/integration.tcyr`, each a group `integration::<Rust name>` with 1.1.0's reference values and tolerances,
    and the crate docs' example as `lib::doc_test_1`. They call across modules through the library a consumer
    includes, in the port's shapes ([ADR 0002](docs/adr/0002-port-api-divergences.md)): a ChunkHistory viewing its
    ages, a slice of 16-byte pair records, an Affect or a CovariationInfo into the caller's `out`, a struct by
    pointer. The Rust-test ledger is complete: 421 of 1.1.0's 422 tests carried, 1 retired (plan D3).
  - **Surface parity:** `scripts/surface_parity.py --write` records the map in
    `docs/development/surface-parity.md`: 1.1.0's 323 public items in 18 modules, each with the Cyrius symbols that
    port it or the decision that ports it without one, so the map outlives `rust-old/`. `--check` also fails when
    that file is stale.
- M6 part 2: the example.
  - **Example:** `docs/examples/basic.cyr` ports `rust-old/examples/basic.rs` on the `[lib]` bundle, as a consumer
    builds it: Fitts' and Hick's laws, the Ebbinghaus curve, prospect theory, d′ and a Piaget stage. Rust's
    `.unwrap()` becomes the value or the error's message and exit 1, `{x:.p}` the stdlib's `fmt_float_buf`, and the
    Option's `{:?}` `Some(Name)` or `None`.
  - **Expected output:** `docs/examples/basic.expected`, written by `scripts/golden/gen.py` from the first model's
    transcription of the same calls (`emit/example.py`), which refuses any value within 10⁻⁶ of a rounding tie, where
    the stdlib's printer and Rust's could differ. `validate.py` re-derives the file from basic.rs's text and the
    golden rows.
  - **Gate:** `scripts/gates.sh` builds the example on x86_64 ELF, PE and aarch64, one at a time, with no warning
    line, and compares its output with `basic.expected` byte for byte.
  - **Golden rows:** `development.tsv` gains the example's `PiagetStage::from_age(5.0)` (1,639 rows), so every value
    it prints is a golden row.
- M6 part 3: the migration guide and the project's documents.
  - **Migration guide:** `docs/guides/migration-2.0.md` maps 1.1.0's API onto 2.0.0's: getting the library, the
    naming rule and every type, the shapes of calls and results, JSON, accuracy, what is removed, and performance.
    Each difference cites its [ADR 0002](docs/adr/0002-port-api-divergences.md) row. Every Cyrius snippet in it
    compiles warning-free and gives the value it states.
  - **README and getting started** describe the Cyrius library: the dependency, a first program, the shapes of a
    call, accuracy, and building and testing. Their snippets compile too.
  - **CONTRIBUTING and SECURITY:** the contribution workflow is Cyrius's (the toolchain, the oracle, the gates), and
    the security policy names its supported versions: 2.0.x, with the Rust 1.x line getting no further releases.
- M6 part 4: the release. **M6 is complete; the port is 2.0.0.**
  - **CI** (`.github/workflows/ci.yml`) runs on three targets, and no Rust anywhere:
    - a checks job: fmt, lint, docs, vet, a warning-free build, the bundle, `tests/lib.cyr` against `[lib]`, the
      fuzz harnesses, surface parity, the Rust-test ledger and the vendored files;
    - a corpus job: `gen.py` writes the golden corpus, with every generated file and `basic.expected` required to be
      the committed ones and the digests the recorded ones; then `validate.py` proves every row before any test;
    - a test matrix: the whole suite and the example on x86_64 ELF, bounds-checked ELF, aarch64 (qemu) and PE (wine),
      with any compiler warning failing it, and execution coverage at 80 % or more;
    - a bench job, whose numbers go to the job summary.

    The toolchain comes from `cyrius.cyml`'s pin, through one shared setup action (`.github/actions/setup-cyrius`).
    The Rust workflows stay in `rust-old/.github/`, part of the frozen spec, which GitHub never runs.
  - **Release** (`.github/workflows/release.yml`) also checks the lock and that `dist/bodh.cyr` is current.
  - **Version:** `VERSION` is 2.0.0 (`cyrius.cyml` reads it), and `dist/bodh.cyr` is regenerated.

### Fixed

- M2 part 3: the golden emitters' row loop dropped an input list that differed from another only in a zero's sign:
  Python's `0.0 == -0.0`. It now keys on the wire text. A tamper test found it, regret's `max` operands swapped,
  which then passed. The M2 corpora gain their −0 rows (psychophysics 19,160 → 21,679 and learning 10,038 → 11,269),
  and the port matches every one.
- After M5: the golden grids' seeded values carried at most 52 significant bits below ½ (`Rng.unit` was `k · 2⁻⁵³`),
  so a reassociated sum of seeded values, or `1 − u`, met no rounding, and two stress tampers passed. `Rng.unit` now
  rounds 106 random bits once to binary64, a full 53-bit significand at any magnitude, and every module is
  regenerated: both models agree on every row, and the corpus is 282,137 rows ok and 970 accepted on three targets
  (`docs/development/port-parity.md` §8g).
- M6 part 1: `scripts/gates.sh` ran `scripts/surface_parity.py` without `--check`, so a Rust item with no mapping, or
  a mapped symbol `src/` doesn't define, printed a failure and still exited 0, and the step's filter showed neither
  line. The gate now passes `--check` and shows those lines. The map has no failure, so no gate result changes. The
  script's message for a stale entry also named version 1.3.0 for 1.1.0.
- M6 part 3: `scripts/surface_parity.py` listed no `pub const` item, so 1.1.0's five public constants (decision.rs's
  `TK92_ALPHA`, `TK92_LAMBDA`, `TK92_GAMMA_GAINS`, `TK92_GAMMA_LOSSES` and `PROBABILITY_WEIGHTING_MIN_GAMMA`) were in
  no surface map, though `src/constants.cyr` ports each and `constants.tsv` checks its value. The script now lists
  them and checks that `src/` defines each `const`; the map is 328 items.

### Performance

- M2 part 2: `_bdh_is_finite` and the validators (`src/mathx.cyr`, `src/validate.cyr`) are single expressions under
  `#inline`, with the same bits on every row. `_bdh_validate_unit` goes from 11 to 4 ns, `rescorla_wagner` from 47 to
  22 ns (Rust 2.88), `ebbinghaus_forgetting` from 85 to 64 ns (Rust 5.76), and `weber_fechner` from 105 to 85 ns
  (Rust 8.23). Every closed form is 2–25 ns faster (`docs/benchmarks-rust-v-cyrius.md`).
- M3 part 1: `attention_bottleneck` sorts a list of up to 32 saliences in its frame by a stable insertion sort, not by
  a merge sort in a work-table claim: 259 → 130 ns on 1.1.0's eight-stimulus bench (Rust 42.15 ns), the same rows.
- M4 part 3: the reliabilities sum each respondent down the items in a local, in 1.1.0's order, with
  `validate_sums`, the totals' sum and `is_zero_variance`'s scale taken in the same pass. On 1.1.0's benches alpha
  (5 × 10) goes from 775 to 663 ns (Rust 118.70 ns) and split-half (10 × 50) from 2.82 to 1.85 µs (Rust 255.07 ns),
  with the same rows.
- M5 part 1: `classify_emotion` steps through the six emotions written out, in 1.1.0's order, on the canonical
  affects' generated constants, not a loop over the table functions: 90 → 39 ns on 1.1.0's bench (Rust 13.46 ns), the
  same rows.

## [1.1.0] - 2026-12-01

P(-1) audit release: toolchain and dependency refresh, genuine `no_std`
support, and correctness repairs from a formula-by-formula review against the
cited literature. No public items were removed or changed signature.

### Behaviour changes (outputs differ for valid inputs)

- `bayesian::conservative_updating` now implements the Edwards (1968) /
  Phillips & Edwards (1966) model it cites: conservatism scales the update in
  log-odds (`ln O_post = ln O_prior + c·ln LR`) instead of interpolating
  linearly in probability (prior 0.5, LR 9, c = 0.5: 0.75, was 0.70). Doc
  range for `c` corrected to Edwards' 0.2–0.5.
- `bridge::t_statistic_to_cohens_d` uses the exact independent-groups
  conversion `d = t·√(1/n1 + 1/n2)`; the `2t/√df` shortcut was only valid
  for equal groups (t = 3, n = 10 vs 90: 1.000, was 0.606).
- `bridge::smoothing_alpha_to_stability` returns the exact EWMA time constant
  `−1/ln(1 − α)` instead of `1/α` (α = 0.9: 0.434, was 1.11); α ≥ 1 gives
  0.0 and NaN gives NaN.
- `emotion::appraise` arousal is `0.6·novelty − 0.4·coping_potential`. Coping
  was inverted as if it were on a [0, 1] scale, so a neutral appraisal gave
  arousal 0.4 (classified as Surprise).
- `stress::coping_effectiveness`: problem- and emotion-focused coping now
  mirror each other and cross at controllability 0.5, as the goodness-of-fit
  hypothesis requires (they crossed at ≈ 0.29).
- `perception::d_prime` / `criterion_c` use Wichura's AS241 probit (~1e-16
  relative error) instead of Abramowitz & Stegun 26.2.23 (4.5e-4), and no
  longer clamp rates to [1e-10, 1 − 1e-10].
- `stress::stress_intensity` clamps each secondary-appraisal component before
  averaging, so one out-of-range value cannot cancel the others.

### Fixed

- `bayesian::sequential_update` multiplies odds by likelihood ratios (falling
  back to log-odds outside the normal `f64` range). Chaining probabilities
  saturated at exactly 1.0 once the odds passed ~2^53, after which
  disconfirming evidence could not move the belief (e.g. 17 × LR 9 then
  17 × LR 1/9 returned 1.0 instead of 0.5). It now also validates the prior
  with empty evidence, and keeps `InvalidParameter` for invalid likelihoods.
- `bayesian::bayes_posterior` no longer rejects valid rare evidence:
  P(E) is checked against zero instead of `f64::EPSILON`.
- `learning::spaced_repetition_interval`: `repetition as i32 - 1` panicked in
  debug builds at 2^31 and wrapped negative above it; the exponent now
  saturates and overflow returns `ComputationError`.
- `bridge::t_statistic_to_cohens_d`: `n1 + n2` overflow (debug panic) for
  huge sample sizes.
- `cognition::WorkingMemory::total_capacity` saturates instead of
  overflowing; `available_capacity` clamps the executive load to [0, 1]
  (NaN → idle).
- `memory::base_level_activation` falls back to log-sum-exp when the direct
  sum over- or underflows (large decay with extreme ages).
- `psychometrics::cronbachs_alpha`, `split_half_reliability`,
  `score_dimension` reject non-finite scores (they returned `Ok(NaN)`);
  `split_half_reliability` requires ≥ 2 respondents and errors on a
  zero-variance half (it returned `Ok(0.0)`); zero-variance checks are
  scale-aware, so data in small units is no longer rejected;
  `score_dimension` rejects out-of-range reverse-key indices.
- `psychophysics::weber_fechner` handles ratios that overflow (`1e300 /
  1e-300`) by differencing logs.
- `bayesian::odds_to_probability` returns NaN for negative or NaN odds.
- `emotion::mood_congruent_bias` rejects NaN affect states.
- `bridge::f_statistic_to_eta_squared` returns 1.0 for F = +∞ and 0.0 for
  NaN; `bridge::variance_to_arousal` maps NaN to 0.0.
- Input validation now matches the documentation: `decision::expected_utility`
  (probabilities in [0, 1], summing to ≤ 1), `decision::probability_weighting`
  (γ ≥ 0.28, below which w(p) is non-monotone), `learning::rescorla_wagner`
  (α, β in [0, 1]), `memory::partial_matching` (penalty ≥ 0),
  `attention::posner_cueing_rt` (non-negative effects, positive RT),
  `attention::visual_search_rt` (non-negative base and slope),
  `attention::attentional_blink` (baseline in [0, 1]; depth 0 allowed as a
  control), `cognition::nback_accuracy` (decay ≥ 0),
  `cognition::updating_cost` (non-negative costs),
  `psychophysics::stevens_power_law` (exponent > 0),
  `psychophysics::weber_fraction` (Δ ≥ 0), `social::social_impact` and
  `social_impact_diffusion` (0 < t ≤ 1, non-negative strength),
  `social::social_comparison_shift` (direction consistent with abilities),
  `motivation::expectancy_value` (expectancy in [0, 1]),
  `motivation::goal_gradient` (non-negative base and gradient).
- Overflow is reported as `ComputationError` instead of `Ok(±inf)` across
  `decision`, `cognition`, `memory`, `attention`, `irt`, `psychophysics`,
  `social`, `stress` and `bayesian::posterior_odds`.
- Documentation corrected where it contradicted the code or the literature:
  `attention::orienting_effect` (cost *plus* benefit), attentional-blink lag
  convention, `cognition::WorkingMemory::total_capacity` (not Miller's 7 ± 2),
  `bridge::variance_explained_to_reliability` (not a lower bound),
  `psychometrics::profile_similarity` (elevation-sensitive cosine),
  `emotion::RegulationStrategy::effectiveness` (Webb et al. 2012 effect
  sizes), `motivation::MotivationType` ordering, `irt` (logistic metric,
  D = 1), Asch `k` guidance, Hick's `log2(n + 1)` original, and others.

### Added

- `no_std` support: without the default `std` feature the crate is
  `#![no_std]` + `alloc`, with float math through `libm`. CI builds for
  `thumbv7em-none-eabihf` and `wasm32-unknown-unknown` and tests the `libm`
  path.
- `bridge::correlation_effect_size` and `bridge::EffectSize` (Cohen's
  categories), which `correlation_to_determination` documented but never
  returned.
- `decision::TK92_ALPHA`, `TK92_LAMBDA`, `TK92_GAMMA_GAINS`,
  `TK92_GAMMA_LOSSES`, `PROBABILITY_WEIGHTING_MIN_GAMMA`.
- `PartialEq` on `WorkingMemory`, `DualProcess`, `ChunkHistory`,
  `SignalDetection`, `ItemResponse`, `BigFiveProfile`, `ItemParameters`,
  `Affect`, `AppraisalDimensions`, `CovariationInfo`, `SecondaryAppraisal`,
  `BasicNeeds`, `TaskValue`.
- Reference-value tests from published sources (TK92 weighting table, Lord
  1980 3PL information maximum, Stevens 1975 exponent table, exact Cronbach's
  alpha and split-half values, AS241 probit cross-checked bit-for-bit against
  CPython's `NormalDist.inv_cdf`, Rescorla-Wagner closed form and blocking,
  ACT-R base-level and retrieval values); serde round-trips now compare whole
  values and cover every enum variant.
- 12 benchmarks covering transcendental paths and slice inputs.

### Changed

- MSRV raised to 1.100; dependency floors raised to the latest releases
  (`serde` 1.0.229, `thiserror` 2.0.21, `criterion` 0.8.2, `serde_json`
  1.0.154); `libm` 0.2.16 added.
- CI: current action versions, MSRV job pinned with `cargo +1.100`,
  `--no-default-features` clippy and tests, `no_std`/WASM job; release
  checks that VERSION, Cargo.toml and the tag agree.
- `deny.toml` allow-list pruned to the licenses actually in the graph.
- `scripts/bench-history.sh` labels runs on an uncommitted tree as
  `<sha>-dirty`.
- Performance (criterion, vs the 1.0.0 baseline in `bench-history.csv`):
  29 of 36 existing benchmarks are more than 5% faster despite the added
  validation. `#[inline]` on hot paths, cold out-of-line error construction,
  and the AS241 probit give e.g. `d_prime` −68%, `criterion_c` −58%,
  `stress_intensity` −75%, `flow_state` −77%, `visual_search_rt` −65%;
  `sequential_update` is ~8% faster while no longer saturating. No measured
  regression beyond run-to-run noise.

### Deprecated

- `bridge::correlation_to_determination` (returned r² twice); use
  `bridge::correlation_effect_size`.
- Features `logging`, `hisab`, `pramana` are now no-ops kept for
  compatibility. bodh never used these crates (`bridge` takes primitives
  only and bodh emits no tracing events), so `tracing`,
  `tracing-subscriber`, `hisab` and `pramana` are no longer dependencies.

## [1.0.0] - 2026-03-30

### Added

- `emotion` module — Russell circumplex (valence/arousal), Ekman basic emotions, Scherer appraisal dimensions, Gross emotion regulation, Yerkes-Dodson performance curve, mood-congruent memory bias
- `memory` module — ACT-R base-level activation (Anderson & Lebiere), spreading activation, retrieval probability (softmax gate), retrieval latency, partial matching
- `bayesian` module — Bayes' theorem, likelihood ratio, odds conversion, sequential updating, base rate neglect model, conservative updating (Edwards 1968)
- `social` module — Asch conformity, Latané social impact theory, Kelley covariation attribution, fundamental attribution error, Festinger social comparison
- `fitts_law_shannon` / `fitts_law_shannon_full` — ISO 9241-411 Shannon formulation of Fitts' law
- Reference-value tests verified against published academic sources (TK92, A&S 26.2.23, z-tables)
- `motivation` module — self-determination theory (basic needs, autonomy index), expectancy-value theory, Csikszentmihalyi flow state, goal gradient effect
- `attention` module — Posner cueing (valid/invalid/neutral), inhibition of return, visual search (feature/conjunction), attentional blink, capacity throughput
- `irt` module — Item Response Theory: 1PL (Rasch), 2PL, 3PL models, item/test information functions, ability standard error
- `bridge` module — cross-crate bridges for pramana statistics: t-stat→d'/Cohen's d, variance→reliability/arousal, regression→learning rate, posterior→odds, F-stat→eta², z-score→valence
- `stress` module — Lazarus transactional stress model (primary/secondary appraisal), coping strategies with controllability fit, resource depletion (Hobfoll COR), stress-performance curve, burnout risk
- Working memory updating: n-back accuracy model, complex span capacity, updating cost with proactive interference (`cognition` module)
- Encoding/retrieval: levels of processing (Craik & Lockhart), encoding strength, generation effect, testing effect (desirable difficulty), encoding specificity (Tulving & Thomson) (`memory` module)
- Big Five personality: dimension scoring with reverse-keyed items, T-score norming, profile distance, profile cosine similarity (`psychometrics` module)

### Changed

- `DualProcess::speed_ratio()` returns `f64::INFINITY` instead of `0.0` for zero system1 speed
- `attention_bottleneck` avoids heap allocation on the happy path
- Spaced repetition docs clarified as geometric model, not literal SM-2

## [0.1.0] - 2026-03-29

### Added

- Initial scaffold with all domain modules
- Full test suite with known-good reference values
- Criterion benchmarks
- CI/CD workflows
