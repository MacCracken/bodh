# 0002 — API divergences from Rust 1.1.0 in the Cyrius 2.0 port

**Status**: Accepted (seed list from the port plan §4.3; rows are appended as the port finds them, never renumbered)
**Date**: 2026-12-02

## Context

Cyrius has no `String`-carrying error enums, no slices as parameters and no generic `Option`. A `Result` payload is
one word, and a struct can't be one: cyrius miscompiled a small struct in a `Result` until 6.7.21, which refuses it at
compile time. The default heap is a bump allocator that never frees. Some of bodh 1.1.0's API therefore can't be
carried shape for shape. Every change is still compared by the parity harness, so nothing leaves parity silently.
Where 1.1.0 is wrong, the port does it right (ADR 0001), and that also lands here as a row.

## Decision

The Cyrius API differs from Rust 1.1.0 only in the rows below, each with how the harness compares it. The port
plan's §4.3 is the working copy; this ADR is the record.

| # | Rust 1.1.0 | Cyrius 2.0.0 | Compared as |
|---|---|---|---|
| 1 | `Result<T, BodhError>`, each variant carrying a message `String` | a value-form `Result` with a `BDH_ERR_*` code in Rust's variant order (`INVALID_PARAMETER` 1, `MODEL_FAILED` 2, `MEASUREMENT_ERROR` 3, `COMPUTATION_ERROR` 4), then the Cyrius-only `BUFFER_TOO_SMALL`, `OUT_OF_MEMORY` and `DESERIALIZE`. No message; `bdh_err_name(code)` and `bdh_err_message(code)` give the variant and thiserror's text up to its field | A on the variant, and on which check fires first |
| 2 | struct returns: `Affect::new`, `Affect::blend`, `BasicEmotion::canonical_affect`, `appraise`, `regulate`, `SignalDetection::new`, `fundamental_attribution_error`, the two `Default`s | fill the caller's `out` and return a code; `out` is written last, so it may alias an input | A on the code, then each field by its class |
| 3 | tuple returns: `PiagetStage::typical_age_range`, `EriksonStage::typical_age_range`, `correlation_effect_size`, `loglog_regression_to_learning_rate` | `out` with the elements in order; an `EffectSize` as its integer | each element by its class |
| 4 | `Option<usize>` (`satisfice`), `Option<PiagetStage>` and `Option<EriksonStage>` (`from_age`) | one word, −1 for `None` | A |
| 5 | `Result<Vec<usize>>` (`attention_bottleneck`) | a caller buffer `(out, cap)`; returns the count, or `BDH_ERR_BUFFER_TOO_SMALL` when `cap < min(capacity, n)` | A per element |
| 6 | `&[Vec<f32>]` items (`cronbachs_alpha`, `split_half_reliability`); items of different lengths are refused | a flat row-major f32 matrix of k items × n respondents, `(ptr, k, n)`; ragged input can't be expressed (plan D8). The shape is checked first, as row 18's slices: a negative k or n, a null pointer with k·n > 0, or k·n·4 bytes past 2⁶³ − 1 is `BDH_ERR_INVALID_PARAMETER`; a null pointer with k·n = 0 is the empty matrix, which 1.1.0's own checks refuse | the result by its class (the golden rows write the matrix as `&[Vec<f32>]`, never ragged); the ragged refusal is not carried; unit tests for the shape |
| 7 | `ChunkHistory { presentation_ages: Vec<f64> }` | `BdhChunkHistory { ages, n }`, a borrowed view; its JSON reader fills a caller buffer | per element |
| 8 | `usize` and `u32` parameters | i64 words. A negative count, or one at or past 2⁶³, is refused with `BDH_ERR_INVALID_PARAMETER` before any work. A `u32` parameter outside [0, 2³²) is refused the same way. Where 1.1.0 itself refuses the value, its own variant and check order hold | A on the code |
| 9 | `BodhError` serialized with its message (`{"InvalidParameter":"x must be finite, got NaN"}`) | the code only. It is written as its variant with an empty message, `{"InvalidParameter":""}`, which 1.x reads; a 1.x document decodes to its code, the message dropped (ADR 0004) | A on the variant and the text |
| 10 | the transcendentals' bits depend on the host glibc, or on `libm` without `std` | correctly rounded, identical on every target (ADR 0003) | 0 ulp on x86_64 ELF, PE and aarch64 |
| 11 | `learning::spaced_repetition_interval` computes `ease^(repetition − 1)` with `powi` (square-and-multiply) | the correctly rounded `pow(ease, repetition − 1)` (ADR 0003) | C |
| 12 | `bridge::correlation_to_determination` (deprecated in 1.1.0) | removed; use `bdh_correlation_effect_size` (plan D3) | — |
| 13 | Cargo features `std`, `full`, `logging`, `hisab`, `pramana`; the `no_std` + `libm` build | one `[lib]` bundle with dead-code elimination (plan D13) | — |
| 14 | derived `Debug` | not carried; enum names from `bdh_<enum>_name(v)` (plan D11) | A on the names |
| 15 | Rust's module namespaces (`memory::encoding_strength` and `ProcessingLevel::encoding_strength`; `from_age` and `typical_age_range` on both stage enums) | one global namespace with the `bdh` prefix. Free functions are `bdh_<fn>`. Struct methods are `impl Bdh<Type>` methods, mangled `Bdh<Type>_<method>`. Enum methods are free functions `bdh_<enum>_<method>`. Members are `BDH_<ENUM>_<VARIANT>` (plan D9, §8.4; confirmed by M0 probe P1) | the surface-parity map |
| 16 | serde_json reads a document whose skipped members hold nesting past 128 levels or a lone surrogate escape (serde_json checks a member it ignores for syntax only) | refused whole, `BDH_ERR_DESERIALIZE`: the readers run on bayan's tree, and bayan refuses both anywhere in a document (pramana's ADR 007 row 16). A repeated key in a skipped member, refused too through 2.0, reads since 2.1, as in serde_json. A member the type reads is refused by both; the f64 and f32 reads are serde_json's with `float_roundtrip`, correctly rounded (ADR 0004) | A: the golden row keeps serde_json's value, its note naming this row; the harness accepts the port's refusal there and nowhere else |
| 17 | a fieldless enum holds only its variants | an enum is an integer, so any word can be passed as one. A member's value is its declaration index, from 0 (`BDH_STEVENS_EXPONENT_BRIGHTNESS` = 0). For a value that is no member, `bdh_<enum>_name` gives 0, an f64 property (`bdh_stevens_exponent_value`) gives NaN, and the JSON writer refuses with `BDH_ERR_INVALID_PARAMETER`, writing nothing; a fallible function that takes a member (`bdh_encoding_strength`, `bdh_posner_cueing_rt`, `bdh_visual_search_rt`, `bdh_regulate`, `bdh_basic_emotion_canonical_affect`, `bdh_stress_intensity`, `bdh_coping_effectiveness`, `bdh_social_comparison_shift`, `bdh_piaget_stage_typical_age_range`, `bdh_erikson_stage_typical_age_range`) refuses one with `BDH_ERR_INVALID_PARAMETER` before any work | unit tests (no golden token can name a non-member) |
| 18 | a slice parameter (`&[f64]`, `&[(f64, f64)]`) can't be invalid, so `satisfice(&[f64], f64) -> Option<usize>` can't fail | a slice is a pointer and a count (plan §8.3), checked first: a null pointer with n > 0, or a negative n, is `BDH_ERR_INVALID_PARAMETER`; a null pointer with n = 0 is the empty slice. So `bdh_satisfice(options, n, aspiration)` returns a Result, Ok(the index, or −1 for None, row 4), and a function 1.1.0 already makes fallible (`expected_utility`, `sequential_update`, `score_dimension`'s two slices) refuses the same way before its own checks | unit tests (no golden row holds an invalid pointer) |
| 19 | an infallible function with a `usize` parameter (`bridge::t_statistic_to_d_prime`, `t_statistic_to_cohens_d`, `f_statistic_to_eta_squared`) takes every usize, 2⁶³ and up included | the bare f64 stays: the word is read as the u64 it holds, as Rust reads a usize, so every 1.1.0 value is reachable (`t_statistic_to_cohens_d(1.0, usize::MAX, 1)` ≈ 1, 1.1.0's own test). Row 8's refusal has no Err to carry here | A/B by the function's class: these golden rows hold counts at and past 2⁶³ with 1.1.0's values, and no note |
| 20 | a method's `&self`, or a `&Struct` parameter, is never null; a small `Copy` struct (`Affect`) is passed by value | `self` is a pointer the caller passes, as is a struct parameter, by value in 1.1.0 or not (`Affect::distance`'s `other`, `classify_emotion`, `regulate`, `mood_congruent_bias`, `stress_intensity`'s `SecondaryAppraisal`). A fallible function returns `BDH_ERR_INVALID_PARAMETER` for a null one; an infallible function (`WorkingMemory::total_capacity`, `available_capacity`, `DualProcess::speed_ratio`; `profile_distance` and `profile_similarity` for either profile; `Affect::distance`, `intensity`, `angle`) returns its neutral value, 0 for a count and NaN for an f64, as the bridges map an invalid input to theirs; `classify_emotion` returns Happiness, what 1.1.0 returns for a NaN affect. Any other infallible function reads a null struct as one whose fields are NaN: `BasicNeeds::satisfaction` and `TaskValue::net_value` give NaN, `most_deprived` Relatedness and `predict_motivation` IntrinsicMotivation, as 1.1.0 does for NaN needs, and `kelley_attribution` Internal | unit tests (no golden row holds a null struct) |
| 21 | a `bool` parameter is `true` or `false` | a word: 0 is false, any other value true (`generation_effect`'s `generated`, `testing_effect`'s `success`, `visual_search_rt`'s `target_present`) | A: the golden rows hold 0 and 1; unit tests cover other words |
| 22 | an infallible function with a `u32` parameter (`likert_midpoint`) takes every u32 | the bare f64 stays, as row 19 keeps it for a usize. A word outside [0, 2³²) is no u32, and gives NaN, row 20's neutral value: row 8's refusal has no Err to carry here | unit tests (no golden row can hold a u32 outside its range) |
| 23 | `stress::burnout_risk` and `social::asch_conformity` compute `1 − e^(−x)` in two roundings, which cancel: every bit is lost for x below 2⁻⁵³ | since 2.1, `0 − expm1(−x)` with the correctly rounded expm1: one rounding, for every x ≥ 0, and still +0 at x = 0 (ADR 0005) | C, against the new operation order in both models |
| 24 | `psychophysics::fitts_law`, `psychophysics::hicks_law` and `learning::ebbinghaus_forgetting` round a quotient or a logarithm before log2, a product or exp magnifies it: up to 968, 1.28 and 502 ulp; and `fitts_law` gives `Ok(±∞)` where `2 · D` overflows or `(2 · D) / W` underflows | since 2.1.1 the quotient keeps its remainder and the logarithm its second f64: below 1 ulp everywhere, and `fitts_law` is finite for every D and W it takes (ADR 0005) | C, against the new operation order in both models; every golden row of the three below 1 ulp from its true value (`validate.py`) |

## Consequences

- **Positive** — each change is named, and the harness reports it by name, so a reader of a failing row knows
  whether it is a divergence or a defect.
- **Negative** — consumers moving from Rust adapt to every row; the migration guide (M6) covers each.
- **Neutral** — the list grows as milestones find more, and every new row needs its comparison column.

## Alternatives considered

- **Shape-for-shape ports**, errors carrying strings and constructors returning heap pointers: rejected. They leak
  on the bump heap, or need a struct as a `Result` payload, which Cyrius refuses.
- **A Rust 2.0 with the same changes:** rejected (ADR 0001). The Rust line ends at 1.1.0.
