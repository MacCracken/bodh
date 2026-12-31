# bodh: Rust 1.1.0 against the Cyrius port, benchmark by benchmark

Every one of 1.1.0's 48 criterion benches (`rust-old/benches/benchmarks.rs`) gets a Cyrius twin with the same name and
arguments, in its module's milestone (port plan §4.1, §9). Speed is **measured, not gated**: the port runs every
transcendental through a correctly rounded primitive (ADR 0003), where Rust calls glibc's, so the closed forms land at
several times Rust's time. The primitives are ganita's since 2.1.0, so a faster one there speeds up every closed form.

**The Rust column** is 1.1.0's sources (`rust-old/bench-history.csv`): per benchmark, the faster of the run labelled
`8a18564` (2026-12-02, taken under machine load) and the run labelled `a3192c6-dirty` at 2026-12-01T23:07:05Z, the
same sources before the 1.1.0 commit (`state.md`, M0 step 0). criterion's point estimate, rustc 1.100.0, x86_64.

**The Cyrius column** is `cyrius bench tests/<module>.bcyr` on the same machine: the mean of 10⁶ calls in one timed
batch, x86_64 ELF, Cyrius 6.7.18. Each twin keeps its result live (the Rust bench's `black_box`). Ratios are Cyrius ÷
Rust. The column is bodh **2.0.1**'s (2026-12-03, load average 4) but for `base_level_activation`, 2.0.2's; each
milestone's own numbers are in its note below, and each release's gains in the last three. 2.1.0 is faster in every
row, a median of 0.69 times 2.0.2's time, measured on a machine too loaded for this column: its note has the pairs.

| Benchmark | Milestone | Rust (ns) | Cyrius (ns) | Ratio |
|---|---|---|---|---|
| `attention/attentional_blink` | M3 | 7.02 | 33 | 4.7× |
| `attention/posner_cueing_rt` | M3 | 3.26 | 16 | 4.9× |
| `attention/visual_search_rt` | M3 | 3.49 | 16 | 4.6× |
| `bayesian/bayes_posterior` | M4 | 6.19 | 17 | 2.7× |
| `bayesian/conservative_updating` | M4 | 27.84 | 231 | 8.3× |
| `bayesian/sequential_update` | M4 | 23.46 | 49 | 2.1× |
| `bridge/t_statistic_to_d_prime` | M2 | 3.31 | 10 | 3.0× |
| `bridge/z_score_to_valence` | M2 | 12.12 | 123 | 10.1× |
| `cognition/attention_bottleneck` | M3 | 42.15 | 118 | 2.8× |
| `cognition/cognitive_load` | M3 | 11.63 | 41 | 3.5× |
| `cognition/nback_accuracy` | M3 | 7.30 | 69 | 9.5× |
| `decision/expected_utility` | M2 | 10.97 | 30 | 2.7× |
| `decision/probability_weighting` | M2 | 48.21 | 431 | 8.9× |
| `decision/prospect_theory_value` | M2 | 15.53 | 152 | 9.8× |
| `emotion/appraise` | M5 | 6.44 | 26 | 4.0× |
| `emotion/classify_emotion` | M5 | 13.46 | 40 | 3.0× |
| `emotion/yerkes_dodson` | M5 | 2.78 | 19 | 6.8× |
| `irt/item_information_2pl` | M2 | 5.37 | 33 | 6.1× |
| `irt/item_information_3pl` | M2 | 16.96 | 101 | 6.0× |
| `irt/rasch_probability` | M2 | 6.13 | 61 | 10.0× |
| `irt/test_information_2pl` | M2 | 39.10 | 404 | 10.3× |
| `irt/three_pl_probability` | M2 | 12.02 | 76 | 6.3× |
| `learning/ebbinghaus_forgetting` | M2 | 5.76 | 56 | 9.7× |
| `learning/power_law_of_practice` | M2 | 14.19 | 148 | 10.4× |
| `learning/rescorla_wagner` | M2 | 2.88 | 15 | 5.2× |
| `memory/base_level_activation` | M3 | 76.35 | 439 | 5.8× |
| `memory/encoding_strength` | M3 | 2.23 | 22 | 9.9× |
| `memory/retrieval_latency` | M3 | 6.67 | 59 | 8.8× |
| `memory/retrieval_probability` | M3 | 7.57 | 61 | 8.1× |
| `memory/spreading_activation` | M3 | 9.51 | 24 | 2.5× |
| `motivation/flow_state` | M5 | 2.39 | 15 | 6.3× |
| `motivation/goal_gradient` | M5 | 3.23 | 20 | 6.2× |
| `perception/criterion_c` | M4 | 17.73 | 71 | 4.0× |
| `perception/d_prime` | M4 | 14.68 | 68 | 4.6× |
| `psychometrics/cronbachs_alpha` | M4 | 118.70 | 528 | 4.4× |
| `psychometrics/profile_distance` | M4 | 2.17 | 20 | 9.2× |
| `psychometrics/split_half_reliability_10x50` | M4 | 255.07 | 1,691 | 6.6× |
| `psychophysics/fitts_law` | M2 | 5.59 | 25 | 4.5× |
| `psychophysics/fitts_law_shannon` | M2 | 5.67 | 114 | 20.1× |
| `psychophysics/hicks_law` | M2 | 5.75 | 22 | 3.8× |
| `psychophysics/stevens_power_law` | M2 | 14.44 | 150 | 10.4× |
| `psychophysics/weber_fechner` | M2 | 8.23 | 69 | 8.4× |
| `social/asch_conformity` | M5 | 8.80 | 72 | 8.2× |
| `social/social_impact` | M5 | 15.04 | 152 | 10.1× |
| `social/social_impact_diffusion` | M5 | 14.93 | 151 | 10.1× |
| `stress/burnout_risk` | M5 | 7.46 | 71 | 9.5× |
| `stress/resource_depletion` | M5 | 7.84 | 69 | 8.8× |
| `stress/stress_intensity` | M5 | 2.48 | 33 | 13.3× |

## Notes by part

- **M2 part 1, psychophysics** (2026-12-02): 5 of 5 twins, 5.0–22.9× Rust when first measured. Each function is a few nanoseconds of
  arithmetic around one primitive, so the ratio is the primitive's: `fitts_law(256, 4)` is log2 of an exact power of
  two (the primitive's fast path, 35 ns), while `fitts_law_shannon(256, 4)` is log2(65) through the full path (130 ns);
  `weber_fechner` is one ln (103 ns) and `stevens_power_law` one pow (166 ns). The primitives alone are in
  `tests/foundation.bcyr` (`port-parity.md` §4a).
- **M2 part 2, learning** (2026-12-02): 3 of 3 twins. `rescorla_wagner` has no primitive, and first ran at 47 ns
  against Rust's 2.88, which is four validator calls and their `_bdh_is_finite` calls. Written as single expressions,
  the validators take `#inline` (pramana's form), with the same bits on every row. Every closed form gains:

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
  | `psychophysics/fitts_law_shannon` | 132 ns | 131 ns |

  The table above has the after column. The M2 twins now run at 4.7–23.1× Rust.
- **M2 part 3, decision** (2026-12-02): 3 of 3 twins: prospect_theory_value (one pow) 182 ns, 11.7×;
  probability_weighting (three pows) 473 ns, 9.8×; expected_utility (three pairs, arithmetic) 40 ns, 3.6×. The
  machine carried other builds (load average 6–10), so each is the fastest of six runs (the last in `scripts/gates.sh`);
  the same twins measured up to 2.1× slower under that load. In isolation one `pow(100, 0.88)` takes 154 ns and the whole of prospect_theory_value
  177 ns.
- **M2 part 4, irt** (2026-12-02): 5 of 5 twins, 6.6–10.7× Rust. `item_information_2pl(0, 0, 1.5)` is e⁰, the
  primitive's exact case (37 ns); `test_information_2pl` is five items' logistic each (419 ns).
- **M2 part 5, bridge** (2026-12-02): 2 of 2 twins: t_statistic_to_d_prime (a sqrt and a division) 9 ns, 2.7×;
  z_score_to_valence (one tanh) 120 ns, 9.9×. **M2 is complete: 18 of 48 twins, 2.7–23.1× Rust**, the ratio set by the
  correctly rounded primitive each calls.
- **M3 part 1, cognition** (2026-12-02): 3 of 3 twins, 3.1–10.3× Rust. `attention_bottleneck` first measured 259 ns:
  a bottom-up merge sort in a work-table claim. Sorting a list of up to 32 saliences in the frame by a stable insertion
  sort brings it to 130 ns (3.1×), with the same golden rows passing.
- **M3 part 2, memory** (2026-12-02): 5 of 5 twins, 3.9–12.5× Rust. `base_level_activation` (853 ns) is five correctly
  rounded `pow(t, −0.5)` and one `ln`.
- **M3 part 3, attention** (2026-12-02): 3 of 3 twins, 5.4–6.9× Rust. `posner_cueing_rt` (22 ns) and
  `visual_search_rt` (24 ns) call no primitive: their time is the call, the enum check, the validators and the Result.
  `attentional_blink` (38 ns) is one correctly rounded `exp`; its square is the product. A range check in place of the
  generated name function saved 2 ns on posner_cueing_rt alone and was not taken, so every module keeps one membership
  rule. **M3 is complete: 11 of 11 twins, 3.1–12.5× Rust; 29 of 48 twins so far.**
- **M4 part 1, bayesian** (2026-12-02): 3 of 3 twins, 2.7–8.4× Rust, at a load average of 5. Under a load average of
  18 the same twins measured 39, 161 and 427 ns, about twice as slow. `conservative_updating` (235 ns) is two
  correctly rounded `ln` and one `exp`. `sequential_update` (64 ns, three items) stays on the odds loop: per item two
  validators, a division, a product and two `is_normal` bit tests. `_bdh_is_normal` as a single `#inline` comparison
  expression measured slower (76 ns) and was not kept.
- **M4 part 2, perception** (2026-12-02): 2 of 2 twins, 7.2–8.4× Rust, at a load average of 5. At (0.9, 0.1) both
  rates fall in the probit's central region, so each call is four degree-7 Horner folds and two divisions, no `ln`. A
  9-argument Horner helper measured 155 ns for `d_prime`, one function a coefficient table 134 ns, and the folds written
  out in place 123 ns (the three measured in alternation); the last is kept.
- **M4 part 3, psychometrics** (2026-12-03): 3 of 3 twins, 5.6–9.2× Rust, at a load average of 4.5; none calls a
  transcendental. The reliabilities first measured 775 ns (alpha, 5 × 10) and 2.82 µs (split-half, 10 × 50), adding
  each item's scores into the respondents' totals in memory, one item at a time, then a pass per check. Summing each
  respondent down the items in a local, in the same order (so the same bits), with `validate_sums`, the totals' sum
  and `is_zero_variance`'s scale taken in that pass, brings alpha to 663 ns and split-half to 1.85 µs, its two halves
  summed in one pass (a pass per half measured 2.35 µs). Each variant was measured in alternation in one binary.
  `profile_distance` (20 ns) is five differences, a sum of squares and a sqrt. **M4 is complete: 8 of 8 twins,
  2.7–9.2× Rust; 37 of 48 twins so far.**
- **M5 part 1, emotion** (2026-12-03): 3 of 3 twins, 2.9–7.6× Rust, at a load average of 3; none calls a
  transcendental. `classify_emotion` first measured 90 ns: a loop over the six emotions calling the generated table
  functions twice a step. The six steps written out in 1.1.0's order on the canonical affects' generated constants
  (`_BDH_BASIC_EMOTION_CANONICAL_AFFECT_<MEMBER>_<FIELD>`) take 39 ns (41 ns against 90 measured in alternation), the
  same rows. `appraise` (30 ns) writes the caller's `out`; `yerkes_dodson` (21 ns) is three validators and five
  operations. **40 of 48 twins so far.**
- **M5 part 2, stress** (2026-12-03): 3 of 3 twins, 10.5–15.3× Rust, at a load average of 4. `burnout_risk` (78 ns)
  and `resource_depletion` (83 ns) are each one correctly rounded `exp`. `stress_intensity` (38 ns, 15.3×) has the
  highest ratio of the arithmetic twins: three validators, the threat table and three `_bdh_clamp` calls around four
  operations, where Rust inlines everything into 2.48 ns. The clamps written inline as two comparisons each measured
  30 ns against 37 in alternation and were not taken: every module keeps one clamp, `_bdh_clamp`, which the
  toolchain's `#inline` declines (a body with control flow), so a faster clamp belongs in that helper, for every
  caller. **43 of 48 twins so far.**
- **M5 part 3, motivation** (2026-12-03): 2 of 2 twins, 7.4–7.9× Rust, at a load average of 4; no transcendental.
  `flow_state` (19 ns) is two validators, two range checks and five operations; `goal_gradient` (24 ns) three
  validators, a range check and five operations. **45 of 48 twins so far.**
- **M5 part 4, social** (2026-12-03): 3 of 3 twins, 9.8–12.2× Rust, at a load average of 6.5 (the faster of two runs).
  `asch_conformity` (86 ns) is one correctly rounded `exp`; `social_impact` (183 ns) and `social_impact_diffusion`
  (174 ns) are each one correctly rounded `pow`, the slowest primitive, which sets their ratio. **48 of 48 twins: every
  1.1.0 bench has its Cyrius twin.**
- **M5 part 5, development** (2026-12-03): 1.1.0 has no development bench, so no twin. **M5 is complete: 11 of 11
  twins, 2.9–15.3× Rust.**
- **2.0.1, P(-1)** (2026-12-03): eight changes, every result bit for bit as before (the golden corpus, and the
  helpers compared word for word on 2,000,000 random and every special f64): the validators, `_bdh_is_finite` and
  `_bdh_is_normal` as integer tests on the f64's bits; `_bdh_is_nan` as `x != x` under `#inline`; `_bdh_clamp01` as
  two compares; d′ and c's two probits with their four Horner folds interleaved; Cronbach's alpha with two items' and
  two respondents' folds side by side, and split-half's inner loop bounded by a pointer; `f64_from` where a count is
  already known non-negative; enum membership as a range check. 39 of the 57 benches (the twins and the primitives)
  are faster by more than 3 %; the primitives themselves are untouched, and move ±4 % with where their callers land.
  **The twins run at 2.1–20.1× Rust, from 2.7–23.1×.** Those that moved by more than 10 % (2.0.0 against 2.0.1, the
  same machine and method):

  | Twin | Rust (ns) | 2.0.0 (ns) | 2.0.1 (ns) | Ratio now |
  |---|---|---|---|---|
  | `perception/d_prime` | 14.68 | 121 | 68 | 4.6× |
  | `perception/criterion_c` | 17.73 | 125 | 71 | 4.0× |
  | `attention/visual_search_rt` | 3.49 | 25 | 16 | 4.6× |
  | `bayesian/sequential_update` | 23.46 | 71 | 49 | 2.1× |
  | `memory/spreading_activation` | 9.51 | 34 | 24 | 2.5× |
  | `learning/rescorla_wagner` | 2.88 | 21 | 15 | 5.2× |
  | `cognition/cognitive_load` | 11.63 | 55 | 41 | 3.5× |
  | `attention/posner_cueing_rt` | 3.26 | 21 | 16 | 4.9× |
  | `psychometrics/cronbachs_alpha` | 118.7 | 657 | 528 | 4.4× |
  | `decision/expected_utility` | 10.97 | 36 | 30 | 2.7× |
  | `motivation/flow_state` | 2.39 | 18 | 15 | 6.3× |
  | `memory/retrieval_latency` | 6.67 | 70 | 59 | 8.8× |
  | `psychophysics/hicks_law` | 5.75 | 26 | 22 | 3.8× |
  | `stress/resource_depletion` | 7.84 | 80 | 69 | 8.8× |
  | `emotion/appraise` | 6.44 | 30 | 26 | 4.0× |
  | `attention/attentional_blink` | 7.02 | 38 | 33 | 4.7× |
  | `motivation/goal_gradient` | 3.23 | 23 | 20 | 6.2× |
  | `memory/retrieval_probability` | 7.57 | 70 | 61 | 8.1× |
  | `psychophysics/weber_fechner` | 8.23 | 79 | 69 | 8.4× |
  | `memory/encoding_strength` | 2.23 | 25 | 22 | 9.9× |
  | `irt/item_information_2pl` | 5.37 | 37 | 33 | 6.1× |
  | `stress/stress_intensity` | 2.48 | 37 | 33 | 13.3× |

- **2.0.2** (2026-12-08): `base_level_activation` at decay 0.5 takes each term as a correctly rounded t^(-1/2)
  (`_bdh_cr_rsqrt`, 66 ns against pow's 152): 785 → 439 ns, 10.3× → 5.8× Rust (four runs interleaved with 2.0.1's
  code, 775–786 → 439–449 ns, load average 5; the row above is 2.0.2's). The time left is the five t^(-1/2) and one ln.
  The JSON readers' direct calls measured no change. Every other row is 2.0.1's.
- **2.1.0** (2026-12-24): cyrius 6.7.24 and ganita's own primitives, with the two `1 − e^(−x)` functions on expm1. Both
  releases' benches, 2.0.2 built by cyrius 6.7.18, ran in alternation, 21 rounds (51 for attention, irt, psychophysics
  and stress, 26 for the JSON rows), each figure the fastest round's mean. The machine carried other builds throughout (load average 60–85
  on 16 threads), so read the last column, not the times against the table above. An empty call, which every row
  includes, went from 4.7 to 1.9 ns. **Every twin is faster, by a median of 0.69×**, from 0.50×
  (`decision/prospect_theory_value`) to 0.89× (`attention/attentional_blink`). `burnout_risk` and `asch_conformity`
  gain less than `resource_depletion` and `ebbinghaus_forgetting`, as expm1 takes 88 ns where exp takes 77.

  | | 2.0.2 (ns) | 2.1.0 (ns) | 2.1.0 ÷ 2.0.2 |
  |---|---|---|---|
  | `attention/attentional_blink` | 66 | 58 | 0.89 |
  | `attention/posner_cueing_rt` | 33 | 21 | 0.62 |
  | `attention/visual_search_rt` | 32 | 22 | 0.69 |
  | `bayesian/bayes_posterior` | 42 | 32 | 0.78 |
  | `bayesian/conservative_updating` | 434 | 367 | 0.85 |
  | `bayesian/sequential_update` | 122 | 66 | 0.54 |
  | `bridge/t_statistic_to_d_prime` | 22 | 14 | 0.62 |
  | `bridge/z_score_to_valence` | 279 | 192 | 0.69 |
  | `cognition/attention_bottleneck` | 368 | 233 | 0.63 |
  | `cognition/cognitive_load` | 115 | 70 | 0.61 |
  | `cognition/nback_accuracy` | 152 | 105 | 0.69 |
  | `decision/expected_utility` | 80 | 51 | 0.64 |
  | `decision/probability_weighting` | 931 | 578 | 0.62 |
  | `decision/prospect_theory_value` | 373 | 185 | 0.50 |
  | `emotion/appraise` | 58 | 35 | 0.61 |
  | `emotion/classify_emotion` | 104 | 60 | 0.57 |
  | `emotion/yerkes_dodson` | 39 | 30 | 0.76 |
  | `irt/item_information_2pl` | 68 | 56 | 0.82 |
  | `irt/item_information_3pl` | 166 | 129 | 0.78 |
  | `irt/rasch_probability` | 107 | 80 | 0.75 |
  | `irt/test_information_2pl` | 688 | 503 | 0.73 |
  | `irt/three_pl_probability` | 127 | 99 | 0.78 |
  | `learning/ebbinghaus_forgetting` | 104 | 75 | 0.72 |
  | `learning/power_law_of_practice` | 320 | 181 | 0.57 |
  | `learning/rescorla_wagner` | 38 | 23 | 0.60 |
  | `memory/base_level_activation` | 1,048 | 641 | 0.61 |
  | `memory/encoding_strength` | 46 | 33 | 0.71 |
  | `memory/retrieval_latency` | 109 | 78 | 0.72 |
  | `memory/retrieval_probability` | 112 | 91 | 0.81 |
  | `memory/spreading_activation` | 53 | 38 | 0.71 |
  | `motivation/flow_state` | 38 | 26 | 0.67 |
  | `motivation/goal_gradient` | 44 | 31 | 0.70 |
  | `perception/criterion_c` | 165 | 109 | 0.66 |
  | `perception/d_prime` | 148 | 110 | 0.74 |
  | `psychometrics/cronbachs_alpha` | 1,110 | 929 | 0.84 |
  | `psychometrics/profile_distance` | 42 | 23 | 0.55 |
  | `psychometrics/split_half_reliability_10x50` | 5,703 | 3,092 | 0.54 |
  | `psychophysics/fitts_law` | 50 | 44 | 0.88 |
  | `psychophysics/fitts_law_shannon` | 239 | 150 | 0.63 |
  | `psychophysics/hicks_law` | 44 | 39 | 0.88 |
  | `psychophysics/stevens_power_law` | 267 | 168 | 0.63 |
  | `psychophysics/weber_fechner` | 142 | 97 | 0.68 |
  | `social/asch_conformity` | 139 | 106 | 0.76 |
  | `social/social_impact` | 324 | 190 | 0.59 |
  | `social/social_impact_diffusion` | 305 | 183 | 0.60 |
  | `stress/burnout_risk` | 126 | 105 | 0.83 |
  | `stress/resource_depletion` | 121 | 88 | 0.73 |
  | `stress/stress_intensity` | 69 | 42 | 0.61 |
  | exp, 2.0.2's vendored copy → ganita 1.5.1's | 105 | 77 | 0.74 |
  | ln, 2.0.2's vendored copy → ganita 1.5.1's | 142 | 96 | 0.67 |
  | log1p, 2.0.2's vendored copy → ganita 1.5.1's | 193 | 127 | 0.66 |
  | log2, 2.0.2's vendored copy → ganita 1.5.1's | 264 | 167 | 0.63 |
  | tanh, 2.0.2's vendored copy → ganita 1.5.1's | 312 | 164 | 0.53 |
  | pow(x, 0.88), 2.0.2's vendored copy → ganita 1.5.1's | 299 | 176 | 0.59 |
  | atan2, 2.0.2's vendored copy → ganita 1.5.1's | 258 | 147 | 0.57 |
  | `_bdh_validate_unit` | 8 | 4 | 0.59 |
  | `_bdh_clamp01` | 11 | 8 | 0.66 |
  | an f64's JSON text | 3,604 | 1,520 | 0.42 |
  | an f32's | 1,008 | 480 | 0.48 |
  | a usize's | 160 | 83 | 0.52 |
  | a two-f64 struct's | 9,748 | 4,058 | 0.42 |
  | reading an f64, "0.30000000000000004" | 2,496 | 889 | 0.36 |
  | reading an f32, "0.7" | 1,161 | 498 | 0.43 |
  | reading an f32 at a midpoint | 5,540 | 3,679 | 0.66 |
  | reading a four-field struct | 9,549 | 4,692 | 0.49 |
  | `bdh_err_from_json` | 3,092 | 1,161 | 0.38 |
  | a work-table claim and release | 44 | 30 | 0.68 |
- **2.1.1** (2026-12-31): Fitts', Hick's and Ebbinghaus' laws keep what their quotient's rounding drops (ADR 0005). The
  benches of 2.1.0's sources and 2.1.1's, both on cyrius 6.7.24, in alternation, six rounds, each figure the fastest
  round's mean, at a load average of 18 to 23 on 16 threads. The rows with other arguments are new: 1.1.0's own bench
  the exact cases, a whole logarithm and a quotient without a remainder.

  | | 2.1.0 (ns) | 2.1.1 (ns) | 2.1.1 ÷ 2.1.0 |
  |---|---|---|---|
  | `learning/ebbinghaus_forgetting`, (1, 2) | 74 | 108 | 1.46 |
  | `learning/ebbinghaus_forgetting(10, 3)` | 72 | 149 | 2.07 |
  | `psychophysics/fitts_law`, (256, 4) | 45 | 40 | 0.89 |
  | `psychophysics/fitts_law(256, 5)` | 149 | 144 | 0.97 |
  | `psychophysics/hicks_law`, (8, 1) | 41 | 43 | 1.05 |
  | `psychophysics/hicks_law(7, 0.155)` | 142 | 174 | 1.23 |

