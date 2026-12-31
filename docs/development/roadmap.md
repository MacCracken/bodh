# Roadmap

> State lives in [`state.md`](state.md); this file is the sequencing. Released work is in
> [`CHANGELOG.md`](../../CHANGELOG.md) and the port's record in [`bodh-port-plan.md`](bodh-port-plan.md) and
> [`port-parity.md`](port-parity.md).

**Released.** 2.0.0 (2026-12-03), the Cyrius port of the Rust crate 1.1.0; 2.0.1 (2026-12-03), its P(-1)
hardening: the JSON readers' own nesting bound, the conversion-ledger check, eight bit-identical speedups and the
upstream addenda filed; 2.0.2 (2026-12-08), for bhava's re-pin: kimiya 2.0.2's tables as `const` literals (with
pramana 2.0.2 and ushma 2.0.1), no function pointer left to keep the JSON readers alive, a correctly rounded t^(-1/2)
for ACT-R's d = 0.5, and bhava's call shapes labelled in the corpus; and 2.1.0 (2026-12-24), on cyrius 6.7.24: every
upstream stand-in retired (ledger L1–L9), 2.1's accuracy rule (ADR 0005) and its wave b; and 2.1.1 (2026-12-31): Fitts',
Hick's and Ebbinghaus' laws below 1 ulp, for kiran. The Rust line ended at 1.1.0
(2026-12-01) and gets no further releases.

**The release lines.** A 2.0.x patch changes no API and no output. A minor (2.1, 2.2, …) may add API, and 2.1 alone
changes outputs, in the last bits only, where an accuracy fix brings a result closer to the exact value. A model that
replaces an existing one ships as a new function in a themed minor, beside the old one, which is deprecated there and
removed at 3.0 (CLAUDE.md: no break without a major). Every change goes through both oracle models, the golden rows
and the gates on three targets.

**bhava 3.0**, the Cyrius port of bhava 2.1.0, pins bodh by tag under its `psychology` feature (2.0.1, then 2.0.2)
and calls 11 items through its psychology bridge: `Affect::new`, `classify_emotion`, `appraise`,
`RegulationStrategy::effectiveness`, `yerkes_dodson`, `mood_congruent_bias`, `kelley_attribution`, `cronbachs_alpha`,
`base_level_activation`, `retrieval_probability` and `cognitive_load`. Its builds must be warning-free and its golden
rows follow bodh's bits. So a change below that moves one of those outputs or deprecates one of those functions is
announced to bhava before its tag, and ships opt-in (a new function, or a new name for the new behaviour) unless bhava
agrees to take it in place at its next re-pin. The corpus's `bhava: <call>` rows show which rows such a change moves.

The plan below takes 2.0.1's external review (2026-12-03, `port-parity.md` §10). Its measured findings, against MPFR at
320–600 bits, are quoted as measured; a proposal not yet measured or sourced is marked *proposed*.

## Upkeep (any release; no API or output change)

- **Retire `rust-old/`** once nothing reads it. `scripts/surface_parity.py` and `scripts/rust_test_ledger.py` read it
  today: their records, `surface-parity.md` and `rust-test-ledger.md`, stay as the port's history, and the scripts go
  with the folder. The golden models (`scripts/golden/`) read `rust-old/src` too, so each must first keep the text it
  transcribes.
- **Consumers.** bhava 3.0 (Cyrius) pins 2.0.2; bhava 2.x (Rust) stays on the crate 1.x. The corpus
  labels bhava's call shapes (`bhava: <call>`, as 2.1.0 makes them): its emotion and social calls since 2.0.0, its
  memory, cognition and psychometrics calls since 2.0.2.
- **Upstream requests** for 2.1's remaining waves. Neither is in cyrius 6.7.24's ganita 1.5.1 (each a ganita release and
  a toolchain that carries it, then a `cr_verify.py` sweep):
  - `log2p1`, correctly rounded (IEEE 754-2019 recommended, C23; CORE-MATH has it): no longer needed since 2.1.1, but
    one rounding fewer than the series;
  - `erf` and `erfc` returning a double-double, for the probit's Newton step.
- **The oracle.** `scripts/golden/mpfr_ref.py` has MPFR's `expm1` since 2.1.0. Add its `erf`, `erfc` and `log2p1` (MPFR
  4.2.2 has all three) with the waves that need them.
- **New P7 probes:** IRT probabilities in the lower tail (P ≈ eˣ carries x's rounding times |x|; *proposed*: 10–25 ulp
  at x ≈ −17), `retrieval_latency`, `nback_accuracy`'s exp, the attentional blink.
- **Doc corrections** (comments only):
  - `asch_conformity`: 0.37 is Asch's mean with 7–9 confederates, not a ceiling; the plateau at 3–4 is Asch's claim,
    only partly supported (Bond 2005, doi:10.1177/1368430205056464); the partner effect is nearer −83 % than −75 %;
  - `nback_accuracy`: the chance floor is 1 − π for a target rate π (0.67–0.8 at usual rates), not 0.5;
  - `regulate`: reappraisal's d+ = 0.36 is the cognitive-change *process* figure (Webb, Miles & Sheeran 2012,
    doi:10.1037/a0027600; its subtypes 0.23, 0.36 and 0.45);
  - Hick's law: name the log₂ n and log₂(n + 1) forms.
- **Performance**, bit-identical: 2.0.1 took the review's eight measured changes; the bit-select `_bdh_max0` /
  `_bdh_min1` measured mixed and wait for a better form. 2.0.2 took base_level_activation's d = 0.5 path (a correctly
  rounded t^(-1/2), 1.8× on its bench twin). Its remaining time is the one correctly rounded ln (59 ns) and the five
  t^(-1/2) (66 ns each against pow's 152); a faster pow upstream would help every other decay.

## 2.1 — accuracy (outputs change in the last bits)

The accuracy misses probe P7 found (`port-parity.md` §5–8), in waves by what each needs, under
[ADR 0005](../adr/0005-accuracy-of-composite-functions.md)'s rule. Each moves its golden rows toward the exact value,
through both models. Wave b shipped in 2.1.0. Validated constructors for the public-field structs (`kelley_attribution`,
`predict_motivation`, `classify_flow_channel` give unspecified results for NaN) come here too, as additive API.

**Wave a: needs only `_bdh_two_prod`, a TwoSum beside it and the correctly rounded primitives:**
- **One helper, exp of a double-double argument**, exp(hi)·(1 − lo), with the quotient kept with its exact remainder
  (r = t − q·S; Boldo & Daumas 2002):
  - Ebbinghaus, `exp(−t / S)`: shipped in 2.1.1, from up to 502 ulp to at most 0.75, by 2^-k · (1 + expm1) in
    `_bdh_exp_neg_quotient`, which the others below can take;
  - `resource_depletion` (rate · stress · duration as TwoProducts), `retrieval_probability`, `retrieval_latency`.
    **bhava 3.0 calls `retrieval_probability`** (noise 0.4): its 63 `bhava: retrieval_probability` rows move. Ship it
    opt-in or announce it to bhava first (the consumer rule above);
  - IRT: Q = σ(−x) and P·Q = e^−|x| / (1 + e^−|x|)² remove the cancellation, and an exact x = a(θ − b) (TwoSum,
    TwoProduct, the helper) removes the argument's rounding. `item_information_2pl` / `_3pl` near P = 1: 6.5·10⁷ ulp
    now, 15.4 with the cancellation removed alone, 4.6 with both (measured). The 3PL as a²(1 − c)·P\*²Q\*/P, with P\*
    and Q\* from the same e, avoids both P − c and 1 − P (*proposed*).
- **Decision sums: a compensated dot product (Dot2; Ogita, Rump & Oishi 2005), not compensated summation.**
  `expected_utility` cancelling to 10⁻¹⁴: 1.9·10¹⁷ ulp now, the same with a compensated sum of rounded products,
  5.9 ulp with Dot2 (measured). The same for `spreading_activation`'s B + Σ W·S (up to 2,010 ulp).
- **`anchoring_bias`, error-free:** TwoSum(t, −a), TwoProduct(k, d), a compensated sum: ≤ 0.56 ulp in every case. The
  convex form (1 − k)·a + k·t fixes only same-sign endpoints (1.7·10⁵ → 1.23 ulp); across a zero crossing both forms
  lose about 10¹⁵ ulp (measured).
- **`probability_weighting`:** drop the `|p − 1| < EPSILON` shortcut (it returns 1 at p = 1 − 2⁻⁵³, where w is about
  2⁻³² below 1); 1 − p is exact for p ≥ ½.
- **Inhibition of return** as `−benefit · tanh(y / 2)`, y = (soa − crossover) / scale: up to 4·10⁴ ulp now, every bit
  lost within 2⁻²⁰ of the crossover; ≤ 2 ulp with tanh (*proposed*).
- **Weber-Fechner** near S = S0: log1p((S − S0) / S0), where S − S0 is exact (Sterbenz) for S0/2 ≤ S ≤ 2·S0; up to 968
  ulp now.
- **ACT-R base level near B = 0** is ill-conditioned (cond ≈ d / |B|; Blanchard, Higham & Higham 2021). Keep the power
  sum; a compensated (Neumaier) sum and log1p(S − 1) near S = 1 reach forward stability: 7.0·10⁹ ulp now, 8.6·10⁸ after
  (≈ cond·u), against 1.1·10¹⁰ for a shifted log-sum-exp, which makes it worse (measured, 6,000 histories). Gate at
  k·cond·u; keep log-sum-exp for the overflow and underflow fallback only. **bhava 3.0 calls `base_level_activation`**
  (d = 0.5, ages in seconds): an in-place change moves its golden rows when it re-pins, so ship it opt-in or announce
  it to bhava first. The d = 0.5 terms are already correctly rounded (2.0.2's t^(-1/2)); only the sum and the ln
  change.
- **Bayesian updating** keeps the odds form `O · LR^c`; long chains take Graillat's compensated product (IEEE TC 58(7),
  2009), and the product a mantissa and a binary exponent instead of the log-odds fallback, which carries the
  logistic's condition |x| (823 ulp at a prior of 10⁻²⁶⁶; 164 ulp on 1.1.0's there-and-back chains).

**Wave b: shipped in 2.1.0.** `burnout_risk`'s and `asch_conformity`'s `1 − e^(−x)` is `0 − expm1(−x)`, on ganita's
correctly rounded `expm1`: both functions within 1.8 ulp over a study's range, and no bit lost near 0
(`port-parity.md` §12). Left for a later patch of the line: `burnout_risk`'s product `i · d`, which can leave the normal
range before its division by r.

**Wave c:** Fitts' law and Hick's shipped in 2.1.1, within 0.6 ulp, on `_bdh_log2_quotient`, an atanh series in two
f64s that needs no `log2p1`. The Shannon form is left, with its 0 for D / W < 2⁻⁵³ (up to 8.7·10¹⁵ ulp now): log2(1 + D / W)
is the same series at s = D / (D + 2W).

**Wave d: needs `erf` / `erfc` returning a double-double:** the probit, AS241 then one Newton step whose residual
Φ(x₀) − p is computed beyond binary64 (erf in |q| ≤ 0.425, erfc in the tails): ≤ 0.50 ulp everywhere (measured on
15,000 p), against up to 5.9 ulp now (P7). A Newton step on a binary64 erfc reaches 1.75 ulp in the tails but stays
at 4.4 in the centre. d′ and c change with it, and a public forward Φ, which 2.2 needs, comes free.

## 2.2 — measurement and player modelling (additive)

For bhava's psychometric validation and joshua's player models. Needs 2.1 wave d for Φ.
- **Signal detection:** the log-linear correction H = (h + ½)/(N + 1) (Hautus 1995) and 1/(2N), a constructor from
  counts (d′ now refuses rates of 0 and 1, which game logs give routinely), β, 2AFC d′ = √2·z(Pc), and n-back scoring
  as d′ and c (Meule 2017) beside `nback_accuracy`.
- **IRT:** a D-scaling parameter (1.702; Camilli 1994), 3PL/4PL test information, the graded response (Samejima 1969)
  and generalized partial credit (Muraki 1992) models for Likert items, and θ estimation: EAP on fixed nodes (Bock &
  Mislevy 1982), ML, MAP and WLE (Warm 1989) as capped Newton steps.
- **Reliability:** general Spearman-Brown, SEM = SD·√(1 − r), the reliable change index (Jacobson & Truax 1991),
  alpha-if-item-deleted, corrected item-total r, ω from supplied loadings, ICC (Shrout & Fleiss 1979), Pearson profile
  r, Cohen's κ, `score_dimension` with a scale minimum.
- **Effect sizes:** Hedges' g, d ↔ r with unequal n, log-OR ↔ d, ω², Fisher z confidence intervals (Borenstein et al.
  2009).
- **Player modelling:** an Elo learner model (Pelánek 2016), Glicko-1 (Glickman 1999; its worked example, 1464.106 and
  151.399, is a ready golden row), Bayesian knowledge tracing (Corbett & Anderson 1995), PFA.
- **Psychophysics:** ISO 9241-411 effective width (4.133·SD) and throughput, Hick-Hyman with unequal probabilities,
  Levitt and Kaernbach staircases, ψ = γ + (1 − γ − λ)·F and its inverse.

## 2.3 — decision and learning dynamics (additive)

For agnosai's agents and kiran's NPCs. The Beta-Binomial needs lgamma, which ganita 1.5.1 does not have.
- **Choice:** softmax / Luce / logit quantal response; full cumulative prospect theory (TK92: α = β = 0.88, λ = 2.25,
  γ = 0.61, δ = 0.69); Prelec weighting; delay discounting (exponential, hyperbolic A/(1 + kD) (Mazur 1987), β-δ
  (Laibson 1997)).
- **Belief:** biased updating ln O′ = c·ln LR + d·ln O (Benjamin 2019); multi-hypothesis updating, its normaliser by
  log-sum-exp (Blanchard, Higham & Higham, Algorithm 4.1); Beta-Binomial.
- **ACT-R** (7.30 reference manual): the fan effect S_ji = S − ln fan, retrieval noise from a caller's uniform
  (ε = s·ln(u / (1 − u)), no RNG state), failure latency F·e^(−f·τ), optimized learning with Petrov's (2006) hybrid,
  utility learning; blending / instance-based learning.
- **Learning:** TD and Q-learning steps with softmax, the Rescorla-Wagner compound trial, the matching law,
  power-law forgetting (Wixted & Ebbesen 1991), SM-2, FSRS (a pinned version: 4.5 and 5 use F = 19/81, C = −0.5);
  EZ-diffusion forward and inverse (Wagenmakers et al. 2007), its mean decision time written (a/2v)·tanh(va/2s²) so
  that v = 0 is defined.

## 2.4 — affect and social (additive; replaces the known model limitations)

Each replacement is a new function beside the old, which is deprecated here and removed at 3.0. OU dynamics need an
exact step's expm1, which ganita has. **A deprecation reaches bhava 3.0**: cyrius warns at every call of a
`#deprecated` function, and bhava's builds must be warning-free. The PAD affect would likely supersede
`classify_emotion` and `Affect::new`, and regulation by channel `RegulationStrategy::effectiveness`, all three bhava
calls. Announce each to bhava before its tag, and deprecate only once bhava has moved, or keep the old name
undeprecated until 3.0.
- **Affect in PAD with a neutral state** (Russell & Mehrabian 1977, via Gebhard 2005's ALMA): dominance separates
  anger (−0.51, 0.59, +0.25) from fear (−0.64, 0.60, −0.43), which today differ only in intensity; a neutral
  threshold as a parameter (Becker-Asano & Wachsmuth 2010; no published standard). Source the placements from Russell
  & Mehrabian or Mehrabian, not Russell 1980, which has no disgust, surprise or dominance. Today's Fear arousal (0.8
  against Anger's 0.7) has no support.
- **Regulation by channel:** felt affect, expression, and an optional physiological cost. Suppression leaves felt
  negative affect unchanged, lowers felt positive affect (Gross & Levenson 1997), and lowers expression strongly
  (d = 0.90); its physiological cost is small and inconsistent (Webb et al. 2012; Zaehringer et al. 2020). Today's
  0.3 on felt affect is too high.
- **Conformity:** the Social Influence Model as a shape factor normalised to I(0) = 0, with a `dissenters` count (a
  true partner about ×0.25, an extreme dissenter about ×0.3). Tanford & Penrod's printed exponent 1.75 is probably
  1.175 (Bond 2005, note 2), and the meta-analyses favour the SIM over a straight line only below two confederates
  (Bond & Smith 1996; Bond 2005): record the choice in an ADR.
- **n-back as a generative model:** d′(n) falling with load, H and F from d′ and a criterion, accuracy πH + (1 − π)(1 −
  F), so its floor is 1 − π.
- **Also:** ALMA's OCC → PAD table and Big Five → default mood (check the neuroticism sign against Mehrabian 1996
  first), Ornstein-Uhlenbeck affect dynamics (Kuppens et al. 2010) as an exact step, Temporal Motivation Theory (Steel
  2007), Weiner's attribution dimensions, a Dynamic Social Impact step.

## 3.0

Removes what 2.2–2.4 deprecate.

## Later, or not planned

- **Later:** the Navarro-Fuss diffusion density (needs sin), LBA (needs Φ), QUEST on a caller's grid, Scherer CPM and
  the Karasek classifier.
- **Not planned**, each for its reason: A′ and B″ (not nonparametric; Pastore et al. 2003); d_a / A_z (needs a fitted
  zROC slope); m-AFC d′ (quadrature and a root-find); Armor's θ (an eigenvalue); psychometric-function fitting and IRT
  calibration (EM, beyond a closed-form library); Pearce-Hall and Mackintosh (laboratory-only); need frustration (a
  scale without dynamics); Maslach (a proprietary instrument); JD-R (no equations); allostatic load (relative to a
  sample); TrueSkill (Microsoft's licence and patent; Weng-Lin 2011 if one is needed).
