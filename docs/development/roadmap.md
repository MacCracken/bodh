# Roadmap

> State lives in [`state.md`](state.md); this file is the sequencing. The plan of record for the port is
> [`bodh-port-plan.md`](bodh-port-plan.md) (ADR 0001).

## 2.0.0 — the Cyrius port ✅

Rust 1.1.0 is the final Rust release and the functional spec, frozen in `rust-old/`; the oracle is Python with MPFR.
Milestones (plan §7):

- **M0** — freeze, scaffold, oracle, probes ✅
- **M1** — foundation: error codes, validators, correctly rounded primitives, JSON core, work tables ✅
- **M2** — closed forms: psychophysics, learning, decision, IRT, bridge ✅
- **M3** — cognition, memory, attention ✅
- **M4** — Bayesian inference, perception (AS241), psychometrics ✅
- **M5** — emotion, stress, motivation, social, development ✅
- **M6** — release 2.0.0: ledger, surface parity, benchmark record, example, migration guide, CI on three targets ✅

## After 2.0.0

- **2.0.x** changes no API: retire `rust-old/`, help consumers move, convert the upstream stand-ins as their
  libraries ship, performance and docs.
- **2.1.x** takes the known model limitations below, and the accuracy misses probe P7 found (`port-parity.md` §3,
  §5):
  - the probit: AS241 in 1.1.0's operation order is up to 5.9 ulp from Φ⁻¹; bring it within 1 ulp;
  - the psychophysics log forms near a zero result. weber_fechner's ln(S / S0), fitts_law's log2(2D / W) and the
    Shannon form's log2(D / W + 1) round their argument before the log, up to 968 ulp off in a study's range. The
    Shannon form gives 0 for D / W < 2⁻⁵³. The fix is log1p of the exact difference, or a correctly rounded
    log2(1 + x);
  - the Ebbinghaus curve: exp(−t / S) carries the quotient's rounding times |t / S|, up to 473 ulp in a study's
    range (t / S near 600). The fix is exp of the quotient with its exact remainder (t − q·S by FMA);
  - the decision sums. `expected_utility`'s Σ p·u and `anchoring_bias`'s a + k·(t − a) lose bits to cancellation, up
    to 1,200 and 116 ulp in a study's range; compensated summation and the (1 − k)·a + k·t form would fix them.
    `probability_weighting`'s `|p − 1| < EPSILON` shortcut returns exactly 1 at p = 1 − 2⁻⁵³, where w is about 2⁻³²
    below 1;
  - IRT information in the tails. `item_information_2pl` / `_3pl` take 1 − P from the rounded P, so where P nears 1
    they lose up to 1.1·10⁷ ulp in a study's range (θ − b ≈ 7, a ≈ 2.4), and give 0 once P rounds to 1. The fix is
    Q = 1 − P from the logistic of −x, and P·Q from e^−x / (1 + e^−x)²;
  - ACT-R memory near a zero result. `base_level_activation` takes ln of a rounded sum, up to 3·10⁴ ulp where the
    sum is near 1 (B near 0); `spreading_activation`'s B + Σ W·S cancels when B is negative, up to 2,010 ulp; and
    `retrieval_probability` carries its exponent's rounding through exp, up to 16 ulp;
  - inhibition of return at its crossover. `benefit · (1 − 2σ)` cancels where σ nears ½: up to 4·10⁴ ulp in a
    study's range, and every bit lost within 2⁻²⁰ of the crossover. The same function is `−benefit · tanh(y / 2)`
    for y = (soa − crossover) / scale, which a correctly rounded tanh evaluates to within 2 ulp. (The attentional
    blink near its floor, `baseline − depth · curve` near 0, also loses bits, but there the function itself is
    ill-conditioned in its inputs: a fused multiply-add would leave exp's rounding.)
  - Bayesian updating near a zero result. `conservative_updating` always, and `sequential_update` past the normal
    range, go through log-odds, so the logistic carries the log-odds' rounding times their magnitude: up to 823 ulp for
    a prior of 10⁻²⁶⁶, and 164 ulp on 1.1.0's own there-and-back chains (an absolute 10⁻¹⁴ at ½). The odds form
    keeps the relative precision: `O · LR^c` on a correctly rounded pow, and the chain's product kept as a mantissa
    and a binary exponent instead of falling back to logs.
  - stress near a zero exposure. `burnout_risk`'s `1 − e^(−x)` cancels for a small exposure x, though the risk
    itself, ≈ x, is well-conditioned: up to 2.7·10⁴ ulp in a study's range, and every bit lost below 2⁻⁵³ (the risk
    rounds to 0). The fix is `−expm1(−x)`, with a correctly rounded expm1; `social::asch_conformity`'s
    `1 − e^(−k · n)` has the same flaw for a small k · n (every bit lost at k = 10⁻¹⁷, n = 1) and the same fix.
    `resource_depletion` takes exp of the
    rounded product `rate · stress · duration`, up to 72 ulp in a study's range (the Ebbinghaus pattern above; the fix
    is the product kept exact into exp).
- **Later:** the candidate additions below, each on the oracle from day one.

## v1.0 Criteria (met)

- 80%+ test coverage
- All formulas validated against published reference values
- Full documentation with academic citations
- Stable public API

## v1.1 (released 2026-12-01)

- MSRV 1.100, dependency refresh, genuine `no_std + alloc` support
- P(-1) audit: log-odds Bayesian updating, exact effect-size conversions,
  AS241 probit, input validation and overflow reporting across modules
- See CHANGELOG for the full list

## Known model limitations (documented, not yet changed)

These are calibration issues the audit found but did not change, because a
fix means a new model or rests on empirical values that still need checking
against primary sources:

- `social::asch_conformity` — exponential group-size curve cannot produce
  Asch's S-shape; linear unanimity understates the partner effect. Candidate:
  Tanford & Penrod (1984) Social Influence Model, plus a `dissenters` input.
- `emotion::classify_emotion` — no neutral category; Anger and Fear differ
  only in intensity in a 2-D circumplex. Candidate: PAD (dominance) affect,
  optional neutral threshold, re-checked placements (Russell, 1980).
- `emotion::regulate` — treats expressive suppression as down-regulating felt
  affect; Gross (1998) found it does not, and raises sympathetic arousal.
- `cognition::nback_accuracy` — no chance floor; consider SDT d′ scoring.
- Classifiers taking public-field structs (`kelley_attribution`,
  `predict_motivation`, `classify_flow_channel`) give unspecified results for
  NaN; consider validated constructors.

## Candidate additions

### Decision & Bayesian
- Full Cumulative Prospect Theory valuation of a prospect (rank-dependent
  weights, γ⁺ = 0.61, γ⁻ = 0.69); Prelec (1998) weighting
- Sequential-sampling choice/RT models (drift-diffusion, LBA)
- Grether (1980) / Benjamin (2019) biased-updating model (separate prior and
  likelihood weights); multi-hypothesis and Beta-Binomial updating

### Learning & Memory
- ACT-R fan effect `S_ji = S − ln(fan)`, source division `W/n`, activation
  noise, retrieval-failure latency, optimized-learning approximation,
  Pavlik & Anderson (2005) spacing-dependent decay
- Rescorla-Wagner compound-trial helper; TD/Q-learning with softmax choice;
  Pearce-Hall and Mackintosh associability; Herrnstein's matching law
- Power-law and FSRS/SM-2 forgetting and scheduling (Wixted & Ebbesen, 1991)

### Measurement
- SDT: β, A′/A, B″, hit/false-alarm corrections (log-linear, 1/2N),
  constructor from counts, unequal-variance d_a / ROC, m-AFC d′
- IRT: D-scaling parameter, normal-ogive models, 3PL/4PL test information,
  θ estimation (MLE, EAP/MAP, WLE), polytomous models (GRM, GPCM)
- Reliability: McDonald's ω, general Spearman-Brown prophecy, SEM,
  alpha-if-item-deleted, corrected item-total correlations, Guttman λ2,
  Pearson profile correlation, Armor's θ, `score_dimension` with explicit
  scale minimum
- Psychophysics: psychometric-function fitting (with guess and lapse rates),
  adaptive staircases (Levitt, QUEST), ISO 9241-411 effective width and
  throughput, Hick-Hyman with unequal probabilities

### Affect, Motivation, Social, Stress
- Affect dynamics (decay, mood as integrated affect); Scherer CPM / OCC
  appraisal-to-emotion tables
- Temporal Motivation Theory (Steel & König, 2006); SDT need frustration
- Dynamic Social Impact Theory; Weiner's attribution dimensions
- Maslach burnout dimensions; Karasek demand-control; JD-R; allostatic load

### Bridge
- Effect-size suite returning `Result`: d ↔ r, Hedges' g, log-OR ↔ d,
  η² ↔ ω², Fisher z, confidence intervals
