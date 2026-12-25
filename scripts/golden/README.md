# scripts/golden — bodh's oracle: the golden corpus, from Python and MPFR

The reference is **accuracy** ([ADR 0001](../../docs/adr/0001-cyrius-port-with-python-oracle.md)). Every golden value is
its bodh 1.1.0 function transcribed in Python from [`rust-old/src`](../../rust-old/src) (read as text), evaluated in
binary64 in the source's operation order, with every transcendental correctly rounded by MPFR. From 2.1 a function named
in [ADR 0005](../../docs/adr/0005-accuracy-of-composite-functions.md) is evaluated in that ADR's order instead. A golden
value is never an implementation's printed bits. **No Rust is built or run**: the functional spec is only read.

```sh
python3 -I -B scripts/golden/gen.py .                 # write tests/golden/ and the generated Cyrius sources
python3 -I -B scripts/golden/gen.py . --check         # regenerate in memory; every file must be byte-identical
python3 -I -B scripts/golden/gen.py . --digests       # tests/golden/ against digests.txt
python3 -I -B scripts/golden/gen.py . --write-digests # record them, after a deliberate change
python3 -I -B scripts/golden/validate.py .            # every row against the second, independent model
python3 -I -B scripts/golden/mpfr_ref.py              # the MPFR binding's self-checks
python3 -I -B scripts/golden/rustsrc.py .             # list the constants read from rust-old/src
python3 -I -B scripts/golden/cr_verify.py             # the correctly rounded primitives vs MPFR, ELF/PE/aarch64
python3 -I -B scripts/golden/cr_verify.py --quick     # a tenth of the bulk (the routine gate)
```

Needs Python 3 (standard library only) and MPFR 4.x (`libmpfr.so.6`, through `ctypes`). Nothing else: no pip
package, no numpy, no mpmath, no Rust toolchain. The corpus takes under a second to generate.

## What's here

| File | Role |
|---|---|
| `gen.py` | Writes `tests/golden/<module>.tsv` and `modules.txt`, plus the generated Cyrius sources: `src/constants.cyr`, `tests/constants_rows.cyr`, and a science module's `src/<module>_data.cyr`; and the example's output, `docs/examples/basic.expected`. Checks freshness (`--check`) and the digests |
| `emit/m_<module>.py` | One per module: its input grid and its outputs from the first model, and (`sources()`) the Cyrius files generated from the same reading |
| `emit/model.py`, `emit/enumrows.py`, `emit/structrows.py` | What every science module's model shares: 1.1.0's validators, the correctly rounded primitives, IEEE division, the edge grid, the row loop (keyed on the wire text, so signed zeros survive); each enum's table and JSON rows; each struct's JSON rows |
| `emit/example.py` | `rust-old/examples/basic.rs` transcribed on the first model's functions: `docs/examples/basic.expected`, each value printed as Rust's `{x:.p}` and refused within 10⁻⁶ of a rounding tie (validate.py re-derives it from basic.rs's text and the golden rows) |
| `emit/datafile.py` | A module's fieldless enums (members in declaration order, serde names) and their `match self` literal tables, generated into `src/<module>_data.cyr` |
| `emit/semantics.py` | The first model of Rust's f64 semantics (max / min / clamp, the −0.0 sum, `usize as f64`, f32 arithmetic) |
| `emit/tsv.py`, `emit/grids.py` | The format-1 codec, and the deterministic grids (from pramana's) |
| `rustsrc.py` | The first reading of `rust-old/src`: library code without tests or comments, every `const`, every std constant named, each fieldless enum's variants and docs, and each `match self` table of f64 literals |
| `validate.py` | The second reading and model of every row, written apart from the first with other methods (port plan §3.2). Refuses a correction overlay (`*.cr.tsv`) |
| `mpfr_ref.py` | The MPFR binding: binary64 results correctly rounded, subnormals and overflow included |
| `cr_verify.py` | The dense sweep of ganita's correctly rounded exp, ln, pow, atan2, tanh, log1p, log2 and expm1 (`lib/ganita.cyr`) and bodh's t^(-1/2) against MPFR on three targets: about 10⁶ arguments per function, the accurate path forced on 10⁵, ganita's thresholds recomputed (from ushma's) |
| `digests.txt` | One sha256 per corpus file (port plan D12) |

## The corpus

**Generated, never committed** (port plan D12): `tests/golden/` is in `.gitignore`; `digests.txt` is committed. CI
regenerates the corpus and checks the digests before `cyrius test`. Because the reference is MPFR's correctly rounded
value, not a libm's bits, any host gives the same bytes; the header names no library version for that reason.

| File | Rows | What it is |
|---|---|---|
| `constants.tsv` | 60 | every `const` of `rust-old/src`'s library code (decision's 5 TK92 values; the AS241 coefficients, local to `perception::probit`) and the 7 Rust std float constants it names; class A |
| `math.tsv` | 24,283 | every f64 primitive bodh calls (port plan §8.1), over special values, binade sweeps and bodh's argument ranges: C (exp, exp_m1, ln, ln_1p, log2, powf, tanh, atan2, and plan D5's `powi` as the correctly rounded pow), B (`powi2` = `x · x`), A (sqrt, abs, max, min, clamp, clamp01, is_finite / is_nan / is_normal, the −0.0 `sum`, `usize as f64`, `usize::saturating_add`, f32 `+` and `-`) |
| `error.tsv` | 1,638 | M1 part 1: BodhError's variants and Display texts, and the validators and `finite_result` over the special values; class A |
| `json.tsv` | 17,256 | M1 part 3: serde_json's text for every scalar kind (7,425, proved by validate.py), and 9,831 documents read as f64, f32, usize, Vec<f64>, BodhError and two harness shapes; class A. The 7 bayan refuses whole name ADR 0002 row 16 |
| `psychophysics.tsv` | 21,679 | M2 part 1: 1.1.0's psychophysics.rs over 16 edges per argument, its own test cases, the branch points ±1 ulp and seeded calls: C (weber_fechner, stevens_power_law, the Fitts and Hick forms), B (weber_fraction), A (StevensExponent's table and its JSON, written and read). The hicks rows with a usize at or past 2⁶³ name ADR 0002 row 8 |
| `learning.tsv` | 11,269 | M2 part 2: 1.1.0's learning.rs, the same grid rules: C (the Ebbinghaus curves, spaced repetition with its exponent capped at i32::MAX and plan D5's correctly rounded pow, the power law of practice), B (Rescorla-Wagner, with 1.1.0's closed-form and blocking runs trial by trial), A (ReinforcementSchedule's table and its JSON) |
| `decision.tsv` | 8,510 | M2 part 3: 1.1.0's decision.rs: C (prospect theory, probability weighting), B (expected utility over lists of 0–64 pairs, anchoring, regret), A (satisfice's index or None) |
| `irt.tsv` | 22,759 | M2 part 4: 1.1.0's irt.rs: C (the 1PL–3PL probabilities and information, test information over lists of 0–64 items, ItemParameters' methods), B (the standard error), A (ItemParameters' JSON, `emit/structrows.py`) |
| `bridge.tsv` | 7,219 | M2 part 5: 1.1.0's bridge.rs (but the deprecated `correlation_to_determination`): C (exp, log1p, tanh), B (the arithmetic and sqrt bridges, `correlation_effect_size`'s r² and category), A (the clamp, EffectSize's JSON); usize counts at and past 2⁶³ read as Rust's (ADR 0002 row 19) |
| `cognition.tsv` | 15,059 | M3 part 1: 1.1.0's cognition.rs: C (nback_accuracy), B (the loads, spans, costs and ratios), A (WorkingMemory's saturating total, attention_bottleneck's stable indices for lists of 0–200, the Defaults, both structs' JSON with usize and f32 fields) |
| `memory.tsv` | 21,318 | M3 part 2: 1.1.0's memory.rs: C (base-level activation on both paths, the retrieval gate and latency, encoding specificity), B (spreading activation, partial matching, encoding strength, the generation and testing effects), A (ProcessingLevel's table and JSON, ChunkHistory's JSON with its Vec<f64> field) |
| `attention.tsv` | 26,075 | M3 part 3: 1.1.0's attention.rs: C (inhibition of return, the attentional blink), B (Posner cueing, the orienting effect, visual search and its slope, capacity throughput), A (CueValidity's and SearchType's JSON). The rows with a usize at or past 2⁶³ name ADR 0002 row 8 |
| `bayesian.tsv` | 31,671 | M4 part 1: 1.1.0's bayesian.rs: C (conservative updating in log-odds, sequential updating on its odds loop and its log-odds fallback, with chains of up to 1,800 pairs), B (Bayes' theorem, the likelihood ratio, the odds conversions, base-rate neglect) |
| `perception.tsv` | 9,686 | M4 part 2: 1.1.0's perception.rs: C (d′ and c on the AS241 probit, its central region and both tails swept across their splits, down to 2⁻¹⁰⁷⁴ and up to 1 − 2⁻⁵³), A (SignalDetection::new, its JSON, GestaltPrinciple's table and JSON). The 7 SignalDetection documents bayan refuses whole name ADR 0002 row 16 |
| `psychometrics.tsv` | 11,070 | M4 part 3: 1.1.0's psychometrics.rs: B (Cronbach's alpha and split-half reliability on the f32 item matrix, written as `v:k` and each item as `v:n` and its scores, their zero-variance thresholds found by bisection and r_half at −1 ± ulps; score_dimension's f32 reverse-keying; the Likert midpoint; the T-score; profile distance and similarity), A (BigFiveProfile's, ItemResponse's and BigFiveDimension's JSON). The 14 documents bayan refuses whole name ADR 0002 row 16 |
| `emotion.tsv` | 21,632 | M5 part 1: 1.1.0's emotion.rs: C (Affect::angle's atan2), B (distance, intensity, blend, appraise, regulate, Yerkes-Dodson, mood-congruent bias), A (Affect::new, the canonical affects, classify_emotion across every boundary between two canonical emotions, the effectiveness table, and the JSON of Affect, AppraisalDimensions, BasicEmotion and RegulationStrategy). 1,217 rows noted `bhava: <fn>` are bhava 2.0.0's call shapes; the 14 documents bayan refuses whole name ADR 0002 row 16 |
| `stress.tsv` | 17,033 | M5 part 2: 1.1.0's stress.rs: C (resource depletion on exp, burnout risk on expm1), B (stress intensity, coping effectiveness across its crossover at controllability 0.5, stress-performance), A (the average effectiveness table, and the JSON of SecondaryAppraisal, PrimaryAppraisal and CopingStrategy); seeded values with full 53-bit significands alongside `Rng.uniform`'s. The 7 documents bayan refuses whole name ADR 0002 row 16 |
| `motivation.tsv` | 10,086 | M5 part 3: 1.1.0's motivation.rs: B (satisfaction, the relative autonomy index, expectancy-value, net value, flow, the goal gradient), A (most_deprived across every tie and NaN, predict_motivation at each band's bound, classify_flow_channel at 0.5, and the JSON of BasicNeeds, TaskValue, NeedType, MotivationType and FlowChannel); full-significand seeded values. The 14 documents bayan refuses whole name ADR 0002 row 16 |
| `social.tsv` | 6,356 | M5 part 4: 1.1.0's social.rs: C (Asch conformity on expm1, social impact and its diffusion on pow), B (the fundamental attribution error, the comparison shift), A (kelley_attribution at its 0.5 thresholds, and the JSON of CovariationInfo, AttributionType and ComparisonDirection). The 88 rows with a usize at or past 2⁶³ name ADR 0002 row 8; 184 rows noted `bhava: attribution_type` are bhava 2.0.0's call; the 7 documents bayan refuses whole name ADR 0002 row 16 |
| `development.tsv` | 1,639 | M5 part 5: 1.1.0's development.rs: A (Piaget's and Erikson's typical_age_range tables, and from_age at each stage boundary, at and a few ulps either side, and at 1.1.0's example's age 5 (M6 part 2), None for a negative or non-finite age as `n:`; both enums' JSON) |
| `modules.txt` | — | the module list the harness replays |

## Format 1

Shared with every sibling port's harness (pramana, rasayan, kimiya, tanmatra). A header of five `#` lines:

```
# bodh golden corpus, format 1: <module>
# oracle: <provenance>. Generated by scripts/golden; do not edit.
# regenerate: python3 -I -B scripts/golden/gen.py .
# columns: fn<TAB>class<TAB>inputs<TAB>outputs<TAB>note (tokens: scripts/golden/README.md)
# rows: <n>
```

then one row per call: `fn <TAB> class <TAB> inputs <TAB> outputs <TAB> note`. The inputs and outputs are
space-separated tokens, `-` when empty. The note is for people; nothing reads it.

| Token | Meaning |
|---|---|
| `f:<16 hex>` | an f64, as its IEEE-754 bit pattern, lowercase. An **f32** travels as the f64 it widens to, exactly: the widening is one-to-one, so the format needs no f32 token |
| `i:<decimal>` | an integer; a u64 at or above 2⁶³ is written as the i64 with the same bits |
| `v:<n>` | a sequence length, followed by its n elements |
| `e:<Enum>.<Variant>` | an enum value |
| `s:<text>` | text, with every byte outside `0x21`–`0x7e`, and `%`, as `%XX` |
| `n:` | `None` |
| `E:<Variant>` | an error, by the Rust variant name of `BodhError` |

## Classes

| Class | Rule (tests/parity_core.cyr, tests/ulp.cyr) |
|---|---|
| A | bit-identical; any NaN matches any NaN; equal integers, codes, text |
| B | 0 ulp: arithmetic only (`+ − × ÷ √`), in 1.1.0's order, so any distance is a port defect (`_par_b_bound`; narrowed at M2 part 2 from "≤ 2 ulp, expected 0") |
| C | 0 ulp against the accurate value once the function's bound is set; until then, measured and not gated |
| R | a published or true reference value, at a bound written down before the first comparison |

In every class a zero must carry the reference's sign.

## Rules

- **`rust-old/` is read, never built or edited.** A model is transcribed from its text, in its operation order.
- **Deterministic output.** Grids use only `+ − × ÷`, `sqrt`, `floor`, decimal parsing, bit construction and a seeded
  xorshift64*; never a transcendental, a timestamp or a hash order.
- **Seeded values carry full significands.** `Rng.unit` rounds 106 random bits once to binary64 (CPython's exact
  `int / int`), so every seeded value has a full 53-bit significand at any magnitude, and a reassociated sum or a
  `1 − u` meets its rounding on seeded rows (`port-parity.md` §8g).
- **Two readings.** `gen.py`'s emitters and `validate.py` must be written apart. From M1, each module's `validate.py`
  model is written by a different agent from the one porting it (kimiya's batch loop). A row they disagree on is a
  defect in one of them, found before the port is compared.
- **A class is never widened to make a row pass.**
