# Migrating from bodh 1.1.0 (Rust) to 2.0.0 (Cyrius)

bodh 2.0.0 is the Rust crate 1.1.0 ported to Cyrius. It has every model, default, constant and validation rule of
1.1.0, computed in 1.1.0's operation order and checked against it:
- **Golden rows:** 283,108, each 1.1.0's function evaluated in binary64 with correctly rounded primitives, read by two
  independent Python models and replayed against the port on x86_64 ELF, PE and aarch64. The port matches 282,138
  bit for bit. The other 970 are where it refuses what 1.1.0 accepts, as ADR 0002 rows 8 and 16 record: a count at
  or past 2⁶³, and a JSON document refused whole.
- **Rust tests:** 421 of 1.1.0's 422 are carried ([the ledger](../development/rust-test-ledger.md)); the one
  retired tested the function 2.0 removes.
- **Public surface:** all 328 of 1.1.0's public items are mapped
  ([`surface-parity.md`](../development/surface-parity.md)).
- **Example:** [`docs/examples/basic.cyr`](../examples/basic.cyr) prints `examples/basic.rs`'s output byte for byte.

The Rust crate stays at 1.1.0, tagged `1.1.0`; it gets no further releases. This guide maps the Rust API onto the
Cyrius one. Every deliberate difference is a row of [ADR 0002](../adr/0002-port-api-divergences.md), cited below as
"row N".

## 1. Getting the library

Declare bodh in your `cyrius.cyml`:

```toml
[deps.bodh]
git = "https://github.com/MacCracken/bodh.git"
tag = "2.0.0"
modules = ["dist/bodh.cyr"]
```

`cyrius deps` vendors the bundle as `lib/bodh.cyr`, with the stdlib modules it needs (its sidecar,
`dist/bodh.deps`). Then include it:

```cyrius
include "lib/bodh.cyr"
```

There is one bundle and no features (row 13). The Rust crate's `std` and `no_std` + `libm` builds, `full`, and the
deprecated no-ops `logging`, `hisab` and `pramana` have no counterpart. Nothing needs initializing: the stdlib heap
starts on first use, and the scratch pool needs no setup.

Dead-code elimination (`[build] dce = true`, or `CYRIUS_DCE=1`) drops the functions a program never calls, but at
cyrius 6.7.18 not all of them, and only x86_64 ELF gets smaller:
- **Globals stay**, called or not (cyrius issue `2026-12-07-dce-keeps-globals-only-dead-fns-use`). bodh's are the
  scratch pool's three `i64[8]` arrays and 41 scalar constants of the correctly rounded primitives: 10,320 B of static
  data with the stdlib leaves' 8,968 B (2.0.2). The primitives' six tables are `const` literals since 2.0.2, which
  count as no static data; at 2.0.1 they were arrays, and the figure was 50,224 B.
- **A function whose address is taken stays**, even when only a dead function takes it (cyrius issue
  `2026-12-07-dce-roots-an-address-taken-in-a-dead-fn`). Since 2.0.2 bodh takes four addresses, its JSON arena's
  allocator callbacks (1,000 B of `.text`). At 2.0.1 it took 38 and kept 33 KB of JSON code in every program.
- **PE and aarch64** replace dead code with NOPs in place, so the file keeps its size.

A program that includes `dist/bodh.cyr` and calls nothing in it has 2,624 B more `.text` than one without it on x86_64
ELF (2.0.2).

## 2. Names (row 15)

Cyrius has one namespace, so every public name carries bodh's prefix:

| Rust | Cyrius |
|---|---|
| a free function, `psychophysics::fitts_law(d, w)` | `bdh_fitts_law(d, w)` |
| a constant, `decision::TK92_ALPHA` | `BDH_DECISION_TK92_ALPHA` |
| an enum, `development::PiagetStage` | `BdhPiagetStage` |
| a variant, `PiagetStage::Preoperational` | `BDH_PIAGET_STAGE_PREOPERATIONAL`, its declaration index from 0 |
| an enum method, `PiagetStage::from_age(5.0)` | `bdh_piaget_stage_from_age(5.0)` |
| a variant's `Debug` name (row 14) | `bdh_piaget_stage_name(v)`, `"Preoperational"` |
| a struct, `emotion::Affect` | `BdhAffect`, the same fields in the same order |
| a constructor, `Affect::new(v, a)?` | `BdhAffect_new(&out, v, a)` |
| a method, `a.distance(b)` | `a.distance(&b)`, which is `BdhAffect_distance(&a, &b)` |
| `WorkingMemory::default()` | `BdhWorkingMemory_default(&out)` |
| `BodhError::InvalidParameter(msg)` | `BDH_ERR_INVALID_PARAMETER` |

Two Rust names that differ only by module stay distinct: `memory::encoding_strength` is `bdh_encoding_strength`, and
`ProcessingLevel::encoding_strength` is `bdh_processing_level_encoding_strength`. Names that start `_bdh_` are private.
[`surface-parity.md`](../development/surface-parity.md) maps every public item.

| Module | Structs | Enums |
|---|---|---|
| `error` | — | `BdhError` (the codes) |
| `psychophysics` | — | `BdhStevensExponent` |
| `learning` | — | `BdhReinforcementSchedule` |
| `irt` | `BdhItemParameters` | — |
| `bridge` | — | `BdhEffectSize` |
| `cognition` | `BdhWorkingMemory`, `BdhDualProcess` | — |
| `memory` | `BdhChunkHistory` | `BdhProcessingLevel` |
| `attention` | — | `BdhCueValidity`, `BdhSearchType` |
| `perception` | `BdhSignalDetection` | `BdhGestaltPrinciple` |
| `psychometrics` | `BdhItemResponse`, `BdhBigFiveProfile` | `BdhBigFiveDimension` |
| `emotion` | `BdhAffect`, `BdhAppraisalDimensions` | `BdhBasicEmotion`, `BdhRegulationStrategy` |
| `stress` | `BdhSecondaryAppraisal` | `BdhPrimaryAppraisal`, `BdhCopingStrategy` |
| `motivation` | `BdhBasicNeeds`, `BdhTaskValue` | `BdhNeedType`, `BdhMotivationType`, `BdhFlowChannel` |
| `social` | `BdhCovariationInfo` | `BdhAttributionType`, `BdhComparisonDirection` |
| `development` | — | `BdhPiagetStage`, `BdhEriksonStage` |

## 3. Calls and results

### Errors (row 1)

A function that returns `Result<T>` in 1.1.0 returns a value-form `Result` whose `Err` carries a `BDH_ERR_*` code:

```rust
let id = bodh::psychophysics::fitts_law(256.0, 4.0)?;
```
```cyrius
var t, v = bdh_fitts_law(256.0, 4.0);
if (is_ok(t) == 0) { return Err(v); }       # v is the code: Rust's `?`
var id: f64 = v;                             # 7.0
```

The codes keep 1.1.0's variant order: `BDH_ERR_INVALID_PARAMETER` 1, `MODEL_FAILED` 2, `MEASUREMENT_ERROR` 3,
`COMPUTATION_ERROR` 4. 2.0 adds `BDH_ERR_BUFFER_TOO_SMALL`, `BDH_ERR_OUT_OF_MEMORY` and `BDH_ERR_DESERIALIZE`.
`BDH_ERR_NONE` is 0. A code carries no message: `bdh_err_name(v)` gives the variant (`"InvalidParameter"`) and
`bdh_err_message(v)` thiserror's text up to its field (`"invalid parameter"`), but the field itself (`width must be
positive, got 0`) is gone. Which check fires first, and so which code a call returns, is 1.1.0's.

A function that can't fail in 1.1.0 returns its value directly, as `bdh_likert_midpoint(1, 5)` returns 3.0.

### Structs and tuples (rows 2, 3, 20)

A struct or tuple result fills the caller's `out`, and the function returns a code. `out` is written last, so it may
be one of the inputs. A struct parameter, `self` included, is a pointer:

```rust
let a = Affect::new(0.5, -0.25)?;
let mid = a.blend(BasicEmotion::Fear.canonical_affect(), 0.5)?;
let emotion = classify_emotion(mid);
let (lo, hi) = PiagetStage::Preoperational.typical_age_range();
```
```cyrius
var a: BdhAffect;
var rc = BdhAffect_new(&a, 0.5, -0.25);                                    # BDH_ERR_NONE
var fear: BdhAffect;
rc = bdh_basic_emotion_canonical_affect(BDH_BASIC_EMOTION_FEAR, &fear);
var mid: BdhAffect;
rc = a.blend(&fear, 0.5, &mid);
var emotion = bdh_classify_emotion(&mid);                                  # a BDH_BASIC_EMOTION_* member
var range: f64[2];
rc = bdh_piaget_stage_typical_age_range(BDH_PIAGET_STAGE_PREOPERATIONAL, &range);   # 2.0, 7.0
```

A tuple's elements go in order, and an enum element is its member: `bdh_correlation_effect_size(r, out)` writes the
f64 r² and then a `BDH_EFFECT_SIZE_*` word. An infallible function given a null struct returns the neutral value row
20 lists for it, NaN for most f64 results (`a.distance(0)` is NaN), or else reads it as one whose fields are NaN; a
fallible one refuses it with `BDH_ERR_INVALID_PARAMETER` (row 20).

### Option (row 4)

`Option<usize>` and `Option<PiagetStage>` / `Option<EriksonStage>` are one word, −1 for `None`:
`bdh_piaget_stage_from_age(5.0)` is `BDH_PIAGET_STAGE_PREOPERATIONAL`, and `bdh_piaget_stage_from_age(-1.0)` is −1.

### Slices (row 18)

A slice is a pointer and a count, checked first: a null pointer with n > 0, or a negative n, is
`BDH_ERR_INVALID_PARAMETER`, and a null pointer with n = 0 is the empty slice. That makes `satisfice`, which can't fail
in 1.1.0, return a `Result` whose `Ok` is the index or −1. A slice of pairs is n 16-byte records:

```rust
let first = satisfice(&[0.2, 0.7, 0.9], 0.6);                  // Some(1)
let eu = expected_utility(&[(0.5, 100.0), (0.5, -50.0)])?;     // 25.0
```
```cyrius
var options: f64[3];
options[0] = 0.2;
options[1] = 0.7;
options[2] = 0.9;
var t, first = bdh_satisfice(&options, 3, 0.6);                 # Ok(1)
var outcomes: f64[4];                                           # (probability, utility) records
outcomes[0] = 0.5;
outcomes[1] = 100.0;
outcomes[2] = 0.5;
outcomes[3] = -50.0;
var t2, eu = bdh_expected_utility(&outcomes, 2);                # Ok(25.0)
```

`sequential_update`'s evidence is n (likelihood, likelihood_complement) records, and `score_dimension` takes its item
scores and its reverse-keyed indices as two slices.

### Vec results (row 5)

`attention_bottleneck` writes its indices to the caller's buffer and returns `Ok(count)`, or
`Err(BDH_ERR_BUFFER_TOO_SMALL)` with nothing written when `cap < min(capacity, n)`:

```cyrius
var picked[24];                                                 # room for 3 indices
var t3, n = bdh_attention_bottleneck(&options, 3, 2, &picked, 3);   # Ok(2): indices 2, 1
```

### Item matrices (row 6)

`cronbachs_alpha` and `split_half_reliability` take 1.1.0's `&[Vec<f32>]` as one flat f32 matrix, row-major, k items
of n respondents each: `(items, k, n)`. Items of different lengths, which 1.1.0 refuses, can't be expressed. A
negative k or n, or a null pointer with k·n > 0, is `BDH_ERR_INVALID_PARAMETER`, before 1.1.0's own checks:

```cyrius
var items: f32[6];                       # 2 items × 3 respondents
items[0] = 4.0;
items[1] = 3.0;
items[2] = 5.0;
items[3] = 4.0;
items[4] = 2.0;
items[5] = 5.0;
var t4, alpha = bdh_cronbachs_alpha(&items, 2, 3);
```

### ChunkHistory (row 7)

`BdhChunkHistory { ages, n }` borrows the caller's f64 array, in place of 1.1.0's owned `Vec<f64>`:

```cyrius
var ages: f64[3];
ages[0] = 10.0;
ages[1] = 100.0;
ages[2] = 1000.0;
var h: BdhChunkHistory = BdhChunkHistory { &ages, 3 };
var t5, b = bdh_base_level_activation(&h, 0.5);
```

Its JSON reader fills a buffer the caller passes: `BdhChunkHistory_from_json(&out, buf, len, ages, cap)`.

### Integers, booleans and enum values (rows 8, 17, 19, 21, 22)

- **`usize` and `u32`** parameters are i64 words. Where the function can fail, a negative count, one at or past 2⁶³,
  or a `u32` outside [0, 2³²) is `BDH_ERR_INVALID_PARAMETER` before any work (row 8). The three bridges that take a
  count and can't fail read the word as the u64 it holds, as Rust reads a usize (row 19). `likert_midpoint` gives NaN
  for a word that is no u32 (row 22).
- **A `bool`** is a word: 0 is false, any other value true (row 21).
- **An enum value** is an integer, so any word can be passed as one. For a word that is no member, `bdh_<enum>_name`
  gives 0, an f64 property gives NaN, the JSON writer refuses with `BDH_ERR_INVALID_PARAMETER`, and a fallible
  function refuses it with the same code (row 17).

## 4. JSON (ADR 0004; rows 9, 16)

Every type reads and writes serde_json's text byte for byte, so documents written by the Rust crate load unchanged.
A writer appends to a stdlib `str_builder`; a reader takes a buffer and its length:

| Rust | Cyrius |
|---|---|
| `serde_json::to_string(&affect)` | `affect.to_json(sb)` (`BdhAffect_to_json(&affect, sb)`) |
| `serde_json::from_str::<Affect>(s)` | `BdhAffect_from_json(&out, buf, len)`, a code |
| `serde_json::to_string(&stage)` | `bdh_piaget_stage_to_json(stage, sb)` |
| `serde_json::from_str::<PiagetStage>(s)` | `bdh_piaget_stage_from_json(buf, len)`, `Ok(the member)` |
| a `BodhError` | `bdh_err_to_json(code, sb)` / `bdh_err_from_json(buf, len)` |

```cyrius
var sb = str_builder_new();
rc = a.to_json(sb);                      # {"valence":0.5,"arousal":-0.25}
var back: BdhAffect;
rc = BdhAffect_from_json(&back, load64(sb), load64(sb + 8));   # the builder's bytes and length
store64(sb + 8, 0);                      # cleared for the next document
```

Reuse one cleared builder for repeated writes: the stdlib heap never frees an outgrown buffer. Every document
serde_json refuses is `BDH_ERR_DESERIALIZE`. Differences:
- **Errors** carry no message, so a code is written as its variant with an empty one, `{"InvalidParameter":""}`, which
  1.x reads. A 1.x error document reads to its code, the message dropped (row 9).
- **Skipped members:** serde_json reads a document whose skipped members hold a duplicate key, nesting past 128
  levels or a lone surrogate escape; 2.0 refuses all three anywhere in a document (row 16).

## 5. Accuracy (ADR 0003; rows 10, 11)

Every transcendental (exp, ln, log2, log1p, pow, tanh, atan2) is correctly rounded, so 2.0.0 gives the same bits on
every target. 1.1.0's bits came from the host's glibc, or from `libm` without `std`, so the two differ in the last bit
wherever that libm misrounds. Everywhere else the results are bit-identical, signed zeros included.
`spaced_repetition_interval` computes `ease^(repetition − 1)` with the correctly rounded `pow`, where 1.1.0 used
`powi`'s square-and-multiply, which rounds at every step, so its last bits can differ from 1.1.0's (row 11).

## 6. Removed

- **`bridge::correlation_to_determination`**, deprecated in 1.1.0: use `bdh_correlation_effect_size`, whose first
  element is r² (row 12).
- **Cargo features and the `no_std` build** (row 13; §1 above).
- **Derived `Debug`**: `bdh_<enum>_name(v)` gives a variant's name (row 14).

## 7. Performance

The port is measured, not gated, against 1.1.0's 48 criterion benches
([`benchmarks-rust-v-cyrius.md`](../benchmarks-rust-v-cyrius.md)): each twin takes 2.7–23.1 times Rust's time. Most of
the gap is the correctly rounded primitives, where Rust calls glibc's. A function without one, such as
`posner_cueing_rt`, runs in tens of nanoseconds.

No function keeps state between calls. Scratch is in the function's own frame, or claimed from the work-table pool by
compare-and-swap and given back on every return (tested under four racing threads), so the functions can be called
from several threads at once.
