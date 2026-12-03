# bodh — Current State

> Refreshed every milestone part. `CLAUDE.md` is preferences, process and procedures (durable); this file is
> **state** (volatile).

## Version

**1.1.0** in `VERSION` until M6, when it becomes 2.0.0, the Cyrius port. The Rust crate stays at **1.1.0** (tag
`1.1.0`, `522b448`), frozen in `rust-old/` as the functional spec (ADR 0001).

## Toolchain

Cyrius **6.7.18** (`cyrius.cyml` `[package].cyrius`). The oracle needs Python 3 and libmpfr (MPFR 4.x).

## Port progress

The plan of record is [`bodh-port-plan.md`](bodh-port-plan.md); its §13 tracks the milestones.

| Milestone | Status |
|---|---|
| M0 step 0 — freeze | ✅ tag `1.1.0` at `522b448`. The Rust benchmark column is recorded: 48 rows labelled `8a18564` in `rust-old/bench-history.csv` (two docs-only commits after the tag; the Rust sources are byte-identical to it), taken under machine load (load average 6.5). The benchmark record (`docs/benchmarks-rust-v-cyrius.md`) takes, per benchmark, the faster of this run and the `a3192c6-dirty` run of the same sources (median difference +1.1 %; `item_information_3pl` +48.6 %, `yerkes_dodson` −49.3 %). The crates.io upload of 1.1.0 is not yet confirmed |
| M0 step 1 — scaffold | ✅ `cyrius port` (6.7.18): the Rust crate in `rust-old/` (8,153 Rust lines with tests and benches, `LINES_OF_SOURCE.txt`), and by hand its workflows, `scripts/bench-history.sh`, `scripts/version-bump.sh`, `README.md` and `docs/architecture/overview.md`, each byte-identical to the tagged copy |
| M0 step 2 — repairs | ✅ `CLAUDE.md` translated to Cyrius; the roadmap, the ADR index and `.gitignore` restored over the scaffold's; `docs/guides/getting-started.md` and `state.md` written; `cyrius.cyml` reads `${file:VERSION}` and has `bench` in `[test]`; ADRs 0001–0004 accepted. `cyrius build`, `test` and `bench` run on the skeleton |
| M0 step 3 — `cyrius.cyml` | ✅ `[deps] stdlib` (math, tagged, result, atomic; no `overflow`, whose `+\|` is signed; bayan joins with the JSON readers in M1), `[build] dce = true` (the skeleton: 102 → 18 KB), `[test] stdlib` with ganita (the class-C measurements) and overflow (`tests/ulp.cyr`), `[lib]` with `src/constants.cyr` (`dist/bodh.cyr`); `deps --locked` clean |
| M0 step 5 — the oracle | ✅ `scripts/golden/` (Python 3 standard library + MPFR 4.2.2 through ctypes, no Rust): `gen.py`, the format-1 codec, `rustsrc.py` (the first reading of `rust-old/src`), `emit/semantics.py`, `mpfr_ref.py` (self-checks pass), `validate.py` (the second reading, other methods; refuses a correction overlay), `digests.txt`. Corpus: `constants.tsv` 60 rows, `math.tsv` 21,303 (C 15,538, B 610, A 5,155), generated in 0.3 s, byte-identical on regeneration; validate re-derives all 21,363 and catches a tampered row of every kind |
| M0 steps 4, 6, 7 — math check, constants, harness | ✅ `src/constants.cyr` and `tests/constants_rows.cyr` generated (60 constants: 60 / 60 bit-identical through the compiler); `tests/parity.tcyr` with rasayan's `parity_core.cyr` and `ulp.cyr` (adapted; the correction-file path inert); the math check as the harness's `math` module (`port-parity.md` §0): the `_bdh_*` candidates in `tests/parity_math.cyr` pass every class-A and -B row, the stdlib's `f64_max` / `f64_min` differ on 89 rows (NaN second operand) and `f64_from` on 8 (u64 ≥ 2⁶³); class C measured on the stdlib, within 1 ulp but for ganita's `pow(-1, huge)`. `cyrius test` and `test --bounds`: 5,825 ok, 0 failed, 15,538 measured; `cyrius audit` clean; CI generates the corpus and checks its digests before testing, and a reference job runs `validate.py` |
| M0 step 8 — three targets | ✅ `scripts/gates.sh` (rasayan's, adapted): every gate one step and one target at a time, all green in 127 s; the corpus gives one parity summary on ELF, `--bounds`, PE and aarch64 (`port-parity.md` §2e) |
| M0 step 9 — probes | ✅ P5: `src/crmath.cyr` + `src/crmath_data.cyr` vendored from kimiya 2.0.1, pramana 2.0.1 and ushma 2.0.0 by `scripts/vendor_crmath.py` (65 functions, 47 tables); class C gated at 0 ulp, the corpus 21,363 ok and 0 measured; `cr_verify.py` 7,748,227 arguments per target, 0 mismatches on three targets. P1 shapes (14 / 14 on three targets; the small-struct `Result` miscompile still open at the pin), P2 f32 (10⁶ pairs exact; the default-NaN sign differs by target, benign), P3 stable sort (10⁵ arrays exact), P8 DCE (ELF compacts 124 → 75 KB; PE and aarch64 only NOP), P7 the probit: up to 5.9 ulp from Φ⁻¹, a 2.1 candidate; P4 is the harness's math module; P6 moves to M1 with the JSON printer (`port-parity.md` §2c–3) |
| M0 step 10 — upstream | ✅ five addenda drafted in `docs/development/issues/` (ganita's correctly rounded tier, cyrius's f64 surface, bayan's printer for f32, cyrius's f32 parse and stable sort), not yet filed |

**M0 is complete.**

| Milestone | Status |
|---|---|
| M1 part 1 — errors, validators, the f64 surface | ✅ `src/error.cyr` (`BDH_ERR_*`, `bdh_err_name`, `bdh_err_message`), `src/validate.cyr` (1.1.0's validators as codes), `src/mathx.cyr` (the `_bdh_*` helpers, `_bdh_powi`); golden `error.tsv` 1,638 rows (A), re-derived by `validate.py`'s own reader; the corpus 23,001 ok on ELF, `--bounds`, PE and aarch64; 11 of error.rs's and math.rs's 12 Rust tests carried (`tests/error.tcyr`, `tests/mathx.tcyr`), the serde one deferred to part 3; `scripts/rust_test_ledger.py` (422 tests: 11 carried, 1 deferred, 410 due) and `scripts/surface_parity.py` in the gates; coverage 2 of 2; `tests/foundation.bcyr` (the primitives 46–138 ns); `scripts/gates.sh` green (`port-parity.md` §4a) |
| M1 part 2 — the work-table pool | ✅ `src/pool.cyr` (pramana 2.0.1's, renamed; kimiya ADR 0007): eight CAS-claimed slots on the freelist, overflow blocks, checked sizes, a bump allocator over a claim; `freelist` in `[deps]`, `thread` in `[test]`; `tests/pool.tcyr` (37) and `tests/pool_threads.tcyr` (four threads, 15.8M words, 0 changed) on three targets; the 10⁴-claim soak leaves 0 bytes; the harness fails a module that leaves a slot claimed; a slot hit 21 ns (`port-parity.md` §4b) |
| M1 part 3a — JSON writers | ✅ `src/fmtf.cyr` (impetus 2.0.0's f64 printer) and `src/fmtf32.cyr` (its binary32 transcription, zmij 1.0.23's f32 layout), both by `scripts/vendor_fmtf.py`; `src/json.cyr`'s writers (pramana's, non-aborting) and `bdh_err_to_json`; golden `json.tsv` 7,425 rows (9 exact ties), proved by `validate.py` (round trip, shortest, closest, layout; f64 digits equal to Python's repr); the corpus 30,426 ok on three targets; `tests/json.tcyr` (36), `tests/json.bcyr` (an f64 1.57 µs, an f32 445 ns) (`port-parity.md` §4c) |
| M1 part 3b — JSON readers | ✅ `src/json.cyr`'s readers (pramana 2.0.1's, renamed): the pre-pass for bayan's gaps (ledgers L7, L9) and the document-size guard (L8), bayan's tree in a pool arena, serde's struct, unit- and newtype-variant rules, readers for f64, usize, String and Vec<f64>, and the f32 reader with pravash's midpoint step (L3b); `bdh_err_from_json`; `bayan` and `fnptr` in `[deps]`. Golden `json.tsv` +9,831 documents (17,256 rows), serde_json 1.0.154 with `float_roundtrip` from two independent Python models; the corpus 40,248 ok and 9 accepted (ADR 0002 row 16: bayan's whole-document refusals) on ELF, `--bounds`, PE and aarch64; all 12 of error.rs's and math.rs's Rust tests carried; `tests/json.tcyr` 133 checks, `tests/bodh.fcyr` fuzzes the readers (21,000 documents a pass); reads 0.52–4.0 µs; bayan in every compile: the scaffold binary 31,048 → 403,240 bytes (bayan's open issue, an addendum drafted with four more); `scripts/gates.sh` green in 137 s (`port-parity.md` §4d) |

**M1 is complete.**

| Milestone | Status |
|---|---|
| M2 part 1 — psychophysics | ✅ `src/psychophysics.cyr` (1.1.0's nine functions, in its operation and check order, on the correctly rounded ln, log2 and pow) and `src/psychophysics_data.cyr` (StevensExponent, its names and `value` table, generated by the new `scripts/golden/emit/datafile.py`); StevensExponent's JSON codec on two new shared helpers in `src/json.cyr`. Golden `psychophysics.tsv` 19,160 rows from two models, the second (`validate.py`) written by a separate agent from the Rust source alone; the corpus 59,020 ok and 397 accepted (9 under ADR 0002 row 16, 388 hicks rows under row 8: a usize at or past 2⁶³) on ELF, `--bounds`, PE and aarch64; all 24 Rust tests carried (`tests/psychophysics.tcyr`, 52 checks; 36 of 422 in the ledger); ADR 0002 row 17 (a value that is no enum member); the fuzz harness reads StevensExponent (24,000 documents a pass); 5 bench twins, 29–166 ns, 5.0–22.9× Rust, in the new `docs/benchmarks-rust-v-cyrius.md`; P7 for the closed forms (`scripts/probes/p7_closed_forms.py`): Hick and Stevens within 1.5 ulp of the formula in a study's range, the log forms up to 968 ulp where their result nears 0 (2.1 candidates) (`port-parity.md` §5a) |
| M2 part 2 — learning | ✅ `src/learning.cyr` (1.1.0's five functions; the exponent capped at i32::MAX as 1.1.0 caps it, `powi` the correctly rounded pow, u32 parameters refused outside [0, 2³²)) and `src/learning_data.cyr` (ReinforcementSchedule, generated); the golden emitters' shared model (`emit/model.py`, `emit/enumrows.py`). Golden `learning.tsv` 10,038 rows; model 2 again by a separate agent, agreeing on every row, with part 1's enum checks moved into one shared reader. Class B is now gated at 0 ulp (`_par_b_bound`; plan §6): a regrouped rescorla_wagner passed the inherited 2-ulp bound on 156 rows and now fails them. The validators and `_bdh_is_finite` are single expressions under `#inline`, the same bits: rescorla_wagner 47 → 22 ns, every closed form 2–25 ns faster. The corpus 69,058 ok and 397 accepted on three targets; all 18 Rust tests carried (`tests/learning.tcyr`, 41 checks; 54 of 422); fuzz 9 readers, 27,000 documents a pass; 3 bench twins 22–157 ns, 7.6–11.1× Rust; P7: spaced repetition correctly rounded, the power law and Rescorla-Wagner within 1.8 ulp, the Ebbinghaus curve up to 473 ulp from exp's condition (a 2.1 candidate) (`port-parity.md` §5b) |

## Consumers

| Consumer | Language | Depends on |
|---|---|---|
| bhava 2.0.0 | Rust | `bodh = "1"` (optional, `default-features = false`); names 16 bodh items |
| agnosai 2.6.1 | Cyrius | no bodh dependency yet |
| kiran, joshua | — | no local repo |

No Cyrius consumer of the port yet.
