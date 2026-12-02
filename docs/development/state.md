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
| M0 steps 8–10 | ⬜ next (part 3): the three-target baseline and `scripts/gates.sh` (8); probes P1–P8, P5 vendoring the correctly rounded primitives and gating class C at 0 ulp (9); the upstream drafts (10) |

## Consumers

| Consumer | Language | Depends on |
|---|---|---|
| bhava 2.0.0 | Rust | `bodh = "1"` (optional, `default-features = false`); names 16 bodh items |
| agnosai 2.6.1 | Cyrius | no bodh dependency yet |
| kiran, joshua | — | no local repo |

No Cyrius consumer of the port yet.
