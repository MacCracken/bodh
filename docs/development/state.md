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
| M0 steps 3–10 | ⬜ next: `cyrius.cyml` in full (step 3), the math check (4), the oracle (5), constants (6), the parity harness (7), baselines and `scripts/gates.sh` (8), probes P1–P8 (9), upstream drafts (10) |

## Consumers

| Consumer | Language | Depends on |
|---|---|---|
| bhava 2.0.0 | Rust | `bodh = "1"` (optional, `default-features = false`); names 16 bodh items |
| agnosai 2.6.1 | Cyrius | no bodh dependency yet |
| kiran, joshua | — | no local repo |

No Cyrius consumer of the port yet.
