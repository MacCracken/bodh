# Bodh — Claude Code Instructions

> **Core rule**: this file is **preferences, process, and procedures**: durable rules that change rarely. Volatile
> state (current version, port progress, test and row counts, consumers) lives in
> [`docs/development/state.md`](docs/development/state.md). Do not inline state here.

## Project Identity

**Bodh** (Sanskrit: awareness, understanding) — Psychology engine for cognition, perception, learning, and
decision-making

- **Type**: Flat library (Cyrius), ported from the Rust crate 1.1.0; the port ships as 2.0.0
- **License**: GPL-3.0
- **Language**: Cyrius. The toolchain is pinned in `cyrius.cyml` `[package].cyrius`
- **Version**: `VERSION` at the project root is the source of truth. Don't inline the number here
- **Functional spec**: bodh 1.1.0 (tag `1.1.0`), frozen at `rust-old/`. It says *what* to port and is read as text:
  never compiled or run, never edited, never re-released. The maintainer deletes it after the port
- **Reference**: accuracy (ADR 0001, ADR 0003). Every golden value is 1.1.0's function evaluated in binary64, in its
  operation order, with correctly rounded primitives (MPFR); never any implementation's printed bits. The oracle is
  Python with MPFR. No Rust is run anywhere
- **Plan of record**: [`docs/development/bodh-port-plan.md`](docs/development/bodh-port-plan.md), with the ADRs in
  [`docs/adr/`](docs/adr/)

## Consumers

bhava (psychometric validation), kiran/joshua (NPC cognition, player modeling), agnosai (decision-making models).
bhava 3.0, its Cyrius port, consumes the port under its `psychology` feature; its 2.x line uses the Rust crate. The
current list, with the pinned versions, is in `state.md`.

## Quick Start

```sh
cyrius deps                                   # resolve dependencies (vendors lib/, writes cyrius.lock)
cyrius build src/main.cyr build/bodh          # compile
cyrius test                                   # run tests/*.tcyr (tests/parity.tcyr replays the golden corpus, from M0 step 7)
cyrius bench                                  # run benchmarks
cyrius distlib --all                          # dist/bodh.cyr
```

```sh
python3 -I -B scripts/golden/gen.py .         # write tests/golden/ (never committed) and the generated sources (M0 step 5)
python3 -I -B scripts/golden/validate.py .    # every golden row against the second, independent model
python3 -I -B scripts/golden/mpfr_ref.py      # the MPFR binding's self-checks
python3 -I -B scripts/golden/cr_verify.py     # the correctly rounded primitives vs MPFR on three targets (--quick)
python3 -I -B scripts/vendor_crmath.py . --check   # src/crmath*.cyr as the siblings' tags give them
bash scripts/probes/run.sh                    # the M0 probes on three targets (--all adds P7)
bash scripts/gates.sh                         # every gate, one target at a time, logs in build/gates/
```

## Development Process

### P(-1): Scaffold Hardening (before any new features)

0. Read the roadmap, the port plan, the CHANGELOG and the open issues — know what was intended before auditing what
   was built
1. Test + benchmark sweep of existing code
2. Cleanliness check (below)
3. Get baseline benchmarks
4. Internal deep review — gaps, optimizations, security, logging/errors, docs
5. External research — domain completeness, missing capabilities, best practices, world-class accuracy
6. Cleanliness check — must be clean after review
7. Additional tests/benchmarks from findings
8. Post-review benchmarks — prove the wins
9. Repeat if heavy

### Cleanliness check

```sh
cyrius fmt --check <files>
cyrius lint <files>
cyrius vet src/main.cyr
cyrius doc --check <files>      # every public fn documented
cyrius build src/main.cyr build/bodh
cyrius test                     # must be warning-free, not just passing
cyrius test --bounds
cyrius bench
cyrius coverage --exec          # target ≥ 80 %
cyrius distlib --all && cyrius distlib --check   # dist/ is committed: it must be current
cyrius deps --locked
cyrius audit                    # never pipe it through tail: you would read tail's exit status
python3 -I -B scripts/golden/validate.py .       # from M0 step 5
```

From M0 step 8, `bash scripts/gates.sh` runs all of the above, plus the parity corpus on three targets (x86_64 ELF,
PE, aarch64), one at a time.

`cyrius test` must be **warning-free**. The f64 and f32 type diagnostics are warnings, not errors, and each one is a
bug:
- *integer arithmetic with an f64 right operand*
- *f64 arithmetic with a non-f64 right operand*
- *f32 arithmetic with a non-f32 right operand*
- *an integer stored into an f64/f32 slot*
- *comparison mixes f64 and integer*

### Work Loop / Working Loop (continuous)

1. Work phase — one module at a time, in the order the port plan gives
2. Cleanliness check
3. Test + benchmark additions: golden parity rows, the module's Rust tests, reference tests, JSON rows, bench twins
4. Run benchmarks, recorded against the Rust numbers (`docs/benchmarks-rust-v-cyrius.md`)
5. Internal review — performance, memory (flat heap), security, throughput, correctness, and a surface-parity diff
   against `rust-old/src/`
6. Cleanliness check — must be clean after review
7. Deeper tests/benchmarks from review observations
8. Run benchmarks again — prove the wins
9. If review heavy → return to step 5
10. Documentation — CHANGELOG, `state.md`, roadmap, the port plan's tracking table
11. Version check — `VERSION` and `cyrius.cyml` (`${file:VERSION}`) in sync
12. Return to step 1

### Task Sizing

- **Low/Medium effort**: Batch freely — multiple items per work loop cycle
- **Large effort**: Small bites only — break into sub-tasks, verify each before moving to the next. Never batch large
  items together
- **If unsure**: Treat it as large. Smaller bites are always safer than overcommitting
- Each verified milestone part ends with a summary and a request to commit before the next part starts

## Key Principles

- **Everything ports** (ADR 0001, D2). Every Rust module, public function, test, benchmark and the example has a
  Cyrius counterpart; the exceptions are named in ADR 0002. If something seems to have no Cyrius counterpart, grep
  `lib/` and the Cyrius docs first, then show the evidence and ask.
- **Cyrius-native, not Rust-shaped.** Rust is the functional spec, not the design. Port each capability the way a
  Cyrius library builds it, and record the Cyrius form in an ADR.
- **The Rust code is frozen.** `rust-old/` is never edited, built or run. Where its behaviour is wrong, the port does
  it right and an ADR 0002 row records the difference.
- **Accuracy is the reference.** Two implementations must agree on every row: the Python model (`scripts/golden/`,
  with `validate.py` an independent second reading) and the Cyrius port. **No Rust in the tooling**: no cargo step,
  no Rust crate, no Rust binary. The oracle uses Python's standard library and libmpfr only.
- **Real psychology formulas with known-good reference values.** The published values (Tversky & Kahneman 1992,
  Lord 1980, Stevens 1975, exact rationals) travel with the code as class R checks.
- **Rust's f64 semantics are load-bearing.** `clamp` propagates NaN, `max` and `min` ignore it, `clamp01` maps it to
  0, and `sum` folds from −0.0. Use the port's `_bdh_min` / `_bdh_max` / `_bdh_clamp` / `_bdh_clamp01` /
  `_bdh_sum`, never the stdlib's `f64_min` / `f64_max`, which differ on NaN.
- **Check order is part of the spec.** Which error a call returns, and which check fires first, match 1.1.0.
- **Correct rounding** (ADR 0003). Every transcendental goes through the `_bdh_cr_*` primitives and gives the same
  bits on every target. Never pick a primitive because it matches glibc's bits.
- **Stdlib-first.** Use the Cyrius stdlib for everything it provides. Where it falls short, ship a local stand-in
  marked `UPSTREAM(Ln)` and file the gap upstream with the numbers (port plan §10).
- **Never skip benchmarks.** The benchmark record is the proof. Speed is measured, not gated.
- **Tests + benchmarks are the way.** Minimum 80 %+ coverage target (`cyrius coverage --exec`).
- **Enums are append-only** with explicit values, never renumbered (the Cyrius form of `#[non_exhaustive]`). Variant
  names are global, so they carry the `BDH_` prefix. Property functions `match` with an `_ =>` arm.
- **`#must_use` on all pure functions**, plus `#pure` where it applies.
- **`#inline` on hot paths** where a benchmark shows it helps. It declines more than 2 parameters, a pointer
  parameter, and a body with control flow or a `var`: write the helper as one expression, as the validators are.
- **Every type has a JSON codec** (ADR 0004): serde_json's text byte for byte, with round-trip tests and golden rows.
- **No aborts in library code.** `src/` never uses `+?`, `-?` or `*?` (they exit the process), `assert_fatal`,
  `panic`, `unwrap`, `result_unwrap` or `vec_push`. Errors return a value-form `Result` with a `BDH_ERR_*` code.
- **Results through out-pointers** (ADR 0002). A struct or tuple result fills the caller's `out` and the function
  returns a code. `Vec` results go into a caller buffer `(out, cap)`. Nothing returns an allocation.
- **No per-call heap.** Scratch whose size depends on the input comes from the work-table pool; the global heap never
  frees. A fixed `var buf[N]` in a function lives in its frame, per call and per thread (since Cyrius 6.3.15), and is
  not zeroed: write it before reading it. Past the frame budget (about 120 KB) it becomes static storage that every
  call and thread shares, and the compiler warns, so a warning-free build rules that out.
- **Pointers are checked first.** A null buffer or a negative count is `BDH_ERR_INVALID_PARAMETER` before any work.
- **f64 hygiene.**
  - Bind every builtin or call result to a `: f64` local before using it in an operator or comparison.
  - The left operand decides the operator's type: write `0.0 - x` / `x * 2.0`, never `0 - x` / `2 * x`.
  - Wherever Rust writes a negation `-x`, write unary minus on a typed `f64`, never `0.0 - x`: for x = +0, Rust's
    `-x` is −0 but `0.0 - x` is +0. Write `0.0 - x` only where Rust itself subtracts from zero.
  - Pass f64 literals as `3.0`, never `3`, because an integer keeps its bits in an f64 slot.
  - Never put hex in a `const`: it is an integer.
  - No exponent notation in literals; generated files write decimals positionally.
  - Never test an f64 for truth (`if (x)`, `!x`): it tests the raw bits (−0.0 is true). Compare explicitly.
- **f32 hygiene.** An f32 left operand reads its right operand's low 32 bits: write `x + f32_from(1.0)`, never
  `x + 1.0`. Widen with an explicit conversion.
- **Toolchain workarounds** (open issues at the pin; port plan §10).
  - Bind a struct-returning call to a local before storing it into a field.
  - Never put an attribute (`#must_use`, `#inline`) directly before a `var` or `const`; it attaches to the next fn.
  - Write `?` propagation out on a `#must_use` call (the warning is a false positive).
- **The correctly rounded primitives are vendored, never edited.** `src/crmath.cyr` and `src/crmath_data.cyr` come
  from kimiya's, pramana's and ushma's tags through `scripts/vendor_crmath.py` (ADR 0003); a change goes upstream.
- **Constants and tables are generated, never typed by hand.** They come from `rust-old/src`'s text (the TK92
  constants, the AS241 coefficients, the enum tables, every `Default`).
- **Names** (ADR 0002 row 15). `bdh_*` functions; `BDH_*` constants, enum members and error codes; `_bdh_*` private
  helpers; `Bdh*` types, whose `impl` methods mangle to `Bdh<Type>_<method>`. No name ends in `_str`, `_int` or
  `_cstr` (reserved suffixes).
- Build with `cyrius build`, not raw `cat file | cc5` — the manifest auto-resolves deps
- Source files only need project includes — the stdlib auto-resolves from `cyrius.cyml`
- `var buf[N]` = N **bytes**, not N entries
- `p + n` on a typed pointer steps `n · sizeof(T)`, not n bytes

## DO NOT

- **Do not commit or push** — the user handles all git operations (commit, push, tag)
- **NEVER use `gh` CLI** — use `curl` to GitHub API only
- **Do not modify or delete `rust-old/`** — it is the functional spec, read as text, until the port is done; the
  maintainer deletes it then. No Rust fixes, no Rust releases, and never compile or run it
- **Do not add Rust to the tooling** — no cargo step, crate or binary in `scripts/`, the gates or CI (ADR 0001)
- **Do not drop or defer Rust functionality** — everything ports, but for the rows ADR 0002 names
- Do not modify `lib/` files (vendored stdlib / dep snapshots)
- Do not hardcode toolchain versions in CI YAML — `cyrius = "X.Y.Z"` in `cyrius.cyml` is the source of truth
- Do not widen a parity tolerance class to make a row pass
- Do not commit the golden corpus (`tests/golden/`); only `scripts/golden/digests.txt`
- Do not add unnecessary dependencies — keep it lean; the oracle stays Python standard library + libmpfr
- Do not break backward compatibility without a major version bump
- Do not abort or panic in library code
- Do not skip benchmarks before claiming performance improvements
- Do not skip tests before claiming changes work
- Do not commit `build/`

## Documentation Structure

```
Root files (required):
  README.md          — quick start, features, dependency stack, consumers, license
  CHANGELOG.md       — per-version changes (Added/Changed/Fixed/Removed)
  CLAUDE.md          — this file (development process, principles, DO NOTs)
  CONTRIBUTING.md    — fork, branch, cleanliness check, PR workflow
  SECURITY.md        — supported versions, scope, reporting
  CODE_OF_CONDUCT.md — Contributor Covenant
  LICENSE            — GPL-3.0

docs/:
  development/bodh-port-plan.md    — the port plan of record
  development/state.md             — live state
  development/roadmap.md           — the post-port releases and the known model limitations
  development/port-parity.md       — measured parity baselines and probes (M0 steps 4, 8, 9)
  benchmarks-rust-v-cyrius.md      — Rust vs Cyrius benchmark record
  adr/NNNN-title.md                — architectural decision records (template.md)
  architecture/                    — module map, data flow, non-obvious constraints
  guides/                          — task-oriented how-tos (the 2.0 migration guide at M6)
  examples/                        — runnable Cyrius examples (M6)
rust-old/                          — the frozen Rust 1.1.0 crate, its docs, benchmarks and CI
```

## CHANGELOG Format

Follow [Keep a Changelog](https://keepachangelog.com/):

```markdown
# Changelog

## [Unreleased]
### Added — new features
### Changed — changes to existing features
### Fixed — bug fixes
### Removed — removed features
### Security — vulnerability fixes
### Performance — benchmark-proven improvements (include numbers)
```

Rules:
- Every change that alters behavior gets a CHANGELOG entry
- Performance claims MUST include benchmark numbers (Rust vs Cyrius where relevant)
- Breaking changes get a **Breaking** section with a migration guide
- Group by module when multiple changes land in one release
- Link the ADR when a change was driven by an architectural decision
