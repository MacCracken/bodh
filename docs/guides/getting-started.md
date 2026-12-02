# Getting started with bodh

> bodh is being ported from Rust 1.1.0 to Cyrius; the port ships as 2.0.0. Until a module's milestone lands, its
> functions exist only in `rust-old/`, the frozen Rust crate. Progress is in
> [`../development/state.md`](../development/state.md), and the method in
> [`../development/bodh-port-plan.md`](../development/bodh-port-plan.md).

## Build

```sh
cyrius deps                              # resolve dependencies
cyrius build src/main.cyr build/bodh     # compile
cyrius test                              # run tests/*.tcyr
cyrius bench                             # run tests/*.bcyr
```

## Layout

- `src/` — one file per module. The `[lib] modules` list in `cyrius.cyml` gives their order, and no `src/` file
  includes another; `cyrius distlib` concatenates them into `dist/bodh.cyr`. `src/main.cyr` is the build entry.
- `tests/` — tests (`.tcyr`), benchmarks (`.bcyr`) and fuzz harnesses (`.fcyr`), auto-discovered by `cyrius`.
- `scripts/golden/` — the oracle, from M0 step 5: Python models of 1.1.0 with MPFR, which write the golden corpus
  `tests/golden/` (generated, never committed).
- `rust-old/` — the frozen Rust 1.1.0 crate, the functional spec (ADR 0001). It is read as text and never built, run
  or edited.

## Porting a module

Follow the work loop in [`../../CLAUDE.md`](../../CLAUDE.md), one module per verified part:
1. Port the module from `rust-old/src/<module>.rs` into `src/<module>.cyr`, in 1.1.0's operation order, and add it
   to `[lib] modules`.
2. Write its Python model and golden grid in `scripts/golden/`, independently of the port.
3. Replay the rows with `cyrius test` (`tests/parity.tcyr`), and carry the module's Rust tests into
   `tests/<module>.tcyr`.
4. Twin its benchmarks, run the cleanliness check, and record the part in `CHANGELOG.md` and `state.md`.

Write an ADR ([`../adr/template.md`](../adr/template.md)) when a design choice departs from the plan, and add an
ADR 0002 row for every API change.
