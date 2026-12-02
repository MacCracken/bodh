# 0001 — Port to Cyrius as 2.0.0: Rust 1.1.0 as the functional spec, Python and MPFR as the oracle

**Status**: Accepted
**Date**: 2026-12-02 (the maintainer accepted the port plan's decisions D1–D13: "Accept all")

## Context

AGNOS libraries are moving from Rust to Cyrius. kimiya, pramana and rasayan have shipped their 2.0 ports, and the
method they converged on has two parts. The last Rust release is frozen, and the port is checked value by value
against golden rows. Their latest amendments
([rasayan ADR 0005](../../../rasayan/docs/adr/0005-accuracy-is-the-reference.md),
[pramana ADR 010](../../../pramana/docs/decisions/010-python-proof-rust-tooling-removed.md)) took Rust out of the
tooling altogether. The Rust crate is read as a spec, and the golden values come from Python with MPFR.

bodh 1.1.0 has just been through a P(-1) audit, so it is a sound spec. It was released on 2026-12-01 and tagged
`1.1.0` at `522b448`, and every fix it made is under a regression test. The maintainer's direction for this port is
that Rust defines the functionality, while the oracles define accuracy and must not be written in Rust. The port
exists to leave Rust, so the oracles must not add a Rust dependency, even a dev one.

## Decision

bodh 2.0.0 is a Cyrius library, ported under
[`docs/development/bodh-port-plan.md`](../development/bodh-port-plan.md), the plan of record.

- **Rust 1.1.0 is the functional spec.** It moves to `rust-old/` and is read as text (by the Python models, the
  surface-parity check and the Rust-test ledger). It defines every function, constant and default, every refusal,
  and the order of its checks. It is never built, run or edited, and there is no Rust 1.x follow-up. Where the spec
  is wrong, the port does it right and an ADR 0002 row maps the difference.
- **The oracle is Python 3 with MPFR**: standard library only, with libmpfr through `ctypes` and no pip packages.
  - A golden value is 1.1.0's formula transcribed in its operation order and evaluated in binary64, with every
    transcendental correctly rounded.
  - Two independent Python models must agree on every row. The 390 Rust unit tests and the published reference
    values (class R) guard against a misreading the models and the port share.
- **No Rust anywhere in the tooling**: no generator crate, no hooks, no probe or bench twins, and no cargo job in CI.
  The Rust benchmark column is 1.1.0's criterion record on its tag.
- **The accepted decisions (plan §0.2)**:

| # | Decision |
|---|---|
| D1 | Freeze at 1.1.0 as tagged. The known model limitations are Cyrius 2.1.x work, after parity |
| D2 | Everything ports: every module, public function, `Default`, constant, JSON codec, test, bench and the example. The Cargo features and the `std`/`libm` split are not carried |
| D3 | The deprecated `correlation_to_determination` is not carried |
| D4 | T0 accuracy everywhere: 1.1.0's operation order on correctly rounded primitives, at 0 ulp. Probe P7 measures each composite function against MPFR's true value and files any miss for 2.1 |
| D5 | `powi(x, 2)` is `x * x`; `spaced_repetition_interval`'s general `powi` is the correctly rounded `pow` |
| D6 | `BDH_ERR_*` codes in Rust's variant order, plus `BUFFER_TOO_SMALL`, `OUT_OF_MEMORY` and `DESERIALIZE`, without message strings |
| D7 | Nothing returns an allocation. Structs and tuples go through out-pointers; `Option` is one word, −1 for `None`; `Vec` results fill caller buffers; scratch comes from a work-table pool |
| D8 | The psychometrics items are a flat row-major f32 k × n matrix |
| D9 | The prefix is `bdh`: `bdh_*`, `BDH_*`, `_bdh_*` and `Bdh*` |
| D10 | JSON is serde_json's text byte for byte, through a vendored `fmtf.cyr`, with readers on bayan's value tree |
| D11 | `Debug` is not carried; enum names come from `bdh_<enum>_name` |
| D12 | The golden corpus is generated in CI and never committed; only its sha256 digests are committed |
| D13 | One `[lib]` bundle with dead-code elimination. 2.0.0 at M6 |

## Consequences

- **Positive**
  - The project verifies itself with Cyrius, Python and MPFR only, with no Rust toolchain.
  - The reference is the right answer, not one implementation's printed bits.
  - Results are correctly rounded and identical on x86_64 ELF, PE and aarch64.
  - With no glibc bits in the reference, the corpus is the same on any host that has MPFR.
- **Negative**
  - No run of the original code checks the Python models. A misreading shared by a model and the port would pass;
    the second model, the ported Rust tests and the class R references are the guards.
  - bodh carries its own copy of the correctly rounded primitives, merged from kimiya's, pramana's and ushma's,
    until ganita ships a correctly rounded tier.
  - The correctly rounded calls cost more than glibc's, and bodh's functions are small, so expect bench ratios at
    the high end of the siblings' 4–8×.
  - Error messages lose their detail strings.
- **Neutral**
  - bhava and other Rust consumers stay on crates.io 1.x until they port.
  - The API changes are listed in ADR 0002 and the migration guide.
  - `rust-old/` is deleted after 2.0.x.

## Alternatives considered

- **Rust 1.1.0 as an executable oracle**, the method of tanmatra and kimiya. Rejected: it keeps the project
  dependent on the language it is leaving, and it defines "correct" as whatever Rust printed on one glibc.
- **A Rust 1.2.0 batch of the model fixes before freezing**, as rasayan did. Rejected: it means more Rust work, and
  the fixes are better done once, in Cyrius, on the oracle.
- **Porting without an oracle.** Rejected: hand-checked values drift, and the siblings' corpora caught defects their
  tests missed.
