# Architecture Decision Records

Decisions about bodh — what we chose, the context, and the consequences we accept. Use these when a future reader would reasonably ask *"why did we do it this way?"*

## Conventions

- **Filename**: `NNNN-kebab-case-title.md`, zero-padded to four digits. Never renumber.
- **One decision per ADR.** If a decision supersedes a prior one, add a new ADR and set the old one's status to `Superseded by NNNN`.
- **Status lifecycle**: `Proposed` → `Accepted` → (optionally) `Superseded` or `Deprecated`. Accepted records are amended, never rewritten.
- Use [`template.md`](template.md) as the starting point.

## ADR vs. architecture note vs. guide

| Kind | Lives in | Answers |
|---|---|---|
| ADR | `docs/adr/` | *Why did we choose X over Y?* |
| Architecture note | `docs/architecture/` | *What non-obvious constraint is true about the code?* |
| Guide | `docs/guides/` | *How do I do X?* |

## Index

| ADR | Title | Status |
|---|---|---|
| [0001](0001-cyrius-port-with-python-oracle.md) | Port to Cyrius as 2.0.0: Rust 1.1.0 as the functional spec, Python and MPFR as the oracle | Accepted 2026-12-02 |
| [0002](0002-port-api-divergences.md) | API divergences from Rust 1.1.0 in the Cyrius 2.0 port | Accepted 2026-12-02 (rows appended as the port finds them) |
| [0003](0003-correct-rounding-is-the-accuracy-target.md) | Correct rounding is the accuracy target | Accepted 2026-12-02; amended the same day (M0 part 3: P7's probit measurement), 2026-12-08 (2.0.2: `_bdh_cr_rsqrt`) and 2026-12-24 (2.1.0: ganita's tier, in place of a vendored copy) |
| [0004](0004-serde-compatible-json.md) | JSON byte-identical to serde_json | Accepted 2026-12-02; amended the same day (M1 part 3a: zmij 1.0.23; part 3b: the readers, `float_roundtrip`) and 2026-12-24 (2.1.0: bayan's own printers and number rules) |
| [0005](0005-accuracy-of-composite-functions.md) | Accuracy of the composite functions from 2.1 | Accepted 2026-12-24 |

The plan of record is [`docs/development/bodh-port-plan.md`](../development/bodh-port-plan.md).
