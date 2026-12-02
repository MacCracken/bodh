# Architecture notes

Non-obvious constraints, quirks, and invariants that a reader cannot derive from the code alone. Numbered chronologically — never renumber.

Not decisions (those live in [`../adr/`](../adr/)) and not guides (those live in [`../guides/`](../guides/)). An item here describes *how the world is*, not *what we chose* or *how to do something*.

## Items

_Empty. Add a numbered entry (`001-kebab-case-title.md`) the first time the code has a non-obvious invariant a reader can't derive. Do not write entries for decisions — those are ADRs._

The Rust 1.1.0 crate's module map is [`rust-old/docs/architecture/overview.md`](../../rust-old/docs/architecture/overview.md), part of the functional spec. The Cyrius module order is the `[lib] modules` list in `cyrius.cyml` (port plan §4.1).
