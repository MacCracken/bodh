<!-- Filed 2026-12-03: appended to bayan/docs/development/issues/2026-10-31-bundle-carries-unicode-tables-into-every-binary.md -->

> **Closed in bayan 1.11.2; retired in bodh 2.1.0 (2026-12-24, cyrius 6.7.24).** bayan 1.11.2 (its ADR 0016) carries
> small Unicode tables of its own (11,436 bytes in 1.11.7) instead of including the stdlib's, about 300 KB. With
> cyrius's dead-code elimination, bodh's scaffold binary, 403,240 B at cyrius 6.7.18, is 16,888 B at 6.7.24.

## Also measured by bodh (2026-12-02, cyrius 6.7.18)

bodh reads JSON with bayan's tree only (no markdown), and since its JSON readers landed `bayan` is in its `[deps]
stdlib`, which every compile takes in. With `[build] dce = true`, bodh's scaffold binary (`src/main.cyr`, which prints
one line and calls nothing of bayan's) grows from 31,048 to 403,240 bytes, and its build from 0.15 to 0.51 s. Every
consumer of bodh's bundle pays the same, since `dist/bodh.deps` now names bayan. A JSON-only sublib in the stdlib's
`lib/`, the proposed fix, would remove it.
