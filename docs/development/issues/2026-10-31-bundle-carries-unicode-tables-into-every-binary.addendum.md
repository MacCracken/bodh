<!-- Filed 2026-12-03: appended to bayan/docs/development/issues/2026-10-31-bundle-carries-unicode-tables-into-every-binary.md -->

## Also measured by bodh (2026-12-02, cyrius 6.7.18)

bodh reads JSON with bayan's tree only (no markdown), and since its JSON readers landed `bayan` is in its `[deps]
stdlib`, which every compile takes in. With `[build] dce = true`, bodh's scaffold binary (`src/main.cyr`, which prints
one line and calls nothing of bayan's) grows from 31,048 to 403,240 bytes, and its build from 0.15 to 0.51 s. Every
consumer of bodh's bundle pays the same, since `dist/bodh.deps` now names bayan. A JSON-only sublib in the stdlib's
`lib/`, the proposed fix, would remove it.
