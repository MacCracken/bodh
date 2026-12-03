<!-- Draft addendum: appended to cyrius/docs/development/issues/2026-11-17-f64-parse-drops-exponent-digits-past-six.md, under "Consumers" -->

- **bodh 2.0.0 (in port)** (`src/json.cyr`, `_bdh_json_big_exp`, ledger L9): pramana's rewrite, carried with the
  JSON readers. bodh's golden corpus reads `"0." + 999,999 zeros + "15e1000000"` (exactly 1.5) as an f64 row, and
  `1e1000000`, `1.5e1000000` and `-1e-1000000` as f64, f32 and usize rows, with the verdicts of two independent
  Python models of serde_json. All match once the rewrite runs. It is converted to the stdlib parser once this is
  fixed, with bodh's `json::read` rows re-run.
