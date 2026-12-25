<!-- Filed 2026-12-03: appended to cyrius/docs/development/issues/2026-11-17-f64-parse-drops-exponent-digits-past-six.md, under "Consumers" -->

> **Closed in cyrius 6.7.20; retired in bodh 2.1.0 (2026-12-24, cyrius 6.7.24).** cyrius 6.7.20's parser keeps an
> exponent of any length. bodh reads the number as bayan does. The rows named here hold, `"0." + 999,999 zeros +
> "15e1000000"` among them.

- **bodh 2.0.0** (`src/json.cyr`, `_bdh_json_big_exp`, ledger L9): pramana's rewrite, carried with the
  JSON readers. bodh's golden corpus reads `"0." + 999,999 zeros + "15e1000000"` (exactly 1.5) as an f64 row, and
  `1e1000000`, `1.5e1000000` and `-1e-1000000` as f64, f32 and usize rows, with the verdicts of two independent
  Python models of serde_json. All match once the rewrite runs. It is converted to the stdlib parser once this is
  fixed, with bodh's `json::read` rows re-run.
