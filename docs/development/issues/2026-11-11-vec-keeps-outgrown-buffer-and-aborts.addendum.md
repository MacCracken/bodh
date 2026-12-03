<!-- Filed 2026-12-03: appended to cyrius/docs/development/issues/2026-11-11-vec-keeps-outgrown-buffer-and-aborts.md -->

## Also needed: bodh, the capacity abort reached through bayan (2026-12-02, cyrius 6.7.18)

bodh's JSON readers (bodh ADR 0004, `src/json.cyr`) build bayan's tree, whose arrays grow with `vec_push_a`. As
pramana found, a long enough document's array would double past `VEC_CAP_MAX` and end the process, where bodh's
library rule is to return an error. bodh carries pramana's guard (ledger L8): `_bdh_json_open` refuses a document
longer than twice the largest capacity a vec can reach, with `BDH_ERR_OUT_OF_MEMORY`, before bayan sees it. It goes
once `vec_push_a` returns −1 past the cap.
