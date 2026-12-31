# Three laws beyond 1 ulp: Hick's, Fitts' and Ebbinghaus'

**Status:** repaired in 2.1.1, 2026-12-31.
**Placement:** unpinned.
**Discovered:** 2026-12-30, by kiran, porting its component for how somebody thinks (its phase 10.2).
**Severity:** Low. For what people do in a game the digits don't matter.
**Affects:** bodh 2.1.0: `bdh_hicks_law`, `bdh_fitts_law`, `bdh_ebbinghaus_forgetting`.
**Needed by:** nobody in particular. kiran 2.0.0 works the three out itself (`UPSTREAM(L66)` in `src/cognition.cyr`), as it ships nothing that is more than 1 ulp off.

## Summary

ganita's logarithm and exponential are correctly rounded, but what goes into them is rounded already, and what comes out is multiplied. Held against exact arithmetic in kiran's oracle, 6,000 calls each:

| | how far off | where |
|---|---|---|
| `bdh_ebbinghaus_forgetting(t, S)` | up to 466 ulp | `-t / S` is rounded, and the exponential makes the error `t / S` times as large: 587 of a stability gives 466 ulp |
| `bdh_fitts_law(D, W)` | any number of ulps | near `W = 2 D`, where the result is about 0: the rounding of `2 D / W` is all that is left of it |
| `bdh_fitts_law(D, W)` | ±∞ in place of about ±1,500 | where `2 D / W` doesn't fit into an f64, although its logarithm does |
| `bdh_hicks_law(n, b)` | up to 1.5 ulp | two roundings, one after the other |

## What would do

- **Ebbinghaus**: `t / S` in two parts, `q = t / S` and what is missing, `r = (t - q S) / S` by an exact product; then `e^-q (1 - r)`.
- **Fitts**: the powers of 2 of `D` and `W` aside, so that a quotient from 0.7 to 1.4 is left; its logarithm with what is missing from the quotient added, `log2(q) + r / (q ln 2)`; then the powers of 2.
- **Hick**: the logarithm in two parts before it is multiplied.

kiran's three are in `src/cognition.cyr`, in three f64s each, 1.8 µs a call. They can be taken over as they are: GPL-3.0-only, as bodh.

## Repaired

All three are below 1 ulp from the exact value at every argument, held to it row by row in `scripts/golden/validate.py`
(ADR 0005, ADR 0002 row 24, `port-parity.md` §13):

| | 2.1.0 | 2.1.1 |
|---|---|---|
| `bdh_ebbinghaus_forgetting` | up to 502 ulp | 0.75 at most, 0.88 where the result is subnormal |
| `bdh_fitts_law` | any number of ulps, and ±∞ | 0.6 at most, and always finite |
| `bdh_hicks_law` | 1.5 ulp | 0.6 at most, 0.8 where the result is subnormal |

They are not kiran's three, which work in three f64s with logarithms of their own: bodh has a remainder and two f64s, on
ganita's correctly rounded expm1, in 0.04 to 0.17 µs a call.
