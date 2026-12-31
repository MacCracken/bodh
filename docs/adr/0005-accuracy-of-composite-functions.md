# 0005 — Accuracy of the composite functions from 2.1

**Status**: Accepted
**Date**: 2026-12-24 (bodh 2.1.0)

## Context

2.0 kept 1.1.0's operation order on correctly rounded primitives (ADR 0003 item 4) and measured how far each composite
function then lies from its true value (item 5, probe P7, `docs/development/port-parity.md` §5–8). Most stay within a
few ulps. A few lose far more, because a rounding made early is magnified later: `1 − e^(−x)` for a small x keeps none
of its bits once e^(−x) rounds to 1.

2.1 is the release line that repairs those. It needs one rule for how far a repair goes and what its gate is, so that
each function isn't argued afresh. Two facts shape the rule. A composite of correctly rounded steps is not itself
correctly rounded, so a gate at 0 ulp from the true value would fail functions that are as good as binary64 arithmetic
makes them. And near a zero of the result, or for a long product, the function's own condition number magnifies even
the one rounding that a primitive has to make.

## Decision

1. **Remove every rounding but the primitives' own.** Where a rounding before the last operation is magnified, the
   function is rewritten so that the magnified quantity is exact, or comes from a primitive that rounds it once. The
   formula stays 1.1.0's: only its evaluation changes.
2. **The gate, by condition.**
   - A well-conditioned function is held at ≤ 2 ulp from its true value (MPFR at 256 bits).
   - Where only a primitive's rounding meets an unbounded condition number, the gate is k·cond·u, as for a forward
     stable algorithm (N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, §1.5–1.6; Blanchard, Higham &
     Higham 2021, doi:10.1093/imanum/draa038), with k written beside the gate.
3. **The oracle moves with the function.** The golden rows stay class C at 0 ulp against the new operation order,
   evaluated with MPFR's correctly rounded primitives, and both models are rewritten independently (ADR 0001). Every
   golden row a change moves is measured against its true value before and after: none may leave the gate, and P7
   records the function's new error. ADR 0002 gains a row for each function moved.
4. **In place, for a function no consumer pins.** bhava's golden rows follow bodh's bits, so a function bhava calls
   changes only as the roadmap's consumer rule says: opt-in, or announced to bhava first.

**Applied in 2.1.0** to `burnout_risk` and `asch_conformity`, whose `1 − e^(−x)` is now `0 − expm1(−x)` with ganita's
correctly rounded expm1 (ganita 1.3.0 and later): the difference is rounded once, for every x ≥ 0. It is written as a
subtraction from 0 and not as a negation so that x = 0 gives +0, as 1.1.0's `1 − 1` does. bhava calls neither function.
The other operations stay in 1.1.0's order, and their roundings are not magnified: x·e^(−x) / (1 − e^(−x)), the condition
number, is at most 1.

It moves 322 of the two functions' 5,296 golden rows. Those rows lay up to 9·10¹⁵ ulp from their true values, every bit
lost, and lie within 1.21 ulp now. 299 of them came nearer. The other 23, where 2.0's two roundings had happened to
cancel, went from at most 0.5 ulp to at most 1.1. What the change does not reach is a product `i · d` that leaves
binary64's normal range before 1.1.0's order divides it by r, subnormal or infinite: 24 of `burnout_risk`'s golden rows,
at the range's edges, stay past 2 ulp for it.

**Applied in 2.1.1** to `fitts_law`, `hicks_law` and `ebbinghaus_forgetting`, and by them to their `_full` forms. kiran,
porting its cognition component, holds every function below 1 ulp and found these three past it
([issue](../development/issues/archived/2026-12-30-kiran-three-laws-beyond-one-ulp.md)). bhava, the one project that pins
bodh, doesn't call them, so they change in place.

- **A quotient keeps its remainder.** `log2(2D / W)` near W = 2D and `e^(−t / S)` lose what the quotient's rounding
  drops. `_bdh_log2_quotient` never forms the quotient: with the powers of 2 taken out it is (2 / ln 2) · atanh((x − y) /
  (x + y)), whose difference is exact, in two f64s. `_bdh_exp_neg_quotient` takes r = t − qS from an exact product, and
  gives 2^-k · (1 + expm1(y)) for y = k ln 2 − q − r / S, with ganita's correctly rounded expm1. Where r is 0 it stays the
  correctly rounded e^(−q), 1.1.0's value.
- **What is held.** Every golden row of the three lies below 1 ulp from its true value, by a gate in `validate.py` with
  Python's decimal arithmetic: 0.50, 0.50 and 0.60 at most. By their roundings the bounds are 0.6, 0.6 (0.8 for a
  subnormal product) and 0.75 ulp (0.88 for a subnormal retention); 700,000 seeded calls of Fitts' law reach 0.555, and
  200,000 of the retention 0.745.
- **Two results become finite.** 1.1.0's `2 · D` overflowed and its quotient underflowed, and Fitts' law gave Ok(±∞) for
  logarithms of about ±1,500. It has the logarithm now. A `b` so large that Hick's product overflows still gives ±∞.
- **`log2p1` isn't needed for it**, which the roadmap's wave c waited for. The Shannon form can take the same helper.

It moves 364 of the three functions' 2,479 golden rows of 2.1.0, 256 of them nearer their true value, 2 farther (0.45 →
0.60 and 0.498 → 0.502 ulp), and 106 from ±∞ to the logarithm. Of the `_full` forms' 11,223 it moves 539: they add or
multiply once more, and stay as conditioned as they were.

## Consequences

- **Positive** — each later wave of 2.1 has its target and its gate before it starts, and a reader can tell a defect
  from conditioning.
- **Negative** — a 2.1 result can differ from 2.0's in the last place, and near a cancellation in many: an exposure of
  2⁻⁶⁰ gave a burnout risk of 0 and gives 2⁻⁶⁰.
- **Neutral** — P7 stays a measurement. Its table is where item 2's numbers are read, for the functions 2.1 has taken.

## Alternatives considered

- **Correct rounding of every composite function**: it needs a multi-precision path and a hard-case argument for each
  function, for psychology models whose parameters are known to two digits.
- **A Taylor branch for small x**: two formulas and a threshold where one correctly rounded primitive does it.
- **Leaving the cancellations** as 1.1.0 has them: they are defects of evaluation, not of the models (ADR 0001 ports
  1.1.0's functions, not its rounding errors).
