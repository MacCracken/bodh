# Bodh

**बोध** (Sanskrit: awareness, understanding) — Psychology engine for cognition, perception, learning, and decision-making.

Part of the [AGNOS](https://github.com/MacCracken/agnosticos) science crate ecosystem.

bodh is a [Cyrius](https://github.com/MacCracken/cyrius) library, ported from the Rust crate 1.1.0. It has every
model, default and validation rule of 1.1.0, and every transcendental is correctly rounded, so it gives the same bits
on every target. Moving from the Rust crate? See the [migration guide](docs/guides/migration-2.0.md). The Rust crate
stays at 1.1.0 and gets no further releases.

## Key Capabilities

- **Psychophysics**: Weber-Fechner law, Stevens' power law, Fitts' law, Hick's law
- **Cognition**: Working memory (Baddeley), dual process theory (Kahneman), cognitive load
- **Learning**: Ebbinghaus forgetting curve, spaced repetition, Rescorla-Wagner conditioning
- **Decision-making**: Prospect theory (Kahneman/Tversky), expected utility, bounded rationality
- **Perception**: Signal detection theory (d-prime), Gestalt principles
- **Psychometrics**: Cronbach's alpha, split-half reliability, Big Five measurement
- **Development**: Piaget stages, Erikson psychosocial stages
- **Emotion**: Russell circumplex, Ekman basic emotions, Scherer appraisal, Gross regulation, Yerkes-Dodson
- **Memory**: ACT-R base-level and spreading activation, retrieval probability/latency, levels of processing
- **Bayesian cognition**: Bayes' theorem, sequential updating, base-rate neglect, conservatism
- **Social**: Asch conformity, Latané social impact, Kelley attribution, social comparison
- **Motivation**: Self-determination theory, expectancy-value, flow, goal gradient
- **Attention**: Posner cueing, inhibition of return, visual search, attentional blink
- **Item Response Theory**: 1PL/2PL/3PL, item and test information
- **Stress**: Lazarus transactional model, coping fit, resource depletion, burnout risk

## Quick Start

Declare bodh in your `cyrius.cyml`, then run `cyrius deps`:

```toml
[deps.bodh]
git = "https://github.com/MacCracken/bodh.git"
tag = "2.1.1"
modules = ["dist/bodh.cyr"]
```

```cyrius
include "lib/bodh.cyr"

fn main(): i64 {
    # Fitts' law: the index of difficulty of a UI target
    var t, v = bdh_fitts_law(256.0, 4.0);
    if (is_ok(t) == 0) { return 1; }             # v would be a BDH_ERR_* code
    var id: f64 = v;                             # 7 bits

    # Ebbinghaus forgetting curve
    var t2, v2 = bdh_ebbinghaus_forgetting(0.0, 1.0);
    var retention: f64 = v2;                     # 1.0: perfect at t = 0

    # Prospect theory: a loss weighs more than a gain of the same size
    var t3, v3 = bdh_prospect_theory_value(200.0, 100.0, 0.88, 0.88, 2.25);
    var t4, v4 = bdh_prospect_theory_value(0.0, 100.0, 0.88, 0.88, 2.25);
    var gain: f64 = v3;                          # 57.54
    var loss: f64 = v4;                          # -129.47
    return 0;
}

var rc = main();
sys_exit_group(rc);
```

[`docs/examples/basic.cyr`](docs/examples/basic.cyr) is a complete program, and
[getting started](docs/guides/getting-started.md) shows how results, structs, enums and JSON look.

## Accuracy

Every value bodh computes is checked against a reference: 1.1.0's function evaluated in binary64, in its operation
order, with exp, expm1, ln, log2, log1p, pow, tanh and atan2 correctly rounded by MPFR
([ADR 0001](docs/adr/0001-cyrius-port-with-python-oracle.md),
[ADR 0003](docs/adr/0003-correct-rounding-is-the-accuracy-target.md)). From 2.1, a function whose rounding errors grew
is evaluated in a better order, so far `burnout_risk`, `asch_conformity`, `fitts_law`, `hicks_law` and
`ebbinghaus_forgetting` ([ADR 0005](docs/adr/0005-accuracy-of-composite-functions.md)). Two Python models, written apart, produce
the golden corpus, 287,004 rows. On x86_64 ELF, PE and aarch64 the port matches 286,076 of them bit for bit; the
other 928 are refusals the [API differences](docs/adr/0002-port-api-divergences.md) record (rows 8 and 16), each
accepted only where its row's note names it. The oracle is Python's standard library and libmpfr; no Rust runs
anywhere.

## Build and test

```sh
cyrius deps                                   # resolve dependencies
cyrius build src/main.cyr build/bodh          # compile
python3 -I -B scripts/golden/gen.py .         # write the golden corpus (generated, never committed)
cyrius test                                   # the tests, and the corpus replayed (tests/parity.tcyr)
cyrius bench                                  # the benchmarks
bash scripts/gates.sh                         # every gate, on three targets
```

## Documentation

- [Migration guide](docs/guides/migration-2.0.md): from the Rust crate 1.1.0 to 2.0.0
- [Getting started](docs/guides/getting-started.md)
- [Architecture decisions](docs/adr/), among them
  [the API differences from 1.1.0](docs/adr/0002-port-api-divergences.md)
- [Benchmarks](docs/benchmarks-rust-v-cyrius.md): each of 1.1.0's 48 benches beside its Cyrius twin
- [Port plan](docs/development/bodh-port-plan.md), [state](docs/development/state.md) and
  [roadmap](docs/development/roadmap.md)

## Consumers

- **bhava** — psychometric validation of personality measurements: bhava 3.0, its Cyrius port, pins this library under
  its `psychology` feature; bhava 2.x stays on the Rust crate 1.x
- **kiran/joshua** — NPC cognition, player modeling
- **agnosai** — decision-making models for agents

## License

GPL-3.0-only
