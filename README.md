# Bodh

**बोध** (Sanskrit: awareness, understanding) — Psychology engine for cognition, perception, learning, and decision-making.

Part of the [AGNOS](https://github.com/MacCracken/agnosticos) science crate ecosystem.

> **Porting to Cyrius.** bodh 1.1.0 is the final Rust release; the Cyrius port ships as 2.0.0. Until
> then the Rust crate lives in [`rust-old/`](rust-old/) as the port's functional spec, and the usage below describes
> it. See the [port plan](docs/development/bodh-port-plan.md) and [state](docs/development/state.md).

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

```rust
use bodh::psychophysics;

// Fitts' law: index of difficulty for a UI target
let id = psychophysics::fitts_law(256.0, 4.0).unwrap();
assert!((id - 7.0).abs() < 1e-10); // 7 bits

// Ebbinghaus forgetting curve
let retention = bodh::learning::ebbinghaus_forgetting(0.0, 1.0).unwrap();
assert!((retention - 1.0).abs() < 1e-10); // perfect at t=0

// Prospect theory value function
let gain = bodh::decision::prospect_theory_value(200.0, 100.0, 0.88, 0.88, 2.25).unwrap();
let loss = bodh::decision::prospect_theory_value(0.0, 100.0, 0.88, 0.88, 2.25).unwrap();
assert!(loss.abs() > gain.abs()); // loss aversion
```

## Feature Flags

| Feature | Default | Description |
|---------|---------|-------------|
| `std` | Yes | Standard library; platform float intrinsics (fastest) |
| *(none)* | — | `no_std + alloc` for embedded and WASM; float math via `libm` |
| `full` | No | All features (currently just `std`) |
| `logging`, `hisab`, `pramana` | No | Deprecated no-ops, kept so existing builds compile |

```toml
# no_std + alloc
bodh = { version = "1.1", default-features = false }
```

Minimum supported Rust version: **1.100**.

## Consumers

- **bhava** — psychometric validation of personality measurements
- **kiran/joshua** — NPC cognition, player modeling
- **agnosai** — decision-making models for agents

## License

GPL-3.0-only
