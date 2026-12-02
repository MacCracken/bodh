//! # Bodh — Psychology Engine
//!
//! **बोध** (Sanskrit: awareness, understanding)
//!
//! A Rust library for computational psychology: cognition, perception,
//! learning, decision-making, psychometrics, and psychophysics.
//!
//! ## Modules
//!
//! - [`psychophysics`] — Weber-Fechner, Stevens' power law, Fitts' law, Hick's law
//! - [`cognition`] — Working memory, dual process theory, cognitive load
//! - [`learning`] — Ebbinghaus forgetting curve, spaced repetition, conditioning
//! - [`decision`] — Prospect theory, expected utility, bounded rationality
//! - [`perception`] — Signal detection theory (d'), Gestalt principles
//! - [`psychometrics`] — Cronbach's alpha, reliability, Big Five measurement
//! - [`development`] — Piaget stages, Erikson stages
//! - [`emotion`] — Russell circumplex, Ekman basic emotions, appraisal, regulation
//! - [`memory`] — ACT-R base-level activation, spreading activation, retrieval
//! - [`bayesian`] — Bayes' theorem, belief updating, base rate neglect
//! - [`social`] — Asch conformity, social impact, attribution, comparison
//! - [`motivation`] — Self-determination theory, expectancy-value, flow state
//! - [`attention`] — Posner cueing, feature integration, attentional blink
//! - [`irt`] — Item Response Theory (1PL/2PL/3PL), information functions
//! - [`stress`] — Transactional stress model, coping, stress-performance
//! - [`bridge`] — Cross-crate bridges for pramana statistics integration
//!
//! ## Example
//!
//! ```
//! use bodh::psychophysics;
//!
//! // Fitts' law: index of difficulty for a mouse target
//! let id = psychophysics::fitts_law(256.0, 4.0).unwrap();
//! assert!((id - 7.0).abs() < 1e-10); // 7 bits
//!
//! // Ebbinghaus forgetting curve
//! let retention = bodh::learning::ebbinghaus_forgetting(0.0, 1.0).unwrap();
//! assert!((retention - 1.0).abs() < 1e-10); // perfect at t=0
//! ```
//!
//! ## Features
//!
//! | Feature | Default | Description |
//! |---------|---------|-------------|
//! | `std` | Yes | Standard library; platform float intrinsics |
//! | *(none)* | — | `no_std + alloc`: embedded targets and WASM; float math via `libm` |
//! | `full` | No | Everything (currently just `std`) |
//! | `logging`, `hisab`, `pramana` | No | Deprecated no-ops, retained for compatibility |
//!
//! Float math: with `std`, bodh uses the platform's float intrinsics (fastest).
//! Without it, transcendental functions fall back to `libm` — portable and
//! bit-identical on every platform, but slower (notably `powf`).

#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![warn(missing_docs)]

extern crate alloc;

mod math;

pub mod attention;
pub mod bayesian;
pub mod bridge;
pub mod cognition;
pub mod decision;
pub mod development;
pub mod emotion;
pub mod error;
pub mod irt;
pub mod learning;
pub mod memory;
pub mod motivation;
pub mod perception;
pub mod psychometrics;
pub mod psychophysics;
pub mod social;
pub mod stress;

pub use error::BodhError;
