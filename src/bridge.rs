//! Cross-crate bridges — convert primitive values from pramana statistics
//! outputs into bodh psychology parameters and vice versa.
//!
//! All functions accept only primitives (f64, &\[f64\], usize) — no pramana
//! types cross the boundary. Game engines call pramana independently, then
//! pass results through these bridges.
//!
//! Most bridges are infallible conversions returning a bare `f64`: invalid
//! inputs map to the neutral value each function documents, and NaN
//! propagates unless stated otherwise.

use crate::error::{BodhError, Result, validate_finite};
use crate::math;
use alloc::format;
use serde::{Deserialize, Serialize};

// ── Statistics → Signal Detection ─────────────────────────────────────────

/// Convert a one-sample (or paired) t-statistic to a standardized effect
/// (`d_z`), used as an approximate d-prime (d').
///
/// `d ≈ t / √n`. For two independent groups use
/// [`t_statistic_to_cohens_d`]. Returns 0.0 for `n = 0`.
///
/// Used when converting between inferential statistics and signal
/// detection sensitivity measures.
#[must_use]
#[inline]
pub fn t_statistic_to_d_prime(t: f64, n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    t / math::sqrt(n as f64)
}

/// Convert an independent-samples t-statistic to Cohen's d effect size.
///
/// `d = t × √(1/n1 + 1/n2)` (Lakens, 2013, eq. 2; Borenstein et al., 2009).
///
/// The common shortcut `2t / √df` is only valid for equal group sizes; with
/// unequal groups it is badly biased (t = 3, n = 10 vs 90: 0.61 instead of
/// 1.00).
///
/// Cohen's d maps to perceptual discriminability: d ≈ 0.2 (small),
/// 0.5 (medium), 0.8 (large). Returns 0.0 if either group is empty or there
/// are fewer than 3 observations in total (no degrees of freedom).
#[must_use]
#[inline]
pub fn t_statistic_to_cohens_d(t: f64, n1: usize, n2: usize) -> f64 {
    if n1 == 0 || n2 == 0 || n1.saturating_add(n2) < 3 {
        return 0.0;
    }
    t * math::sqrt(1.0 / n1 as f64 + 1.0 / n2 as f64)
}

// ── Statistics → Psychometrics ────────────────────────────────────────────

/// Clamp a PCA/factor-analysis explained-variance proportion to `[0, 1]`
/// for use as a rough reliability-like index.
///
/// This is **not** a reliability coefficient, nor a lower bound on one: two
/// items correlating 0.2 have a first component explaining 60% of the
/// variance, while their reliability (alpha, Spearman-Brown) is only 0.33.
/// For a real estimate from a first eigenvalue `λ₁` over `k` items, use
/// Armor's theta: `θ = (k / (k − 1)) × (1 − 1/λ₁)`.
#[must_use]
#[inline]
pub fn variance_explained_to_reliability(proportion_explained: f64) -> f64 {
    proportion_explained.clamp(0.0, 1.0)
}

/// Convert Pearson correlation (r) to the coefficient of determination (r²).
///
/// Returns `(r², r²)`: the second element was documented as an effect-size
/// category but has always repeated r². Use [`correlation_effect_size`],
/// which returns a real [`EffectSize`] and rejects |r| > 1.
#[deprecated(
    since = "1.1.0",
    note = "returns r² twice; use `correlation_effect_size` for an effect-size category"
)]
#[must_use]
#[inline]
pub fn correlation_to_determination(r: f64) -> (f64, f64) {
    let r_sq = r * r;
    (r_sq, r_sq)
}

/// Cohen's (1988) effect-size categories for a correlation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum EffectSize {
    /// |r| < 0.1 (r² < 0.01).
    Negligible,
    /// 0.1 ≤ |r| < 0.3 (0.01 ≤ r² < 0.09).
    Small,
    /// 0.3 ≤ |r| < 0.5 (0.09 ≤ r² < 0.25).
    Medium,
    /// |r| ≥ 0.5 (r² ≥ 0.25).
    Large,
}

/// Convert Pearson correlation (r) to the coefficient of determination (r²)
/// and Cohen's (1988) effect-size category.
///
/// Returns `(r², category)`.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if `r` is non-finite or |r| > 1.
#[inline]
#[must_use = "returns r² and its category without side effects"]
pub fn correlation_effect_size(r: f64) -> Result<(f64, EffectSize)> {
    validate_finite(r, "r")?;
    if r.abs() > 1.0 {
        return Err(BodhError::InvalidParameter(format!(
            "correlation must be in [-1, 1], got {r}"
        )));
    }
    let abs_r = r.abs();
    let category = if abs_r < 0.1 {
        EffectSize::Negligible
    } else if abs_r < 0.3 {
        EffectSize::Small
    } else if abs_r < 0.5 {
        EffectSize::Medium
    } else {
        EffectSize::Large
    };
    Ok((r * r, category))
}

// ── Statistics → Learning ─────────────────────────────────────────────────

/// Convert regression slope and intercept from log-log fit to
/// power law of practice parameters.
///
/// If the regression was `ln(RT) = intercept + slope × ln(trial)`,
/// then `a = exp(intercept)` and `b = -slope`.
///
/// Returns `(initial_time, learning_rate)` for `T = a × N^(-b)`.
#[must_use]
#[inline]
pub fn loglog_regression_to_learning_rate(intercept: f64, slope: f64) -> (f64, f64) {
    (math::exp(intercept), -slope)
}

/// Convert an exponential smoothing parameter (alpha) to the memory
/// stability of the forgetting curve `R = e^(−t/S)`.
///
/// An exponentially weighted moving average weights an observation `t` steps
/// old by `(1 − α)^t = e^(t·ln(1 − α))`, so its time constant is exactly
///
/// `S = −1 / ln(1 − α)` (in smoothing steps).
///
/// For small α this is ≈ `1/α − 1/2`; the cruder `1/α` used before 1.1.0
/// was 2.5× too large at α = 0.9. Higher alpha means faster adaptation
/// (shorter memory). Returns `f64::MAX` for α ≤ 0 (no forgetting), 0.0 for
/// α ≥ 1 (no memory), and NaN for NaN.
#[must_use]
#[inline]
pub fn smoothing_alpha_to_stability(alpha: f64) -> f64 {
    if alpha.is_nan() {
        return f64::NAN;
    }
    if alpha <= 0.0 {
        return f64::MAX;
    }
    if alpha >= 1.0 {
        return 0.0;
    }
    -1.0 / math::ln_1p(-alpha)
}

// ── Statistics → Decision Making ──────────────────────────────────────────

/// Convert a Bayesian posterior probability to odds (not an odds ratio).
///
/// `odds = p / (1 - p)`
///
/// Returns `f64::MAX` for p ≥ 1 and 0.0 for p ≤ 0; NaN propagates.
///
/// Useful for converting pramana's `bayes_theorem()` output to
/// bodh's odds-based decision models.
#[must_use]
#[inline]
pub fn posterior_to_odds(posterior: f64) -> f64 {
    if posterior >= 1.0 {
        return f64::MAX;
    }
    if posterior <= 0.0 {
        return 0.0;
    }
    posterior / (1.0 - posterior)
}

/// Convert a logistic regression coefficient to the odds ratio per unit
/// increase in the predictor.
///
/// For a logistic model with coefficient β, the odds ratio is `e^β`.
/// This returns the odds ratio, which can feed into prospect theory
/// or decision weighting models.
#[must_use]
#[inline]
pub fn logistic_coeff_to_odds_ratio(beta: f64) -> f64 {
    math::exp(beta)
}

// ── Statistics → Emotion/Arousal ──────────────────────────────────────────

/// Convert distribution variance to arousal uncertainty.
///
/// Higher variance in behavioral measures maps to higher uncertainty,
/// which can drive arousal in the Yerkes-Dodson model. Normalises
/// by a reference variance to produce a 0–1 arousal estimate.
///
/// Returns 0.0 for an invalid reference variance or a NaN variance.
#[must_use]
#[inline]
pub fn variance_to_arousal(variance: f64, reference_variance: f64) -> f64 {
    if reference_variance <= 0.0 || !reference_variance.is_finite() {
        return 0.0;
    }
    math::clamp01(variance / reference_variance)
}

/// Convert z-score to a valence estimate.
///
/// Positive z → positive valence, negative z → negative valence.
/// Maps via tanh to keep output in \[-1, 1\].
#[must_use]
#[inline]
pub fn z_score_to_valence(z: f64) -> f64 {
    math::tanh(z)
}

// ── Statistics → Social ───────────────────────────────────────────────────

/// Convert ANOVA F-statistic to an effect size (eta-squared).
///
/// `η² = (F × df_between) / (F × df_between + df_within)`
///
/// For a one-way ANOVA this is η²; in factorial designs, with the effect's
/// df and the error df, it is **partial** η².
///
/// Useful for quantifying the magnitude of between-group differences
/// in social conformity or group comparison studies. Returns 0.0 for
/// F ≤ 0, NaN F, or zero df; 1.0 for F = +∞ (with `df_between > 0`).
#[must_use]
#[inline]
pub fn f_statistic_to_eta_squared(f: f64, df_between: usize, df_within: usize) -> f64 {
    if df_within == 0 || df_between == 0 || f.is_nan() || f <= 0.0 {
        return 0.0;
    }
    if f.is_infinite() {
        return 1.0;
    }
    let num = f * df_between as f64;
    let denom = num + df_within as f64;
    if denom < 1e-15 {
        return 0.0;
    }
    (num / denom).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Signal detection ──

    #[test]
    fn test_t_to_d_prime() {
        // t=2.0, n=100: d' = 2/10 = 0.2
        let d = t_statistic_to_d_prime(2.0, 100);
        assert!((d - 0.2).abs() < 1e-10);
    }

    #[test]
    fn test_t_to_d_prime_zero_n() {
        assert!(t_statistic_to_d_prime(2.0, 0).abs() < 1e-10);
    }

    #[test]
    fn test_t_to_cohens_d() {
        // t = 3, n1 = n2 = 30: d = 3 * sqrt(1/30 + 1/30) = 0.774597.
        let d = t_statistic_to_cohens_d(3.0, 30, 30);
        assert!((d - 0.774_596_669_241_483_3).abs() < 1e-12);
    }

    #[test]
    fn test_t_to_cohens_d_unequal_groups() {
        // Regression: 2t/sqrt(df) gave 0.606 here; exact is 1.000.
        let d = t_statistic_to_cohens_d(3.0, 10, 90);
        assert!((d - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_t_to_cohens_d_degenerate_and_overflow() {
        assert_eq!(t_statistic_to_cohens_d(3.0, 0, 50), 0.0);
        assert_eq!(t_statistic_to_cohens_d(3.0, 1, 1), 0.0);
        // Regression: `n1 + n2` overflowed (debug panic) for huge sizes.
        let d = t_statistic_to_cohens_d(1.0, usize::MAX, 1);
        assert!((d - 1.0).abs() < 1e-9);
    }

    // ── Psychometrics ──

    #[test]
    fn test_variance_explained_clamps() {
        assert!((variance_explained_to_reliability(0.85) - 0.85).abs() < 1e-10);
        assert!((variance_explained_to_reliability(1.5) - 1.0).abs() < 1e-10);
        assert!((variance_explained_to_reliability(-0.1) - 0.0).abs() < 1e-10);
    }

    #[test]
    #[allow(deprecated)]
    fn test_correlation_to_determination() {
        let (r_sq, _) = correlation_to_determination(0.7);
        assert!((r_sq - 0.49).abs() < 1e-10);
    }

    #[test]
    fn test_correlation_effect_size() {
        let cases = [
            (0.05, EffectSize::Negligible),
            (0.1, EffectSize::Small),
            (-0.29, EffectSize::Small),
            (0.3, EffectSize::Medium),
            (0.5, EffectSize::Large),
            (-1.0, EffectSize::Large),
        ];
        for (r, expected) in cases {
            let (r_sq, category) = correlation_effect_size(r).unwrap();
            assert!((r_sq - r * r).abs() < 1e-15);
            assert_eq!(category, expected, "r = {r}");
        }
        assert!(correlation_effect_size(1.5).is_err());
        assert!(correlation_effect_size(f64::NAN).is_err());
    }

    #[test]
    fn test_effect_size_serde_roundtrip() {
        for e in [
            EffectSize::Negligible,
            EffectSize::Small,
            EffectSize::Medium,
            EffectSize::Large,
        ] {
            let json = serde_json::to_string(&e).unwrap();
            assert_eq!(e, serde_json::from_str::<EffectSize>(&json).unwrap());
        }
    }

    // ── Learning ──

    #[test]
    fn test_loglog_to_learning_rate() {
        // intercept = ln(10) ≈ 2.3026, slope = -0.3
        // → a = 10, b = 0.3
        let (a, b) = loglog_regression_to_learning_rate(10.0_f64.ln(), -0.3);
        assert!((a - 10.0).abs() < 1e-6);
        assert!((b - 0.3).abs() < 1e-10);
    }

    #[test]
    fn test_smoothing_to_stability() {
        // Exact EWMA time constant: S = -1 / ln(1 - alpha).
        assert!((smoothing_alpha_to_stability(0.1) - 9.491_221_581_029_905).abs() < 1e-12);
        assert!((smoothing_alpha_to_stability(0.5) - core::f64::consts::LOG2_E).abs() < 1e-12);
        assert_eq!(smoothing_alpha_to_stability(1.0), 0.0);
        assert_eq!(smoothing_alpha_to_stability(2.0), 0.0);
        assert!(smoothing_alpha_to_stability(f64::NAN).is_nan());
        // Small alpha: S ~ 1/alpha - 1/2.
        assert!((smoothing_alpha_to_stability(1e-6) - (1e6 - 0.5)).abs() < 1e-3);
    }

    #[test]
    fn test_smoothing_to_stability_zero() {
        assert_eq!(smoothing_alpha_to_stability(0.0), f64::MAX);
    }

    // ── Decision making ──

    #[test]
    fn test_posterior_to_odds() {
        // p=0.75 → odds = 3.0
        assert!((posterior_to_odds(0.75) - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_posterior_to_odds_extremes() {
        assert!(posterior_to_odds(0.0).abs() < 1e-10);
        assert_eq!(posterior_to_odds(1.0), f64::MAX);
    }

    #[test]
    fn test_logistic_coeff_to_odds_ratio() {
        // β=0 → OR=1.0 (no effect)
        assert!((logistic_coeff_to_odds_ratio(0.0) - 1.0).abs() < 1e-10);
        // β=ln(2) → OR=2.0
        assert!((logistic_coeff_to_odds_ratio(2.0_f64.ln()) - 2.0).abs() < 1e-10);
    }

    // ── Emotion/Arousal ──

    #[test]
    fn test_variance_to_arousal() {
        assert!((variance_to_arousal(5.0, 10.0) - 0.5).abs() < 1e-10);
        assert!((variance_to_arousal(20.0, 10.0) - 1.0).abs() < 1e-10); // clamped
    }

    #[test]
    fn test_z_score_to_valence() {
        assert!(z_score_to_valence(0.0).abs() < 1e-10);
        assert!(z_score_to_valence(3.0) > 0.9); // strongly positive
        assert!(z_score_to_valence(-3.0) < -0.9); // strongly negative
    }

    // ── Social ──

    #[test]
    fn test_f_to_eta_squared() {
        // F=5, df_b=2, df_w=27: η² = 10/(10+27) ≈ 0.270
        let eta = f_statistic_to_eta_squared(5.0, 2, 27);
        assert!((eta - 10.0 / 37.0).abs() < 1e-10);
    }

    #[test]
    fn test_f_to_eta_squared_infinite_and_nan() {
        assert_eq!(f_statistic_to_eta_squared(f64::INFINITY, 2, 30), 1.0);
        assert_eq!(f_statistic_to_eta_squared(f64::NAN, 2, 30), 0.0);
        assert!((variance_to_arousal(f64::NAN, 1.0)).abs() < 1e-15);
    }

    #[test]
    fn test_f_to_eta_squared_zero() {
        assert!(f_statistic_to_eta_squared(0.0, 2, 27).abs() < 1e-10);
    }
}
