//! Decision-making — prospect theory, expected utility, bounded rationality.

use crate::error::{
    BodhError, Result, finite_result, validate_finite, validate_positive, validate_unit,
};
use crate::math;
use alloc::format;

/// Tversky & Kahneman (1992) median value-function exponent (gains and losses).
pub const TK92_ALPHA: f64 = 0.88;
/// Tversky & Kahneman (1992) median loss-aversion coefficient.
pub const TK92_LAMBDA: f64 = 2.25;
/// Tversky & Kahneman (1992) median probability-weighting `gamma` for gains.
pub const TK92_GAMMA_GAINS: f64 = 0.61;
/// Tversky & Kahneman (1992) median probability-weighting `gamma` for losses.
pub const TK92_GAMMA_LOSSES: f64 = 0.69;
/// Smallest `gamma` for which the TK92 weighting function is monotone.
///
/// Below `gamma ≈ 0.279`, `w(p)` decreases near `p = 0`, so decision weights
/// can go negative and violate stochastic dominance (Ingersoll, 2008).
pub const PROBABILITY_WEIGHTING_MIN_GAMMA: f64 = 0.28;

/// Prospect theory value function (Kahneman & Tversky, 1979; parametric
/// form from Tversky & Kahneman, 1992).
///
/// For gains (`outcome >= reference`):
///   `v = (outcome - reference)^alpha`
///
/// For losses (`outcome < reference`):
///   `v = -lambda * (reference - outcome)^beta`
///
/// Typical parameters (TK92 medians): alpha = beta = [`TK92_ALPHA`] (0.88),
/// lambda = [`TK92_LAMBDA`] (2.25).
///
/// The function is concave for gains (risk aversion) and convex for
/// losses (risk seeking), with losses weighted more heavily (loss aversion).
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if alpha, beta, or lambda are non-positive,
/// or [`BodhError::ComputationError`] if the result overflows.
#[inline]
#[must_use = "returns the subjective value without side effects"]
pub fn prospect_theory_value(
    outcome: f64,
    reference: f64,
    alpha: f64,
    beta: f64,
    lambda: f64,
) -> Result<f64> {
    validate_finite(outcome, "outcome")?;
    validate_finite(reference, "reference")?;
    validate_positive(alpha, "alpha")?;
    validate_positive(beta, "beta")?;
    validate_positive(lambda, "lambda")?;

    let x = outcome - reference;
    let v = if x >= 0.0 {
        math::powf(x, alpha)
    } else {
        -lambda * math::powf(-x, beta)
    };
    finite_result(v, "prospect value")
}

/// Expected utility: weighted sum of utilities.
///
/// `EU = sum(p_i * u_i)` for each (probability, utility) pair.
///
/// The probabilities may sum to less than 1 (a partial list of outcomes),
/// but not to more.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if any probability is outside
/// `[0, 1]`, the probabilities sum to more than 1, or a utility is
/// non-finite; [`BodhError::ComputationError`] if the sum overflows.
#[must_use = "returns the expected utility without side effects"]
pub fn expected_utility(outcomes: &[(f64, f64)]) -> Result<f64> {
    let mut eu = 0.0;
    let mut total_p = 0.0;
    for &(prob, utility) in outcomes {
        validate_unit(prob, "probability")?;
        validate_finite(utility, "utility")?;
        total_p += prob;
        eu += prob * utility;
    }
    if total_p > 1.0 + 1e-9 {
        return Err(BodhError::InvalidParameter(format!(
            "probabilities must sum to at most 1, got {total_p}"
        )));
    }
    finite_result(eu, "expected utility")
}

/// Anchoring bias model: adjusted estimate from an anchor.
///
/// `estimate = anchor + adjustment_factor * (true_value - anchor)`
///
/// When `adjustment_factor = 1.0`, the estimate equals the true value.
/// When `adjustment_factor = 0.0`, the estimate equals the anchor
/// (complete anchoring).
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if parameters are non-finite or
/// adjustment_factor is outside [0, 1].
#[inline]
#[must_use = "returns the biased estimate without side effects"]
pub fn anchoring_bias(anchor: f64, true_value: f64, adjustment_factor: f64) -> Result<f64> {
    validate_finite(anchor, "anchor")?;
    validate_finite(true_value, "true_value")?;
    validate_finite(adjustment_factor, "adjustment_factor")?;
    if !(0.0..=1.0).contains(&adjustment_factor) {
        return Err(BodhError::InvalidParameter(
            "adjustment_factor must be in [0, 1]".into(),
        ));
    }
    Ok(anchor + adjustment_factor * (true_value - anchor))
}

/// Satisficing model (Simon's bounded rationality).
///
/// Given a list of options with utility values, returns the index of the
/// first option that meets or exceeds the aspiration level. Returns `None`
/// if no option is satisfactory.
#[must_use = "returns the satisficing choice without side effects"]
pub fn satisfice(options: &[f64], aspiration_level: f64) -> Option<usize> {
    options
        .iter()
        .position(|&utility| utility >= aspiration_level)
}

/// Regret for a choice: difference between the best possible outcome
/// and the chosen outcome.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if inputs are non-finite.
#[inline]
#[must_use = "returns the regret value without side effects"]
pub fn regret(chosen_outcome: f64, best_outcome: f64) -> Result<f64> {
    validate_finite(chosen_outcome, "chosen_outcome")?;
    validate_finite(best_outcome, "best_outcome")?;
    Ok((best_outcome - chosen_outcome).max(0.0))
}

/// Probability weighting function (Tversky & Kahneman, 1992).
///
/// `w(p) = p^gamma / (p^gamma + (1-p)^gamma)^(1/gamma)`
///
/// Overweights small probabilities, underweights moderate-to-high ones.
/// TK92 medians: gamma = [`TK92_GAMMA_GAINS`] (0.61) for gains and
/// [`TK92_GAMMA_LOSSES`] (0.69) for losses.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if p is outside [0, 1] or gamma is
/// non-finite or below [`PROBABILITY_WEIGHTING_MIN_GAMMA`] (where `w` stops
/// being monotone).
#[inline]
#[must_use = "returns the decision weight without side effects"]
pub fn probability_weighting(p: f64, gamma: f64) -> Result<f64> {
    validate_unit(p, "p")?;
    validate_positive(gamma, "gamma")?;
    if gamma < PROBABILITY_WEIGHTING_MIN_GAMMA {
        return Err(BodhError::InvalidParameter(format!(
            "gamma must be >= {PROBABILITY_WEIGHTING_MIN_GAMMA} for a monotone weighting function, got {gamma}"
        )));
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    if (p - 1.0).abs() < f64::EPSILON {
        return Ok(1.0);
    }
    let pg = math::powf(p, gamma);
    let qg = math::powf(1.0 - p, gamma);
    Ok(pg / math::powf(pg + qg, 1.0 / gamma))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prospect_theory_gain() {
        // Gain of 100 with alpha=0.88, lambda=2.25: v = 100^0.88.
        let v = prospect_theory_value(200.0, 100.0, 0.88, 0.88, 2.25).unwrap();
        let expected = 100.0_f64.powf(0.88);
        assert!((v - expected).abs() < 1e-6);
    }

    #[test]
    fn test_prospect_theory_loss() {
        // Loss of 100: v = -2.25 * 100^0.88.
        let v = prospect_theory_value(0.0, 100.0, 0.88, 0.88, 2.25).unwrap();
        let expected = -2.25 * 100.0_f64.powf(0.88);
        assert!((v - expected).abs() < 1e-6);
    }

    #[test]
    fn test_prospect_theory_reference_point() {
        // At reference point, value is 0.
        let v = prospect_theory_value(100.0, 100.0, 0.88, 0.88, 2.25).unwrap();
        assert!((v - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_prospect_theory_loss_aversion() {
        // Loss of X hurts more than gain of X feels good (lambda > 1).
        let gain = prospect_theory_value(200.0, 100.0, 0.88, 0.88, 2.25).unwrap();
        let loss = prospect_theory_value(0.0, 100.0, 0.88, 0.88, 2.25).unwrap();
        assert!(gain.abs() < loss.abs()); // loss hurts more
    }

    #[test]
    fn test_prospect_theory_concave_gains() {
        // For gains, value function should be concave (diminishing sensitivity).
        let v50 = prospect_theory_value(150.0, 100.0, 0.88, 0.88, 2.25).unwrap();
        let v100 = prospect_theory_value(200.0, 100.0, 0.88, 0.88, 2.25).unwrap();
        // v(100) should be less than 2 * v(50) if concave.
        assert!(v100 < 2.0 * v50);
    }

    #[test]
    fn test_expected_utility() {
        let outcomes = vec![(0.5, 100.0), (0.5, 0.0)];
        let eu = expected_utility(&outcomes).unwrap();
        assert!((eu - 50.0).abs() < 1e-10);
    }

    #[test]
    fn test_expected_utility_certain() {
        let outcomes = vec![(1.0, 42.0)];
        let eu = expected_utility(&outcomes).unwrap();
        assert!((eu - 42.0).abs() < 1e-10);
    }

    #[test]
    fn test_anchoring_bias_no_adjustment() {
        let est = anchoring_bias(50.0, 100.0, 0.0).unwrap();
        assert!((est - 50.0).abs() < 1e-10);
    }

    #[test]
    fn test_anchoring_bias_full_adjustment() {
        let est = anchoring_bias(50.0, 100.0, 1.0).unwrap();
        assert!((est - 100.0).abs() < 1e-10);
    }

    #[test]
    fn test_anchoring_bias_partial() {
        let est = anchoring_bias(50.0, 100.0, 0.5).unwrap();
        assert!((est - 75.0).abs() < 1e-10);
    }

    #[test]
    fn test_satisfice_found() {
        let options = vec![3.0, 5.0, 8.0, 2.0];
        assert_eq!(satisfice(&options, 5.0), Some(1));
    }

    #[test]
    fn test_satisfice_none() {
        let options = vec![1.0, 2.0, 3.0];
        assert_eq!(satisfice(&options, 10.0), None);
    }

    #[test]
    fn test_regret() {
        let r = regret(70.0, 100.0).unwrap();
        assert!((r - 30.0).abs() < 1e-10);
    }

    #[test]
    fn test_regret_no_regret() {
        let r = regret(100.0, 80.0).unwrap();
        assert!((r - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_probability_weighting_extremes() {
        let w0 = probability_weighting(0.0, 0.61).unwrap();
        let w1 = probability_weighting(1.0, 0.61).unwrap();
        assert!((w0 - 0.0).abs() < 1e-10);
        assert!((w1 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_probability_weighting_reference_value() {
        // TK92 eq. with the median gamma; values computed from the published
        // functional form (w(0.5) = 0.420639; fixed point near p = 0.3388).
        let cases = [
            (0.01, 0.61, 0.055266),
            (0.05, 0.61, 0.131626),
            (0.1, 0.61, 0.186303),
            (0.5, 0.61, 0.420639),
            (0.9, 0.61, 0.711716),
            (0.99, 0.61, 0.911584),
            (0.01, 0.69, 0.039672),
            (0.1, 0.69, 0.170145),
            (0.5, 0.69, 0.453988),
            (0.9, 0.69, 0.774903),
        ];
        for (p, g, expected) in cases {
            let w = probability_weighting(p, g).unwrap();
            assert!(
                (w - expected).abs() < 1e-6,
                "w({p}, {g}) = {w}, expected {expected}"
            );
        }
    }

    #[test]
    fn test_probability_weighting_monotone_at_min_gamma() {
        let mut prev = 0.0;
        for i in 1..=10_000 {
            let w = probability_weighting(f64::from(i) / 10_000.0, PROBABILITY_WEIGHTING_MIN_GAMMA)
                .unwrap();
            assert!(w >= prev, "non-monotone at p = {}", f64::from(i) / 10_000.0);
            prev = w;
        }
        // gamma = 0.25 is non-monotone near p = 0.0155 and is rejected.
        assert!(probability_weighting(0.5, 0.25).is_err());
    }

    #[test]
    fn test_prospect_theory_reference_values() {
        // v(+100) = 100^0.88, v(-100) = -2.25 * 100^0.88 (TK92 medians).
        let gain = prospect_theory_value(100.0, 0.0, TK92_ALPHA, TK92_ALPHA, TK92_LAMBDA).unwrap();
        let loss = prospect_theory_value(-100.0, 0.0, TK92_ALPHA, TK92_ALPHA, TK92_LAMBDA).unwrap();
        assert!((gain - 57.543_993).abs() < 1e-5);
        assert!((loss + 129.473_985).abs() < 1e-5);
    }

    #[test]
    fn test_prospect_theory_overflow_is_error() {
        assert!(prospect_theory_value(1e308, -1e308, 0.88, 0.88, 2.25).is_err());
    }

    #[test]
    fn test_expected_utility_rejects_invalid_probabilities() {
        assert!(expected_utility(&[(-1.0, 100.0), (3.0, 10.0)]).is_err());
        assert!(expected_utility(&[(0.7, 1.0), (0.7, 1.0)]).is_err());
        // A partial list (sum < 1) is allowed.
        assert!((expected_utility(&[(0.25, 8.0)]).unwrap() - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_expected_utility_extreme_utilities_stay_finite() {
        // With probabilities summing to <= 1, EU is bounded by max |utility|.
        assert!(expected_utility(&[(0.5, 1e308), (0.5, f64::MAX)]).is_ok());
        assert!(expected_utility(&[(1.0, f64::MAX), (0.0, 1.0)]).is_ok());
        assert!(expected_utility(&[(0.5, -f64::MAX), (0.5, -f64::MAX), (0.0, -f64::MAX)]).is_ok());
    }

    #[test]
    fn test_probability_weighting_overweights_small() {
        // Small probabilities should be overweighted: w(0.05) > 0.05.
        let w = probability_weighting(0.05, 0.61).unwrap();
        assert!(w > 0.05);
    }

    #[test]
    fn test_probability_weighting_underweights_moderate() {
        // Moderate-to-high probabilities should be underweighted: w(0.9) < 0.9.
        let w = probability_weighting(0.9, 0.61).unwrap();
        assert!(w < 0.9);
    }

    #[test]
    fn test_probability_weighting_invalid() {
        assert!(probability_weighting(-0.1, 0.61).is_err());
        assert!(probability_weighting(1.1, 0.61).is_err());
        assert!(probability_weighting(0.5, 0.0).is_err());
    }
}
