//! Bayesian inference — belief updating, base rate neglect, conservatism.
//!
//! Models for rational and biased probability updating based on evidence.

use crate::error::{BodhError, Result, finite_result, validate_finite};
use crate::math;
use alloc::format;

// ---------------------------------------------------------------------------
// Bayes' theorem
// ---------------------------------------------------------------------------

/// Bayesian posterior probability.
///
/// `P(H|E) = P(E|H) × P(H) / P(E)`
///
/// where `P(E) = P(E|H) × P(H) + P(E|¬H) × (1 − P(H))`.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if any probability is outside \[0, 1\],
/// or [`BodhError::ComputationError`] if `P(E)` is zero (impossible evidence).
#[inline]
#[must_use = "returns the posterior probability without side effects"]
pub fn bayes_posterior(prior: f64, likelihood: f64, likelihood_complement: f64) -> Result<f64> {
    validate_probability(prior, "prior")?;
    validate_probability(likelihood, "likelihood")?;
    validate_probability(likelihood_complement, "likelihood_complement")?;

    let p_evidence = likelihood * prior + likelihood_complement * (1.0 - prior);
    // Exactly zero only when both terms are zero. An absolute epsilon here
    // would reject valid rare evidence (likelihoods from densities, ~1e-18).
    if p_evidence <= 0.0 {
        return Err(BodhError::ComputationError(
            "P(E) is zero — impossible evidence".into(),
        ));
    }
    Ok((likelihood * prior) / p_evidence)
}

/// Likelihood ratio (Bayes factor).
///
/// `LR = P(E|H) / P(E|¬H)`
///
/// LR > 1 means evidence supports H, LR < 1 means evidence supports ¬H.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if probabilities are invalid or
/// `likelihood_complement` is zero.
#[inline]
#[must_use = "returns the likelihood ratio without side effects"]
pub fn likelihood_ratio(likelihood: f64, likelihood_complement: f64) -> Result<f64> {
    validate_probability(likelihood, "likelihood")?;
    if likelihood_complement <= 0.0
        || likelihood_complement > 1.0
        || !likelihood_complement.is_finite()
    {
        return Err(BodhError::InvalidParameter(
            "likelihood_complement must be in (0, 1]".into(),
        ));
    }
    Ok(likelihood / likelihood_complement)
}

/// Convert prior odds + likelihood ratio to posterior odds.
///
/// `posterior_odds = prior_odds × LR`
///
/// This is the odds form of Bayes' theorem.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if inputs are non-finite or negative,
/// or [`BodhError::ComputationError`] if the product overflows.
#[inline]
#[must_use = "returns posterior odds without side effects"]
pub fn posterior_odds(prior_odds: f64, lr: f64) -> Result<f64> {
    validate_finite(prior_odds, "prior_odds")?;
    validate_finite(lr, "lr")?;
    if prior_odds < 0.0 {
        return Err(BodhError::InvalidParameter(
            "prior_odds must be non-negative".into(),
        ));
    }
    if lr < 0.0 {
        return Err(BodhError::InvalidParameter(
            "likelihood_ratio must be non-negative".into(),
        ));
    }
    finite_result(prior_odds * lr, "posterior odds")
}

/// Convert odds to probability.
///
/// `P = odds / (1 + odds)`
///
/// `odds = +∞` maps to 1.0. Odds must be non-negative: negative or NaN odds
/// return NaN.
#[inline]
#[must_use]
pub fn odds_to_probability(odds: f64) -> f64 {
    if odds.is_nan() || odds < 0.0 {
        return f64::NAN;
    }
    if odds.is_infinite() {
        return 1.0;
    }
    odds / (1.0 + odds)
}

/// Convert probability to odds.
///
/// `odds = P / (1 − P)`
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if p is outside \[0, 1) or non-finite.
#[inline]
#[must_use = "returns odds without side effects"]
pub fn probability_to_odds(p: f64) -> Result<f64> {
    validate_finite(p, "p")?;
    if !(0.0..1.0).contains(&p) {
        return Err(BodhError::InvalidParameter(
            "probability must be in [0, 1)".into(),
        ));
    }
    Ok(p / (1.0 - p))
}

// ---------------------------------------------------------------------------
// Cognitive biases in Bayesian reasoning
// ---------------------------------------------------------------------------

/// Base rate neglect: how humans underweight prior probability.
///
/// Models the common bias where people rely too heavily on the
/// likelihood (diagnostic evidence) and ignore the prior (base rate).
///
/// `biased_posterior = bayes(prior_eff, likelihood, likelihood_comp)`
///
/// where `prior_eff = base_rate_weight × prior + (1 − base_rate_weight) × 0.5`
///
/// `base_rate_weight = 0.0` means complete base rate neglect (prior = 0.5).
/// `base_rate_weight = 1.0` means rational Bayesian.
///
/// This is a simple shrink-the-prior heuristic. The standard empirical model
/// (Grether, 1980; Benjamin, 2019) instead weights log prior odds and the log
/// likelihood ratio separately: `ln O_post = α·ln O_prior + β·ln LR`.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if probabilities are invalid or
/// `base_rate_weight` is outside \[0, 1\].
#[must_use = "returns the biased posterior without side effects"]
pub fn base_rate_neglect(
    prior: f64,
    likelihood: f64,
    likelihood_complement: f64,
    base_rate_weight: f64,
) -> Result<f64> {
    validate_probability(prior, "prior")?;
    validate_probability(likelihood, "likelihood")?;
    validate_probability(likelihood_complement, "likelihood_complement")?;
    validate_finite(base_rate_weight, "base_rate_weight")?;
    if !(0.0..=1.0).contains(&base_rate_weight) {
        return Err(BodhError::InvalidParameter(
            "base_rate_weight must be in [0, 1]".into(),
        ));
    }

    let effective_prior = base_rate_weight * prior + (1.0 - base_rate_weight) * 0.5;
    bayes_posterior(effective_prior, likelihood, likelihood_complement)
}

/// Conservative Bayesian updating (Edwards, 1968).
///
/// Humans tend to update beliefs less than Bayes' theorem prescribes.
/// Following Phillips & Edwards (1966), conservatism scales the update in
/// log-odds space (their "accuracy ratio"):
///
/// `ln O_post = ln O_prior + c × ln LR`, where `LR = P(E|H) / P(E|¬H)`
///
/// `c = 1.0` is fully rational, `c = 0.0` means no updating at all.
/// Edwards (1968) summarized subjects as needing "two to five observations
/// to do one observation's worth of work", i.e. `c ≈ 0.2–0.5`.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if probabilities or `c` are
/// invalid, or [`BodhError::ComputationError`] if the evidence is impossible
/// under the prior (or the update is undefined, e.g. certain prior with
/// infinitely disconfirming evidence).
#[must_use = "returns the conservatively updated belief without side effects"]
pub fn conservative_updating(
    prior: f64,
    likelihood: f64,
    likelihood_complement: f64,
    conservatism: f64,
) -> Result<f64> {
    validate_probability(prior, "prior")?;
    validate_probability(likelihood, "likelihood")?;
    validate_probability(likelihood_complement, "likelihood_complement")?;
    validate_finite(conservatism, "conservatism")?;
    if !(0.0..=1.0).contains(&conservatism) {
        return Err(BodhError::InvalidParameter(
            "conservatism must be in [0, 1]".into(),
        ));
    }
    let llr = log_likelihood_ratio(likelihood, likelihood_complement)?;
    if conservatism == 0.0 {
        return Ok(prior);
    }
    let log_odds = logit(prior) + conservatism * llr;
    if log_odds.is_nan() {
        return Err(BodhError::ComputationError(
            "update undefined: certain prior with contradicting certain evidence".into(),
        ));
    }
    Ok(logistic(log_odds))
}

/// Sequential Bayesian updating: update a belief through multiple
/// pieces of evidence.
///
/// Equivalent to applying Bayes' theorem iteratively, but in odds form
/// (`O_post = O_prior × Π LR_i`). Chaining probabilities directly saturates:
/// once the odds pass ~2^53 the belief rounds to exactly 1.0 and later
/// disconfirming evidence can no longer move it. Products of likelihood
/// ratios keep full relative precision; if the odds leave the normal `f64`
/// range (certain beliefs, conclusive evidence, or more than ~709 nats of
/// evidence) the update is redone in log-odds (`ln O_prior + Σ ln LR_i`).
///
/// Each evidence item is a `(likelihood, likelihood_complement)` pair.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if the prior or any likelihood is
/// outside \[0, 1\], or [`BodhError::ComputationError`] if `P(E)` becomes
/// zero at any step (impossible evidence).
#[must_use = "returns the final posterior without side effects"]
pub fn sequential_update(prior: f64, evidence: &[(f64, f64)]) -> Result<f64> {
    validate_probability(prior, "prior")?;
    if evidence.is_empty() {
        return Ok(prior);
    }
    // Fast path: multiply odds while every value stays a normal float. Any
    // invalid likelihood is reported here exactly as the log path would:
    // the log path can only fail earlier on a non-normal value, which makes
    // this loop bail out first.
    let mut odds = prior / (1.0 - prior);
    if odds.is_normal() {
        let mut in_range = true;
        for (i, &(lh, lh_comp)) in evidence.iter().enumerate() {
            validate_evidence(i, lh, lh_comp)?;
            let ratio = lh / lh_comp;
            odds *= ratio;
            if !(ratio.is_normal() && odds.is_normal()) {
                in_range = false;
                break;
            }
        }
        if in_range {
            return Ok(odds / (1.0 + odds));
        }
    }
    sequential_update_log_odds(prior, evidence)
}

/// [`sequential_update`] in log-odds, exact at ±∞ (certain beliefs).
fn sequential_update_log_odds(prior: f64, evidence: &[(f64, f64)]) -> Result<f64> {
    let mut log_odds = logit(prior);
    for (i, &(lh, lh_comp)) in evidence.iter().enumerate() {
        validate_evidence(i, lh, lh_comp)?;
        log_odds += log_likelihood_ratio(lh, lh_comp)
            .map_err(|e| BodhError::ComputationError(format!("at evidence[{i}]: {e}")))?;
        // +inf + -inf: certain belief contradicted by certain evidence, P(E) = 0.
        if log_odds.is_nan() {
            return Err(BodhError::ComputationError(format!(
                "at evidence[{i}]: P(E) is zero — impossible evidence"
            )));
        }
    }
    Ok(logistic(log_odds))
}

/// Validate one `(likelihood, likelihood_complement)` evidence pair.
#[inline]
fn validate_evidence(i: usize, lh: f64, lh_comp: f64) -> Result<()> {
    validate_probability(lh, "likelihood")
        .and_then(|()| validate_probability(lh_comp, "likelihood_complement"))
        .map_err(|e| BodhError::InvalidParameter(format!("at evidence[{i}]: {e}")))
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Log-odds `ln(p / (1 − p))`; ±∞ at p = 1 / p = 0.
///
/// One `ln` of the ratio: for `p ≥ 0.5`, `1 − p` is exact (Sterbenz), and the
/// quotient is correctly rounded, so nothing is lost against `ln p − ln(1−p)`.
#[inline]
fn logit(p: f64) -> f64 {
    math::ln(p / (1.0 - p))
}

/// Inverse of [`logit`]: `1 / (1 + e^(−x))`, exact at ±∞.
#[inline]
fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + math::exp(-x))
}

/// `ln(P(E|H) / P(E|¬H))`, ±∞ when one likelihood is zero.
#[inline]
fn log_likelihood_ratio(likelihood: f64, likelihood_complement: f64) -> Result<f64> {
    if likelihood == 0.0 && likelihood_complement == 0.0 {
        return Err(BodhError::ComputationError(
            "P(E) is zero — impossible evidence".into(),
        ));
    }
    let ratio = likelihood / likelihood_complement;
    if ratio.is_normal() {
        Ok(math::ln(ratio))
    } else {
        // Ratio over/underflowed or is 0/∞: difference of logs is exact there.
        Ok(math::ln(likelihood) - math::ln(likelihood_complement))
    }
}

/// Validate that a value is a valid probability in \[0, 1\].
#[inline]
fn validate_probability(p: f64, name: &str) -> Result<()> {
    validate_finite(p, name)?;
    if !(0.0..=1.0).contains(&p) {
        return Err(BodhError::InvalidParameter(format!(
            "{name} must be in [0, 1], got {p}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- Bayes' theorem --

    #[test]
    fn test_bayes_classic_medical() {
        // Classic: disease prevalence 1%, test sensitivity 99%, specificity 95%.
        // P(H|E) = 0.99 * 0.01 / (0.99*0.01 + 0.05*0.99) = 0.0099 / 0.0594 ≈ 0.167.
        let posterior = bayes_posterior(0.01, 0.99, 0.05).unwrap();
        assert!((posterior - 0.1667).abs() < 0.01);
    }

    #[test]
    fn test_bayes_certain_evidence() {
        // P(E|H) = 1.0, P(E|¬H) = 0.0 → posterior = 1.0 (if prior > 0).
        // But P(E|¬H) = 0 makes P(E) = prior, so posterior = 1.0.
        let posterior = bayes_posterior(0.5, 1.0, 0.0).unwrap();
        assert!((posterior - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_bayes_uninformative_evidence() {
        // P(E|H) = P(E|¬H) → posterior = prior.
        let posterior = bayes_posterior(0.3, 0.5, 0.5).unwrap();
        assert!((posterior - 0.3).abs() < 1e-10);
    }

    #[test]
    fn test_bayes_prior_zero() {
        // Prior = 0 → posterior = 0 regardless of evidence.
        let posterior = bayes_posterior(0.0, 0.99, 0.05).unwrap();
        assert!(posterior.abs() < 1e-10);
    }

    #[test]
    fn test_bayes_invalid() {
        assert!(bayes_posterior(-0.1, 0.5, 0.5).is_err());
        assert!(bayes_posterior(0.5, 1.5, 0.5).is_err());
    }

    // -- Likelihood ratio --

    #[test]
    fn test_likelihood_ratio_basic() {
        let lr = likelihood_ratio(0.9, 0.1).unwrap();
        assert!((lr - 9.0).abs() < 1e-10);
    }

    #[test]
    fn test_likelihood_ratio_neutral() {
        let lr = likelihood_ratio(0.5, 0.5).unwrap();
        assert!((lr - 1.0).abs() < 1e-10);
    }

    // -- Odds conversion --

    #[test]
    fn test_odds_probability_roundtrip() {
        let p = 0.75;
        let odds = probability_to_odds(p).unwrap();
        assert!((odds - 3.0).abs() < 1e-10);
        let back = odds_to_probability(odds);
        assert!((back - p).abs() < 1e-10);
    }

    #[test]
    fn test_odds_to_probability_zero() {
        assert!(odds_to_probability(0.0).abs() < 1e-10);
    }

    #[test]
    fn test_odds_to_probability_infinity() {
        assert!((odds_to_probability(f64::INFINITY) - 1.0).abs() < 1e-10);
    }

    // -- Posterior odds --

    #[test]
    fn test_posterior_odds_basic() {
        // Prior odds 1:1 (p=0.5), LR=9 → posterior odds = 9:1.
        let po = posterior_odds(1.0, 9.0).unwrap();
        assert!((po - 9.0).abs() < 1e-10);
        let p = odds_to_probability(po);
        assert!((p - 0.9).abs() < 1e-10);
    }

    // -- Base rate neglect --

    #[test]
    fn test_base_rate_neglect_full() {
        // Full neglect (weight=0) → treats prior as 0.5.
        let biased = base_rate_neglect(0.01, 0.99, 0.05, 0.0).unwrap();
        let rational = bayes_posterior(0.01, 0.99, 0.05).unwrap();
        assert!(biased > rational); // neglecting low base rate inflates posterior
    }

    #[test]
    fn test_base_rate_neglect_rational() {
        // Weight = 1.0 → same as rational Bayesian.
        let biased = base_rate_neglect(0.3, 0.8, 0.2, 1.0).unwrap();
        let rational = bayes_posterior(0.3, 0.8, 0.2).unwrap();
        assert!((biased - rational).abs() < 1e-10);
    }

    // -- Conservative updating --

    #[test]
    fn test_conservative_updating_full() {
        // c=1.0 → fully rational.
        let updated = conservative_updating(0.3, 0.9, 0.1, 1.0).unwrap();
        let rational = bayes_posterior(0.3, 0.9, 0.1).unwrap();
        assert!((updated - rational).abs() < 1e-10);
    }

    #[test]
    fn test_conservative_updating_none() {
        // c=0.0 → no update.
        let updated = conservative_updating(0.3, 0.9, 0.1, 0.0).unwrap();
        assert!((updated - 0.3).abs() < 1e-10);
    }

    #[test]
    fn test_conservative_updating_partial() {
        // Edwards/Phillips log-odds model: O_post = O_prior * LR^c.
        // prior 0.3 (odds 3/7), LR 9, c = 0.5 -> odds 9/7 -> P = 9/16.
        let updated = conservative_updating(0.3, 0.9, 0.1, 0.5).unwrap();
        assert!((updated - 0.5625).abs() < 1e-12);
        // prior 0.5, LR 9, c = 0.5 -> odds 3 -> P = 0.75 (linear-in-p gave 0.70).
        let updated = conservative_updating(0.5, 0.9, 0.1, 0.5).unwrap();
        assert!((updated - 0.75).abs() < 1e-12);
    }

    #[test]
    fn test_conservative_updating_edge_cases() {
        // Certain prior stays certain under finite evidence.
        assert_eq!(conservative_updating(1.0, 0.2, 0.8, 0.5).unwrap(), 1.0);
        // Certain prior contradicted by certain evidence is undefined.
        assert!(conservative_updating(1.0, 0.0, 0.5, 0.5).is_err());
        // c = 0 never updates, even on conclusive evidence.
        assert_eq!(conservative_updating(0.3, 1.0, 0.0, 0.0).unwrap(), 0.3);
        // Impossible evidence.
        assert!(conservative_updating(0.3, 0.0, 0.0, 0.5).is_err());
    }

    #[test]
    fn test_sequential_update_no_saturation() {
        // Regression: chaining probabilities rounded to exactly 1.0 and could
        // not recover. Equal confirming and disconfirming evidence must
        // return to the prior.
        for (lh, n) in [(0.6, 91), (0.8, 27), (0.9, 17), (0.99, 9), (0.9, 400)] {
            let mut evidence = alloc::vec![(lh, 1.0 - lh); n];
            evidence.extend(core::iter::repeat_n((1.0 - lh, lh), n));
            let posterior = sequential_update(0.5, &evidence).unwrap();
            assert!((posterior - 0.5).abs() < 1e-9, "lh {lh} x{n}: {posterior}");
        }
    }

    #[test]
    fn test_sequential_update_fast_and_log_paths_agree() {
        let evidence = [(0.9, 0.1), (0.3, 0.6), (0.75, 0.2), (0.05, 0.5)];
        for prior in [1e-12, 0.01, 0.3, 0.5, 0.97] {
            let fast = sequential_update(prior, &evidence).unwrap();
            let log = sequential_update_log_odds(prior, &evidence).unwrap();
            assert!((fast - log).abs() < 1e-14, "prior {prior}: {fast} vs {log}");
        }
    }

    #[test]
    fn test_sequential_update_matches_single_step_bayes() {
        let seq = sequential_update(0.01, &[(0.99, 0.05)]).unwrap();
        let direct = bayes_posterior(0.01, 0.99, 0.05).unwrap();
        assert!((seq - direct).abs() < 1e-15);
    }

    #[test]
    fn test_sequential_update_validates_prior() {
        assert!(matches!(
            sequential_update(1.5, &[]),
            Err(BodhError::InvalidParameter(_))
        ));
        assert!(sequential_update(f64::NAN, &[]).is_err());
        assert!(matches!(
            sequential_update(0.5, &[(1.2, 0.3)]),
            Err(BodhError::InvalidParameter(_))
        ));
    }

    #[test]
    fn test_sequential_update_impossible_evidence() {
        // Belief driven to 0 by conclusive evidence, then evidence only
        // possible under H: P(E) = 0, as with bayes_posterior.
        assert!(matches!(
            sequential_update(0.5, &[(0.0, 0.5), (0.5, 0.0)]),
            Err(BodhError::ComputationError(_))
        ));
        assert!(sequential_update(0.5, &[(0.0, 0.0)]).is_err());
        assert_eq!(sequential_update(0.5, &[(0.0, 0.5)]).unwrap(), 0.0);
        assert_eq!(sequential_update(0.5, &[(0.5, 0.0)]).unwrap(), 1.0);
    }

    #[test]
    fn test_log_likelihood_ratio_extreme_ratios() {
        // Ratio overflows f64 but the log is finite: ln(1 / 1e-310).
        let llr = log_likelihood_ratio(1.0, 1e-310).unwrap();
        assert!((llr - 310.0 * core::f64::consts::LN_10).abs() < 1e-9);
        assert_eq!(log_likelihood_ratio(0.0, 0.5).unwrap(), f64::NEG_INFINITY);
        assert_eq!(log_likelihood_ratio(0.5, 0.0).unwrap(), f64::INFINITY);
        assert!(log_likelihood_ratio(0.0, 0.0).is_err());
    }

    #[test]
    fn test_bayes_rare_evidence_accepted() {
        // Regression: an absolute epsilon on P(E) rejected tiny likelihoods.
        let p = bayes_posterior(0.3, 1e-18, 3e-18).unwrap();
        assert!((p - 0.125).abs() < 1e-12);
        let p = bayes_posterior(0.5, 2e-16, 1e-16).unwrap();
        assert!((p - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_bayes_medical_exact() {
        // 0.99 * 0.01 / (0.99 * 0.01 + 0.05 * 0.99) = 1/6 exactly.
        let p = bayes_posterior(0.01, 0.99, 0.05).unwrap();
        assert!((p - 1.0 / 6.0).abs() < 1e-15);
    }

    #[test]
    fn test_odds_conversions_invalid() {
        assert!(odds_to_probability(-1.0).is_nan());
        assert!(odds_to_probability(f64::NAN).is_nan());
        assert!(posterior_odds(1e300, 1e10).is_err());
    }

    // -- Sequential update --

    #[test]
    fn test_sequential_update_single() {
        let posterior = sequential_update(0.5, &[(0.9, 0.1)]).unwrap();
        let direct = bayes_posterior(0.5, 0.9, 0.1).unwrap();
        assert!((posterior - direct).abs() < 1e-10);
    }

    #[test]
    fn test_sequential_update_multiple() {
        // Two pieces of confirming evidence should increase belief.
        let posterior = sequential_update(0.5, &[(0.8, 0.2), (0.8, 0.2)]).unwrap();
        let single = sequential_update(0.5, &[(0.8, 0.2)]).unwrap();
        assert!(posterior > single);
    }

    #[test]
    fn test_sequential_update_empty() {
        // No evidence → posterior = prior.
        let posterior = sequential_update(0.7, &[]).unwrap();
        assert!((posterior - 0.7).abs() < 1e-10);
    }
}
