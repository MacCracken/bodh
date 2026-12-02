//! Social cognition — conformity, social influence, attribution, comparison.
//!
//! Models for social psychological phenomena: Asch conformity, Latané social
//! impact, Kelley's covariation attribution, and Festinger social comparison.

use crate::math;
use serde::{Deserialize, Serialize};

use crate::error::{
    BodhError, Result, finite_result, validate_finite, validate_non_negative, validate_positive,
};

// ---------------------------------------------------------------------------
// Asch Conformity
// ---------------------------------------------------------------------------

/// Conformity pressure as a function of group characteristics (Asch, 1956).
///
/// `P(conform) = max_conformity × (1 − e^(−k × n)) × unanimity`
///
/// where `n` is the number of group members expressing the majority view,
/// `k` controls how fast conformity saturates with group size,
/// `unanimity` is the fraction of the group that is unanimous (0–1),
/// and `max_conformity` is the ceiling (Asch found ≈ 0.37 for obvious tasks).
///
/// Asch (1956) found conformity reached its plateau by ~3–4 confederates.
/// To reproduce that plateau use `k ≈ 1` (95% of the ceiling at n = 3);
/// `k ≈ 0.3` reaches only 59% at n = 3. Two limits of this form: it rises
/// fastest at n = 1, while Asch's data are S-shaped (a single confederate
/// barely moves people), and the unanimity factor is linear, while breaking
/// unanimity has a disproportionate effect (one dissenting partner cut
/// conformity by roughly three quarters). Callers modelling a dissenter
/// should lower `unanimity` sharply rather than proportionally.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if inputs are invalid.
#[inline]
#[must_use = "returns the conformity probability without side effects"]
pub fn asch_conformity(
    group_size: usize,
    unanimity: f64,
    max_conformity: f64,
    k: f64,
) -> Result<f64> {
    validate_finite(unanimity, "unanimity")?;
    validate_finite(max_conformity, "max_conformity")?;
    validate_positive(k, "k")?;
    if !(0.0..=1.0).contains(&unanimity) {
        return Err(BodhError::InvalidParameter(
            "unanimity must be in [0, 1]".into(),
        ));
    }
    if !(0.0..=1.0).contains(&max_conformity) {
        return Err(BodhError::InvalidParameter(
            "max_conformity must be in [0, 1]".into(),
        ));
    }

    let size_effect = 1.0 - math::exp(-k * group_size as f64);
    Ok(max_conformity * size_effect * unanimity)
}

// ---------------------------------------------------------------------------
// Latané's Social Impact Theory
// ---------------------------------------------------------------------------

/// Social impact magnitude (Latané, 1981).
///
/// `I = s × f(N) = s × N^t`
///
/// where `s` is the strength of each source (status, authority), `N` is
/// the number of sources, and `t` is the power exponent (typically ≈ 0.5;
/// Latané's psychosocial law requires `0 < t < 1`, i.e. diminishing returns
/// with each additional source).
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if `source_strength` is negative
/// or non-finite, or `exponent` is outside `(0, 1]`.
#[inline]
#[must_use = "returns the social impact without side effects"]
pub fn social_impact(source_strength: f64, num_sources: usize, exponent: f64) -> Result<f64> {
    validate_non_negative(source_strength, "source_strength")?;
    validate_impact_exponent(exponent)?;
    if num_sources == 0 {
        return Ok(0.0);
    }
    finite_result(
        source_strength * math::powf(num_sources as f64, exponent),
        "social impact",
    )
}

/// Latané's exponent must satisfy `0 < t ≤ 1`.
#[inline]
fn validate_impact_exponent(exponent: f64) -> Result<()> {
    validate_positive(exponent, "exponent")?;
    if exponent > 1.0 {
        return Err(BodhError::InvalidParameter(alloc::format!(
            "exponent must be in (0, 1], got {exponent}"
        )));
    }
    Ok(())
}

/// Division of social impact among targets (Latané, 1981).
///
/// `I_per_target = total_impact / N_targets^t`
///
/// Impact is diffused when spread across multiple targets (bystander
/// effect). More targets → less impact per target.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if `total_impact` is negative or
/// non-finite, `exponent` is outside `(0, 1]`, or `num_targets` is zero.
#[inline]
#[must_use = "returns the per-target impact without side effects"]
pub fn social_impact_diffusion(
    total_impact: f64,
    num_targets: usize,
    exponent: f64,
) -> Result<f64> {
    validate_non_negative(total_impact, "total_impact")?;
    validate_impact_exponent(exponent)?;
    if num_targets == 0 {
        return Err(BodhError::InvalidParameter(
            "num_targets must be at least 1".into(),
        ));
    }
    Ok(total_impact / math::powf(num_targets as f64, exponent))
}

// ---------------------------------------------------------------------------
// Kelley's Covariation Model of Attribution
// ---------------------------------------------------------------------------

/// Information dimensions for Kelley's covariation model (1967).
///
/// Each dimension is rated on a \[0, 1\] scale where 1 = high.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CovariationInfo {
    /// Consensus: do other people respond the same way? (0 = low, 1 = high).
    pub consensus: f64,
    /// Distinctiveness: does the person respond this way to other stimuli? (0 = low/responds to many, 1 = high/only this stimulus).
    pub distinctiveness: f64,
    /// Consistency: does the person respond this way over time? (0 = low, 1 = high).
    pub consistency: f64,
}

/// Attribution type from Kelley's covariation model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum AttributionType {
    /// External attribution to the stimulus/entity (Kelley's term): the
    /// thing being responded to caused it.
    External,
    /// Internal/person attribution (the person's disposition caused it).
    Internal,
    /// Circumstantial attribution (particular circumstances caused it).
    Circumstantial,
}

/// Determine the attribution type from covariation information.
///
/// Kelley's (1967) covariation principle:
/// - **External**: high consensus, high distinctiveness, high consistency.
/// - **Internal**: low consensus, low distinctiveness, high consistency.
/// - **Circumstantial**: low consistency (regardless of other dimensions).
///
/// Uses a threshold-based classification (threshold = 0.5). Mixed patterns
/// that Kelley's scheme leaves ambiguous (e.g. high consensus with low
/// distinctiveness) fall through to Internal. NaN dimensions compare false
/// against the thresholds and give an unspecified classification.
#[inline]
#[must_use = "returns the attribution type without side effects"]
pub fn kelley_attribution(info: &CovariationInfo) -> AttributionType {
    if info.consistency < 0.5 {
        return AttributionType::Circumstantial;
    }
    if info.consensus >= 0.5 && info.distinctiveness >= 0.5 {
        AttributionType::External
    } else {
        AttributionType::Internal
    }
}

/// Fundamental attribution error: bias toward internal attributions.
///
/// Returns a modified covariation info where consensus and distinctiveness
/// are discounted by the bias factor (0–1). A bias of 1.0 means the
/// observer completely ignores consensus/distinctiveness information,
/// always attributing internally.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if bias is outside \[0, 1\].
#[inline]
#[must_use = "returns the biased covariation info without side effects"]
pub fn fundamental_attribution_error(info: &CovariationInfo, bias: f64) -> Result<CovariationInfo> {
    validate_finite(bias, "bias")?;
    if !(0.0..=1.0).contains(&bias) {
        return Err(BodhError::InvalidParameter("bias must be in [0, 1]".into()));
    }
    Ok(CovariationInfo {
        consensus: info.consensus * (1.0 - bias),
        distinctiveness: info.distinctiveness * (1.0 - bias),
        consistency: info.consistency,
    })
}

// ---------------------------------------------------------------------------
// Social Comparison (Festinger, 1954)
// ---------------------------------------------------------------------------

/// Direction of social comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ComparisonDirection {
    /// Comparing with someone better (self-improvement motivation).
    Upward,
    /// Comparing with a similar other (self-evaluation).
    Lateral,
    /// Comparing with someone worse (self-enhancement).
    Downward,
}

/// Self-evaluation shift from social comparison (Festinger, 1954).
///
/// `shift = direction_weight × (other_ability − self_ability)`
///
/// with weights −0.7 (upward), −0.3 (lateral), −0.6 (downward).
/// Positive shift = feeling better, negative = feeling worse.
/// Upward comparisons typically produce negative shifts (contrast effect),
/// downward comparisons produce positive shifts.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if inputs are non-finite or the
/// direction contradicts the abilities (Upward with a worse other, Downward
/// with a better other).
#[inline]
#[must_use = "returns the self-evaluation shift without side effects"]
pub fn social_comparison_shift(
    self_ability: f64,
    other_ability: f64,
    direction: ComparisonDirection,
) -> Result<f64> {
    validate_finite(self_ability, "self_ability")?;
    validate_finite(other_ability, "other_ability")?;

    let raw_diff = other_ability - self_ability;
    let consistent = match direction {
        ComparisonDirection::Upward => raw_diff >= 0.0,
        ComparisonDirection::Downward => raw_diff <= 0.0,
        ComparisonDirection::Lateral => true,
    };
    if !consistent {
        return Err(BodhError::InvalidParameter(alloc::format!(
            "{direction:?} comparison contradicts abilities (self {self_ability}, other {other_ability})"
        )));
    }

    let weight = match direction {
        ComparisonDirection::Upward => -0.7, // contrast: they're better → I feel worse
        ComparisonDirection::Lateral => -0.3, // mild evaluation effect
        ComparisonDirection::Downward => -0.6, // enhancement: they're worse → I feel better
    };

    finite_result(weight * raw_diff, "comparison shift")
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- Asch conformity --

    #[test]
    fn test_asch_conformity_increases_with_group() {
        let p3 = asch_conformity(3, 1.0, 0.37, 0.3).unwrap();
        let p1 = asch_conformity(1, 1.0, 0.37, 0.3).unwrap();
        assert!(p3 > p1);
    }

    #[test]
    fn test_asch_conformity_saturates() {
        let p5 = asch_conformity(5, 1.0, 0.37, 0.3).unwrap();
        let p20 = asch_conformity(20, 1.0, 0.37, 0.3).unwrap();
        // Difference should be small (saturation).
        assert!((p20 - p5).abs() < 0.1);
    }

    #[test]
    fn test_asch_conformity_broken_unanimity() {
        let unanimous = asch_conformity(5, 1.0, 0.37, 0.3).unwrap();
        let broken = asch_conformity(5, 0.5, 0.37, 0.3).unwrap();
        assert!(unanimous > broken);
    }

    #[test]
    fn test_asch_conformity_zero_group() {
        let p = asch_conformity(0, 1.0, 0.37, 0.3).unwrap();
        assert!(p.abs() < 1e-10);
    }

    #[test]
    fn test_asch_conformity_reference() {
        // Asch found ~37% conformity at peak. Our model with n=4, full
        // unanimity, max=0.37, k=0.3 should give close to 0.37.
        let p = asch_conformity(4, 1.0, 0.37, 0.3).unwrap();
        assert!(p > 0.2 && p < 0.37);
    }

    // -- Social impact --

    #[test]
    fn test_social_impact_basic() {
        // s=10, N=4, t=0.5: I = 10 * 4^0.5 = 10 * 2 = 20.
        let impact = social_impact(10.0, 4, 0.5).unwrap();
        assert!((impact - 20.0).abs() < 1e-10);
    }

    #[test]
    fn test_social_impact_zero_sources() {
        let impact = social_impact(10.0, 0, 0.5).unwrap();
        assert!(impact.abs() < 1e-10);
    }

    #[test]
    fn test_social_impact_diminishing() {
        // Adding 2 sources from a base of 1 gives more marginal gain
        // than adding 2 sources from a base of 8 (concavity of N^0.5).
        let i1 = social_impact(1.0, 1, 0.5).unwrap();
        let i3 = social_impact(1.0, 3, 0.5).unwrap();
        let i8 = social_impact(1.0, 8, 0.5).unwrap();
        let i10 = social_impact(1.0, 10, 0.5).unwrap();
        let gain_1_to_3 = i3 - i1;
        let gain_8_to_10 = i10 - i8;
        assert!(gain_1_to_3 > gain_8_to_10);
    }

    #[test]
    fn test_social_impact_diffusion() {
        let total = social_impact(10.0, 4, 0.5).unwrap();
        let per_1 = social_impact_diffusion(total, 1, 0.5).unwrap();
        let per_4 = social_impact_diffusion(total, 4, 0.5).unwrap();
        assert!(per_1 > per_4); // bystander effect
    }

    // -- Kelley attribution --

    #[test]
    fn test_kelley_external() {
        let info = CovariationInfo {
            consensus: 0.9,
            distinctiveness: 0.9,
            consistency: 0.9,
        };
        assert_eq!(kelley_attribution(&info), AttributionType::External);
    }

    #[test]
    fn test_kelley_internal() {
        let info = CovariationInfo {
            consensus: 0.1,
            distinctiveness: 0.1,
            consistency: 0.9,
        };
        assert_eq!(kelley_attribution(&info), AttributionType::Internal);
    }

    #[test]
    fn test_kelley_circumstantial() {
        let info = CovariationInfo {
            consensus: 0.9,
            distinctiveness: 0.9,
            consistency: 0.1,
        };
        assert_eq!(kelley_attribution(&info), AttributionType::Circumstantial);
    }

    #[test]
    fn test_fundamental_attribution_error_full_bias() {
        let info = CovariationInfo {
            consensus: 0.9,
            distinctiveness: 0.9,
            consistency: 0.9,
        };
        let biased = fundamental_attribution_error(&info, 1.0).unwrap();
        // Full bias → consensus and distinctiveness zeroed → internal.
        assert_eq!(kelley_attribution(&biased), AttributionType::Internal);
    }

    #[test]
    fn test_fundamental_attribution_error_no_bias() {
        let info = CovariationInfo {
            consensus: 0.9,
            distinctiveness: 0.9,
            consistency: 0.9,
        };
        let unbiased = fundamental_attribution_error(&info, 0.0).unwrap();
        assert!((unbiased.consensus - info.consensus).abs() < 1e-10);
    }

    // -- Social comparison --

    #[test]
    fn test_upward_comparison_negative_shift() {
        // Comparing with someone better → feel worse.
        let shift = social_comparison_shift(5.0, 8.0, ComparisonDirection::Upward).unwrap();
        assert!(shift < 0.0);
    }

    #[test]
    fn test_downward_comparison_positive_shift() {
        // Comparing with someone worse → feel better.
        let shift = social_comparison_shift(5.0, 3.0, ComparisonDirection::Downward).unwrap();
        assert!(shift > 0.0);
    }

    #[test]
    fn test_comparison_equal_ability() {
        let shift = social_comparison_shift(5.0, 5.0, ComparisonDirection::Lateral).unwrap();
        assert!(shift.abs() < 1e-10);
    }

    // -- Serde roundtrips --

    #[test]
    fn test_covariation_info_serde_roundtrip() {
        let info = CovariationInfo {
            consensus: 0.8,
            distinctiveness: 0.3,
            consistency: 0.9,
        };
        let json = serde_json::to_string(&info).unwrap();
        let back: CovariationInfo = serde_json::from_str(&json).unwrap();
        assert_eq!(info, back);
    }

    #[test]
    fn test_attribution_type_serde_roundtrip() {
        for a in [
            AttributionType::External,
            AttributionType::Internal,
            AttributionType::Circumstantial,
        ] {
            let json = serde_json::to_string(&a).unwrap();
            let back: AttributionType = serde_json::from_str(&json).unwrap();
            assert_eq!(a, back);
        }
    }

    #[test]
    fn test_comparison_direction_serde_roundtrip() {
        for d in [
            ComparisonDirection::Upward,
            ComparisonDirection::Lateral,
            ComparisonDirection::Downward,
        ] {
            let json = serde_json::to_string(&d).unwrap();
            let back: ComparisonDirection = serde_json::from_str(&json).unwrap();
            assert_eq!(d, back);
        }
    }

    #[test]
    fn test_social_comparison_rejects_contradictory_direction() {
        // Regression: self 5, other 3 labelled Upward returned +1.4.
        assert!(social_comparison_shift(5.0, 3.0, ComparisonDirection::Upward).is_err());
        assert!(social_comparison_shift(3.0, 5.0, ComparisonDirection::Downward).is_err());
        assert!(social_comparison_shift(5.0, 3.0, ComparisonDirection::Lateral).is_ok());
    }

    #[test]
    fn test_social_impact_reference_and_exponent_bounds() {
        // 20 / 4^0.5 = 10.
        assert!((social_impact_diffusion(20.0, 4, 0.5).unwrap() - 10.0).abs() < 1e-12);
        assert!(social_impact(1.0, 4, -2.0).is_err());
        assert!(social_impact(1.0, 4, 1.5).is_err());
        assert!(social_impact(-1.0, 4, 0.5).is_err());
        assert!(social_impact_diffusion(20.0, 4, 0.0).is_err());
    }

    #[test]
    fn test_kelley_mcarthur_circumstance_pattern() {
        // Low consensus, high distinctiveness, low consistency -> circumstance.
        let info = CovariationInfo {
            consensus: 0.1,
            distinctiveness: 0.9,
            consistency: 0.1,
        };
        assert_eq!(kelley_attribution(&info), AttributionType::Circumstantial);
    }
}
