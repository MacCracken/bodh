//! Psychometrics — measurement of psychological constructs.
//!
//! Reliability, validity, Big Five measurement, Likert scales.

use crate::math;
use alloc::{format, vec, vec::Vec};
use serde::{Deserialize, Serialize};

use crate::error::{BodhError, Result};

/// An item response with score and confidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemResponse {
    /// Score for this item (e.g., 1-5 on Likert scale).
    pub score: f32,
    /// Confidence in the response (0.0-1.0).
    pub confidence: f32,
}

/// Big Five personality dimension being measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BigFiveDimension {
    /// Openness to experience.
    Openness,
    /// Conscientiousness.
    Conscientiousness,
    /// Extraversion.
    Extraversion,
    /// Agreeableness.
    Agreeableness,
    /// Neuroticism.
    Neuroticism,
}

/// Cronbach's alpha: internal consistency reliability.
///
/// `alpha = (k / (k-1)) * (1 - sum(var_i) / var_total)`
///
/// where `k` is the number of items, `var_i` is the variance of each item,
/// and `var_total` is the variance of total scores.
///
/// Alpha >= 0.7 is generally considered acceptable, >= 0.8 good.
///
/// # Errors
///
/// Returns [`BodhError::MeasurementError`] if fewer than 2 items or 2 respondents,
/// items have different lengths, any score is non-finite, or total variance is
/// zero.
#[must_use = "returns the reliability coefficient without side effects"]
pub fn cronbachs_alpha(items: &[Vec<f32>]) -> Result<f64> {
    let k = items.len();
    if k < 2 {
        return Err(BodhError::MeasurementError(
            "need at least 2 items for Cronbach's alpha".into(),
        ));
    }

    let n = items[0].len();
    if n < 2 {
        return Err(BodhError::MeasurementError(
            "need at least 2 respondents".into(),
        ));
    }

    validate_item_lengths(items, n)?;

    // Compute variance of each item
    let mut sum_item_var = 0.0_f64;
    for item in items {
        sum_item_var += variance_f32(item);
    }

    // Compute total scores for each respondent
    let mut totals = vec![0.0_f64; n];
    for item in items {
        for (j, &score) in item.iter().enumerate() {
            totals[j] += score as f64;
        }
    }

    validate_sums(&totals)?;
    let var_total = variance_f64(&totals);
    if is_zero_variance(var_total, &totals) {
        return Err(BodhError::MeasurementError(
            "total score variance is zero (no variability)".into(),
        ));
    }

    let k_f = k as f64;
    Ok((k_f / (k_f - 1.0)) * (1.0 - sum_item_var / var_total))
}

/// Split-half reliability: correlation between two halves of a test.
///
/// Items are split odd/even and the half-test correlation is stepped up
/// with the Spearman-Brown prophecy formula:
/// `r_full = 2 * r_half / (1 + r_half)`
///
/// Spearman-Brown assumes equal halves; with an odd item count the halves
/// differ by one item and the estimate is approximate. A strongly negative
/// half correlation (`r_half < -1/3`) steps up to a value below -1, which
/// signals a mis-keyed scale rather than a meaningful reliability.
///
/// # Errors
///
/// Returns [`BodhError::MeasurementError`] if fewer than 4 items or 2
/// respondents, items have different lengths, any score is non-finite,
/// either half has zero variance, or `r_half = -1`.
#[must_use = "returns the split-half reliability without side effects"]
pub fn split_half_reliability(items: &[Vec<f32>]) -> Result<f64> {
    if items.len() < 4 {
        return Err(BodhError::MeasurementError(
            "need at least 4 items for split-half reliability".into(),
        ));
    }

    let n = items[0].len();
    if n < 2 {
        return Err(BodhError::MeasurementError(
            "need at least 2 respondents".into(),
        ));
    }
    validate_item_lengths(items, n)?;

    // Split into odd/even items
    let mut half1 = vec![0.0_f64; n];
    let mut half2 = vec![0.0_f64; n];

    for (i, item) in items.iter().enumerate() {
        let target = if i % 2 == 0 { &mut half1 } else { &mut half2 };
        for (j, &score) in item.iter().enumerate() {
            target[j] += score as f64;
        }
    }

    validate_sums(&half1)?;
    validate_sums(&half2)?;
    let r_half = pearson_correlation_f64(&half1, &half2)
        .ok_or_else(|| BodhError::MeasurementError("a test half has zero variance".into()))?;

    // Spearman-Brown correction
    if 1.0 + r_half <= 0.0 {
        return Err(BodhError::MeasurementError(
            "negative perfect correlation".into(),
        ));
    }
    Ok(2.0 * r_half / (1.0 + r_half))
}

/// Likert scale midpoint.
#[inline]
#[must_use = "returns the midpoint without side effects"]
pub fn likert_midpoint(min: u32, max: u32) -> f64 {
    (min as f64 + max as f64) / 2.0
}

// ---------------------------------------------------------------------------
// Big Five Scoring & Norming
// ---------------------------------------------------------------------------

/// Big Five trait profile: scores on each dimension.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BigFiveProfile {
    /// Openness to experience (raw score).
    pub openness: f64,
    /// Conscientiousness (raw score).
    pub conscientiousness: f64,
    /// Extraversion (raw score).
    pub extraversion: f64,
    /// Agreeableness (raw score).
    pub agreeableness: f64,
    /// Neuroticism (raw score).
    pub neuroticism: f64,
}

/// Score a Big Five dimension from item responses.
///
/// Items can be positively or negatively keyed. For reverse-scored items,
/// pass the `max_score` (e.g., 5 for a 1–5 Likert scale) and the item
/// indices that are reverse-scored.
///
/// `score = mean(adjusted_items)`, reversing with `max_score + 1 − score`.
///
/// Reverse keying assumes the scale **starts at 1** (1–5, 1–7, ...). For a
/// 0-based scale (e.g. 0–4), pass `max_score − 1` so that `max + 1 − score`
/// still maps the top of the scale onto the bottom.
///
/// # Errors
///
/// Returns [`BodhError::MeasurementError`] if items are empty, any score or
/// `max_score` is non-finite, or a reverse-keyed index is out of range.
#[inline]
#[must_use = "returns the dimension score without side effects"]
pub fn score_dimension(items: &[f32], reverse_keyed: &[usize], max_score: f32) -> Result<f64> {
    if items.is_empty() {
        return Err(BodhError::MeasurementError(
            "need at least 1 item to score".into(),
        ));
    }
    if !max_score.is_finite() {
        return Err(BodhError::MeasurementError(format!(
            "max_score must be finite, got {max_score}"
        )));
    }
    if let Some(&bad) = reverse_keyed.iter().find(|&&i| i >= items.len()) {
        return Err(BodhError::MeasurementError(format!(
            "reverse_keyed index {bad} out of range for {} items",
            items.len()
        )));
    }
    validate_scores(items, "items")?;
    let mut total = 0.0_f64;
    for (i, &score) in items.iter().enumerate() {
        let adjusted = if reverse_keyed.contains(&i) {
            (max_score + 1.0 - score) as f64
        } else {
            score as f64
        };
        total += adjusted;
    }
    Ok(total / items.len() as f64)
}

/// Convert a raw score to a T-score using population norms.
///
/// `T = 50 + 10 × (raw − mean) / std_dev`
///
/// T-scores have mean 50 and SD 10 in the norming population.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if `std_dev` is non-positive.
#[inline]
#[must_use = "returns the T-score without side effects"]
pub fn raw_to_t_score(raw: f64, norm_mean: f64, norm_std: f64) -> Result<f64> {
    crate::error::validate_finite(raw, "raw")?;
    crate::error::validate_finite(norm_mean, "norm_mean")?;
    crate::error::validate_positive(norm_std, "norm_std")?;
    Ok(50.0 + 10.0 * (raw - norm_mean) / norm_std)
}

/// Euclidean distance between two Big Five profiles.
///
/// Useful for measuring personality similarity between individuals
/// or between an individual and a prototype.
#[inline]
#[must_use]
pub fn profile_distance(a: &BigFiveProfile, b: &BigFiveProfile) -> f64 {
    let d_o = a.openness - b.openness;
    let d_c = a.conscientiousness - b.conscientiousness;
    let d_e = a.extraversion - b.extraversion;
    let d_a = a.agreeableness - b.agreeableness;
    let d_n = a.neuroticism - b.neuroticism;
    math::sqrt(d_o * d_o + d_c * d_c + d_e * d_e + d_a * d_a + d_n * d_n)
}

/// Cosine similarity between two Big Five profiles (raw score vectors).
///
/// Returns a value in \[-1, 1\]; 1 means the profiles are proportional.
/// This is **not** a profile-shape correlation: cosine of raw scores is
/// sensitive to elevation (mean level), and for all-positive scores (e.g.
/// 1–5 Likert means) it can never be negative, so a reversed profile still
/// scores well above 0 (`(1,2,3,4,5)` vs `(5,4,3,2,1)` → 0.636). Returns 0.0
/// if either profile is all zeros.
#[inline]
#[must_use]
pub fn profile_similarity(a: &BigFiveProfile, b: &BigFiveProfile) -> f64 {
    let a_vec = [
        a.openness,
        a.conscientiousness,
        a.extraversion,
        a.agreeableness,
        a.neuroticism,
    ];
    let b_vec = [
        b.openness,
        b.conscientiousness,
        b.extraversion,
        b.agreeableness,
        b.neuroticism,
    ];

    let dot: f64 = a_vec.iter().zip(&b_vec).map(|(x, y)| x * y).sum();
    let mag_a: f64 = math::sqrt(a_vec.iter().map(|x| x * x).sum::<f64>());
    let mag_b: f64 = math::sqrt(b_vec.iter().map(|x| x * x).sum::<f64>());

    if mag_a < 1e-15 || mag_b < 1e-15 {
        return 0.0;
    }
    dot / (mag_a * mag_b)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Check that every score is finite.
fn validate_scores(scores: &[f32], name: &str) -> Result<()> {
    match scores.iter().position(|s| !s.is_finite()) {
        Some(i) => Err(BodhError::MeasurementError(format!(
            "{name}[{i}] must be finite, got {}",
            scores[i]
        ))),
        None => Ok(()),
    }
}

/// Check that every item has `n` responses.
fn validate_item_lengths(items: &[Vec<f32>], n: usize) -> Result<()> {
    if items.iter().any(|item| item.len() != n) {
        return Err(BodhError::MeasurementError(
            "all items must have the same number of responses".into(),
        ));
    }
    Ok(())
}

/// Check per-respondent sums for non-finite scores.
///
/// A NaN or ±∞ score always makes its respondent's sum non-finite (f32
/// scores cannot overflow an f64 sum), so checking the `n` sums replaces a
/// scan of all `n × k` scores.
fn validate_sums(sums: &[f64]) -> Result<()> {
    match sums.iter().position(|s| !s.is_finite()) {
        Some(j) => Err(BodhError::MeasurementError(format!(
            "scores must be finite (respondent {j} has a non-finite score)"
        ))),
        None => Ok(()),
    }
}

/// Zero variance, allowing for the rounding error of the mean.
///
/// Constant data can still give a tiny positive variance because the mean is
/// rounded (`dx ~ ε·|x|`); an absolute `var < ε` test would instead reject
/// legitimate data measured in small units.
fn is_zero_variance(var: f64, data: &[f64]) -> bool {
    let scale = data.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let tol = 4.0 * f64::EPSILON * scale;
    var <= tol * tol
}

fn variance_f32(data: &[f32]) -> f64 {
    let n = data.len() as f64;
    if n < 2.0 {
        return 0.0;
    }
    let mean = data.iter().map(|&x| x as f64).sum::<f64>() / n;
    let ss: f64 = data.iter().map(|&x| math::powi(x as f64 - mean, 2)).sum();
    ss / (n - 1.0) // sample variance
}

fn variance_f64(data: &[f64]) -> f64 {
    let n = data.len() as f64;
    if n < 2.0 {
        return 0.0;
    }
    let mean = data.iter().sum::<f64>() / n;
    let ss: f64 = data.iter().map(|x| math::powi(x - mean, 2)).sum();
    ss / (n - 1.0)
}

/// Pearson correlation; `None` if fewer than 2 points or either series has
/// zero variance (the correlation is undefined).
fn pearson_correlation_f64(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len() as f64;
    if n < 2.0 {
        return None;
    }
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;

    let mut cov = 0.0;
    let mut var_x = 0.0;
    let mut var_y = 0.0;

    for (&xi, &yi) in x.iter().zip(y) {
        let dx = xi - mean_x;
        let dy = yi - mean_y;
        cov += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }

    if is_zero_variance(var_x, x) || is_zero_variance(var_y, y) {
        return None;
    }
    Some(cov / math::sqrt(var_x * var_y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cronbachs_alpha_high_reliability() {
        // Items that correlate highly should produce high alpha.
        let items = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![1.1, 2.1, 3.1, 4.1, 5.1],
            vec![0.9, 1.9, 2.9, 3.9, 4.9],
        ];
        let alpha = cronbachs_alpha(&items).unwrap();
        assert!(alpha > 0.95);
    }

    #[test]
    fn test_cronbachs_alpha_low_reliability() {
        // Uncorrelated items should produce low alpha.
        let items = vec![
            vec![5.0, 1.0, 3.0, 2.0, 4.0],
            vec![1.0, 5.0, 2.0, 4.0, 3.0],
            vec![3.0, 2.0, 5.0, 1.0, 4.0],
        ];
        let alpha = cronbachs_alpha(&items).unwrap();
        assert!(alpha < 0.5);
    }

    #[test]
    fn test_cronbachs_alpha_zero_variance() {
        // All identical scores → zero total variance → error.
        let items = vec![vec![3.0, 3.0, 3.0], vec![3.0, 3.0, 3.0]];
        assert!(cronbachs_alpha(&items).is_err());
    }

    #[test]
    fn test_cronbachs_alpha_too_few_items() {
        let items = vec![vec![1.0, 2.0, 3.0]];
        assert!(cronbachs_alpha(&items).is_err());
    }

    #[test]
    fn test_split_half_reliability() {
        let items = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![1.1, 2.1, 3.1, 4.1, 5.1],
            vec![0.9, 1.9, 2.9, 3.9, 4.9],
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
        ];
        let r = split_half_reliability(&items).unwrap();
        assert!(r > 0.9);
    }

    #[test]
    fn test_likert_midpoint() {
        assert!((likert_midpoint(1, 5) - 3.0).abs() < 1e-10);
        assert!((likert_midpoint(1, 7) - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_big_five_serde_roundtrip() {
        for dim in [
            BigFiveDimension::Openness,
            BigFiveDimension::Conscientiousness,
            BigFiveDimension::Extraversion,
            BigFiveDimension::Agreeableness,
            BigFiveDimension::Neuroticism,
        ] {
            let json = serde_json::to_string(&dim).unwrap();
            let back: BigFiveDimension = serde_json::from_str(&json).unwrap();
            assert_eq!(dim, back);
        }
    }

    // -- Big Five scoring --

    #[test]
    fn test_score_dimension_basic() {
        let items = vec![3.0, 4.0, 5.0, 4.0];
        let score = score_dimension(&items, &[], 5.0).unwrap();
        assert!((score - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_score_dimension_reverse() {
        // Item 1 is reverse-keyed on a 1-5 scale: 2 → 5+1-2 = 4
        let items = vec![3.0, 2.0, 4.0];
        let score = score_dimension(&items, &[1], 5.0).unwrap();
        // (3 + 4 + 4) / 3 ≈ 3.667
        assert!((score - 11.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_score_dimension_empty() {
        assert!(score_dimension(&[], &[], 5.0).is_err());
    }

    #[test]
    fn test_t_score_at_mean() {
        let t = raw_to_t_score(3.0, 3.0, 1.0).unwrap();
        assert!((t - 50.0).abs() < 1e-10);
    }

    #[test]
    fn test_t_score_one_sd_above() {
        let t = raw_to_t_score(4.0, 3.0, 1.0).unwrap();
        assert!((t - 60.0).abs() < 1e-10);
    }

    #[test]
    fn test_profile_distance_same() {
        let p = BigFiveProfile {
            openness: 3.5,
            conscientiousness: 4.0,
            extraversion: 2.5,
            agreeableness: 3.8,
            neuroticism: 2.0,
        };
        assert!(profile_distance(&p, &p) < 1e-10);
    }

    #[test]
    fn test_profile_distance_different() {
        let a = BigFiveProfile {
            openness: 1.0,
            conscientiousness: 1.0,
            extraversion: 1.0,
            agreeableness: 1.0,
            neuroticism: 1.0,
        };
        let b = BigFiveProfile {
            openness: 5.0,
            conscientiousness: 5.0,
            extraversion: 5.0,
            agreeableness: 5.0,
            neuroticism: 5.0,
        };
        let d = profile_distance(&a, &b);
        // sqrt(5 × 16) = sqrt(80) ≈ 8.944
        assert!((d - 80.0_f64.sqrt()).abs() < 1e-10);
    }

    #[test]
    fn test_profile_similarity_identical() {
        let p = BigFiveProfile {
            openness: 3.0,
            conscientiousness: 4.0,
            extraversion: 2.0,
            agreeableness: 5.0,
            neuroticism: 1.0,
        };
        assert!((profile_similarity(&p, &p) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_big_five_profile_serde_roundtrip() {
        let p = BigFiveProfile {
            openness: 3.5,
            conscientiousness: 4.0,
            extraversion: 2.5,
            agreeableness: 3.8,
            neuroticism: 2.0,
        };
        let json = serde_json::to_string(&p).unwrap();
        let back: BigFiveProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(p, back);
    }

    #[test]
    fn test_item_response_serde_roundtrip() {
        let ir = ItemResponse {
            score: 4.0,
            confidence: 0.8,
        };
        let json = serde_json::to_string(&ir).unwrap();
        let back: ItemResponse = serde_json::from_str(&json).unwrap();
        assert_eq!(ir, back);
    }

    fn reference_items() -> Vec<Vec<f32>> {
        vec![
            vec![2.0, 3.0, 3.0, 4.0, 5.0],
            vec![1.0, 3.0, 2.0, 4.0, 4.0],
            vec![2.0, 2.0, 3.0, 5.0, 4.0],
        ]
    }

    #[test]
    fn test_cronbachs_alpha_exact_reference() {
        // Exact rational result for this data set: alpha = 38/41.
        let alpha = cronbachs_alpha(&reference_items()).unwrap();
        assert!((alpha - 38.0 / 41.0).abs() < 1e-12);
    }

    #[test]
    fn test_split_half_exact_reference() {
        // Odd/even halves r = 0.951662; Spearman-Brown -> 0.9752323407.
        let mut items = reference_items();
        items.push(vec![1.0, 2.0, 4.0, 4.0, 5.0]);
        let r = split_half_reliability(&items).unwrap();
        assert!((r - 0.975_232_340_669_586_5).abs() < 1e-12);
    }

    #[test]
    fn test_reliability_rejects_non_finite_scores() {
        // Regression: NaN slipped past `var < EPSILON` and returned Ok(NaN).
        let mut items = reference_items();
        items[1][2] = f32::NAN;
        assert!(matches!(
            cronbachs_alpha(&items),
            Err(BodhError::MeasurementError(_))
        ));
        items.push(vec![1.0, 2.0, 4.0, 4.0, 5.0]);
        assert!(split_half_reliability(&items).is_err());
        assert!(score_dimension(&[1.0, f32::INFINITY], &[], 5.0).is_err());
        assert!(score_dimension(&[1.0, 2.0], &[], f32::NAN).is_err());
    }

    #[test]
    fn test_split_half_degenerate_data_is_error() {
        // Regression: 0 or 1 respondents, or a constant half, returned Ok(0.0).
        let empty: Vec<Vec<f32>> = vec![vec![]; 4];
        assert!(split_half_reliability(&empty).is_err());
        let one: Vec<Vec<f32>> = vec![vec![3.0]; 4];
        assert!(split_half_reliability(&one).is_err());
        let constant_half = vec![
            vec![1.0, 2.0, 3.0],
            vec![2.0, 2.0, 2.0],
            vec![2.0, 3.0, 4.0],
            vec![3.0, 3.0, 3.0],
        ];
        assert!(split_half_reliability(&constant_half).is_err());
    }

    #[test]
    fn test_cronbachs_alpha_small_units() {
        // Regression: an absolute `var_total < EPSILON` rejected data in
        // small units. Scaling every score must not change alpha.
        let scaled: Vec<Vec<f32>> = reference_items()
            .iter()
            .map(|item| item.iter().map(|x| x * 1e-9).collect())
            .collect();
        let alpha = cronbachs_alpha(&scaled).unwrap();
        assert!((alpha - 38.0 / 41.0).abs() < 1e-6);
    }

    #[test]
    fn test_score_dimension_reverse_index_out_of_range() {
        assert!(score_dimension(&[1.0, 2.0], &[7], 5.0).is_err());
    }

    #[test]
    fn test_score_dimension_zero_based_scale() {
        // 0-4 scale: pass max_score - 1 = 3, so reversed 0 -> 4 and 4 -> 0.
        let s = score_dimension(&[0.0, 4.0], &[0, 1], 3.0).unwrap();
        assert!((s - 2.0).abs() < 1e-12);
        let reversed_zero = score_dimension(&[0.0], &[0], 3.0).unwrap();
        assert!((reversed_zero - 4.0).abs() < 1e-12);
    }

    #[test]
    fn test_profile_similarity_is_elevation_sensitive_cosine() {
        let p = |v: [f64; 5]| BigFiveProfile {
            openness: v[0],
            conscientiousness: v[1],
            extraversion: v[2],
            agreeableness: v[3],
            neuroticism: v[4],
        };
        let up = p([1.0, 2.0, 3.0, 4.0, 5.0]);
        let down = p([5.0, 4.0, 3.0, 2.0, 1.0]);
        // Reversed positive profile: 35 / 55 = 0.636, not -1.
        assert!((profile_similarity(&up, &down) - 35.0 / 55.0).abs() < 1e-12);
    }
}
