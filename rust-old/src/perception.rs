//! Perception — signal detection theory, Gestalt principles.

use crate::math;
use serde::{Deserialize, Serialize};

use crate::error::{BodhError, Result, validate_finite};

/// Signal detection theory parameters.
///
/// Fields are public, so a value built directly or deserialized bypasses the
/// `(0, 1)` check in [`SignalDetection::new`]; [`d_prime`] and [`criterion_c`]
/// always validate their inputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalDetection {
    /// Proportion of signal trials correctly identified (0-1).
    pub hit_rate: f64,
    /// Proportion of noise trials incorrectly identified as signal (0-1).
    pub false_alarm_rate: f64,
}

impl SignalDetection {
    /// Create a new signal detection measurement.
    ///
    /// # Errors
    ///
    /// Returns [`BodhError::InvalidParameter`] if rates are outside (0, 1).
    pub fn new(hit_rate: f64, false_alarm_rate: f64) -> Result<Self> {
        validate_finite(hit_rate, "hit_rate")?;
        validate_finite(false_alarm_rate, "false_alarm_rate")?;
        if hit_rate <= 0.0 || hit_rate >= 1.0 {
            return Err(BodhError::InvalidParameter(
                "hit_rate must be in (0, 1) exclusive for d' calculation".into(),
            ));
        }
        if false_alarm_rate <= 0.0 || false_alarm_rate >= 1.0 {
            return Err(BodhError::InvalidParameter(
                "false_alarm_rate must be in (0, 1) exclusive for d' calculation".into(),
            ));
        }
        Ok(Self {
            hit_rate,
            false_alarm_rate,
        })
    }
}

/// Compute d-prime (d'): sensitivity measure in signal detection theory.
///
/// `d' = z(hit_rate) - z(false_alarm_rate)`
///
/// where `z` is the inverse of the standard normal CDF (probit function).
///
/// d' = 0 means chance performance (cannot distinguish signal from noise).
/// d' > 0 means above-chance sensitivity.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if rates are outside (0, 1).
/// Rates of exactly 0 or 1 give infinite z; correct them first (e.g. the
/// log-linear correction `(hits + 0.5) / (signal_trials + 1)`, Hautus 1995).
#[inline]
#[must_use = "returns d-prime without side effects"]
pub fn d_prime(hit_rate: f64, false_alarm_rate: f64) -> Result<f64> {
    let sd = SignalDetection::new(hit_rate, false_alarm_rate)?;
    let z_hit = probit(sd.hit_rate);
    let z_fa = probit(sd.false_alarm_rate);
    Ok(z_hit - z_fa)
}

/// Response bias (criterion c) in signal detection theory.
///
/// `c = -0.5 * (z(hit_rate) + z(false_alarm_rate))`
///
/// c = 0: no bias. c > 0: conservative (say "no" more). c < 0: liberal.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if rates are outside (0, 1).
#[inline]
#[must_use = "returns the criterion without side effects"]
pub fn criterion_c(hit_rate: f64, false_alarm_rate: f64) -> Result<f64> {
    let sd = SignalDetection::new(hit_rate, false_alarm_rate)?;
    let z_hit = probit(sd.hit_rate);
    let z_fa = probit(sd.false_alarm_rate);
    Ok(-0.5 * (z_hit + z_fa))
}

/// Probit function: inverse standard normal CDF, `z = Φ⁻¹(p)`.
///
/// Wichura (1988), Algorithm AS241 (`PPND16`): relative error about 1e-16
/// over the whole open interval, using three rational approximations (a
/// central region and two tail regions in `r = sqrt(-ln(min(p, 1-p)))`).
/// Callers guarantee `p ∈ (0, 1)`.
#[inline]
#[allow(
    clippy::excessive_precision,
    reason = "AS241 coefficients are kept exactly as published"
)]
fn probit(p: f64) -> f64 {
    // Central region |p - 0.5| <= 0.425.
    const A: [f64; 8] = [
        2.509_080_928_730_122_672_7e3,
        3.343_057_558_358_812_810_5e4,
        6.726_577_092_700_870_085_3e4,
        4.592_195_393_154_987_145_7e4,
        1.373_169_376_550_946_112_5e4,
        1.971_590_950_306_551_442_7e3,
        1.331_416_678_917_843_774_5e2,
        3.387_132_872_796_366_608_0e0,
    ];
    const B: [f64; 8] = [
        5.226_495_278_852_854_561_0e3,
        2.872_908_573_572_194_267_4e4,
        3.930_789_580_009_271_061_0e4,
        2.121_379_430_158_659_586_7e4,
        5.394_196_021_424_751_107_7e3,
        6.871_870_074_920_579_083_0e2,
        4.231_333_070_160_091_125_2e1,
        1.0,
    ];
    // Intermediate tail, r <= 5.
    const C: [f64; 8] = [
        7.745_450_142_783_414_076_40e-4,
        2.272_384_498_926_918_458_33e-2,
        2.417_807_251_774_506_117_70e-1,
        1.270_458_252_452_368_382_58e0,
        3.647_848_324_763_204_605_04e0,
        5.769_497_221_460_691_405_50e0,
        4.630_337_846_156_545_295_90e0,
        1.423_437_110_749_683_577_34e0,
    ];
    const D: [f64; 8] = [
        1.050_750_071_644_416_843_24e-9,
        5.475_938_084_995_344_946_00e-4,
        1.519_866_656_361_645_719_66e-2,
        1.481_039_764_274_800_745_90e-1,
        6.897_673_349_851_000_045_50e-1,
        1.676_384_830_183_803_849_40e0,
        2.053_191_626_637_758_821_87e0,
        1.0,
    ];
    // Far tail, r > 5.
    const E: [f64; 8] = [
        2.010_334_399_292_288_132_65e-7,
        2.711_555_568_743_487_578_15e-5,
        1.242_660_947_388_078_438_60e-3,
        2.653_218_952_657_612_309_30e-2,
        2.965_605_718_285_048_912_30e-1,
        1.784_826_539_917_291_335_80e0,
        5.463_784_911_164_114_369_90e0,
        6.657_904_643_501_103_777_20e0,
    ];
    const F: [f64; 8] = [
        2.044_263_103_389_939_785_64e-15,
        1.421_511_758_316_445_888_70e-7,
        1.846_318_317_510_054_681_80e-5,
        7.868_691_311_456_132_591_00e-4,
        1.487_536_129_085_061_485_25e-2,
        1.369_298_809_227_358_053_10e-1,
        5.998_322_065_558_879_376_90e-1,
        1.0,
    ];

    /// Evaluate a polynomial given highest-degree-first coefficients.
    #[inline(always)]
    fn horner(coeffs: &[f64; 8], x: f64) -> f64 {
        coeffs.iter().fold(0.0, |acc, &c| acc * x + c)
    }

    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180_625 - q * q;
        return q * horner(&A, r) / horner(&B, r);
    }
    // For p >= 0.5, 1 - p is exact (Sterbenz), so the upper tail keeps full
    // precision.
    let tail = if q < 0.0 { p } else { 1.0 - p };
    let r = math::sqrt(-math::ln(tail));
    let x = if r <= 5.0 {
        let r = r - 1.6;
        horner(&C, r) / horner(&D, r)
    } else {
        let r = r - 5.0;
        horner(&E, r) / horner(&F, r)
    };
    if q < 0.0 { -x } else { x }
}

/// Gestalt grouping principles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GestaltPrinciple {
    /// Elements near each other are grouped together.
    Proximity,
    /// Similar elements are grouped together.
    Similarity,
    /// Incomplete figures are perceived as complete.
    Closure,
    /// Elements forming smooth lines are grouped.
    Continuity,
    /// Elements moving together are grouped.
    CommonFate,
    /// Elements in an enclosed region are grouped.
    CommonRegion,
    /// Connected elements are grouped.
    Connectedness,
}

impl GestaltPrinciple {
    /// Relative strength of the grouping principle.
    ///
    /// A heuristic ordering (Palmer & Rock's uniform connectedness and common
    /// region dominating classical cues); the literature establishes no
    /// universal numeric ranking, and relative strength depends on display
    /// parameters.
    #[inline]
    #[must_use]
    pub fn relative_strength(self) -> f64 {
        match self {
            Self::Connectedness => 1.0,
            Self::CommonRegion => 0.9,
            Self::CommonFate => 0.8,
            Self::Proximity => 0.7,
            Self::Similarity => 0.6,
            Self::Continuity => 0.5,
            Self::Closure => 0.4,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_d_prime_chance() {
        // When hit rate equals false alarm rate, d' should be ~0.
        let d = d_prime(0.5, 0.5).unwrap();
        assert!(d.abs() < 0.01);
    }

    #[test]
    fn test_d_prime_good_performance() {
        // High hit rate + low false alarm rate = positive d'.
        let d = d_prime(0.9, 0.1).unwrap();
        assert!(d > 2.0);
    }

    #[test]
    fn test_d_prime_known_reference() {
        // d'(0.75, 0.25) ≈ 1.349 (from standard normal z-tables:
        // z(0.75) ≈ 0.6745, z(0.25) ≈ -0.6745, d' ≈ 1.349).
        let d = d_prime(0.75, 0.25).unwrap();
        assert!((d - 1.348_979_500_392_163_4).abs() < 1e-14);
    }

    #[test]
    fn test_criterion_no_bias() {
        // Symmetric performance should have ~0 bias.
        let c = criterion_c(0.8, 0.2).unwrap();
        assert!(c.abs() < 0.1);
    }

    #[test]
    fn test_criterion_conservative() {
        // Low hit rate + low false alarm = conservative (c > 0).
        let c = criterion_c(0.3, 0.05).unwrap();
        assert!(c > 0.0);
        assert!((c - 1.084_627_069_829_756_8).abs() < 1e-14);
    }

    #[test]
    fn test_d_prime_invalid_rates() {
        assert!(d_prime(0.0, 0.5).is_err());
        assert!(d_prime(1.0, 0.5).is_err());
        assert!(d_prime(0.5, 0.0).is_err());
        assert!(d_prime(0.5, 1.0).is_err());
    }

    #[test]
    fn test_gestalt_principle_strength() {
        let conn = GestaltPrinciple::Connectedness;
        let closure = GestaltPrinciple::Closure;
        assert!(conn.relative_strength() > closure.relative_strength());
    }

    #[test]
    fn test_gestalt_serde_roundtrip() {
        for g in [
            GestaltPrinciple::Proximity,
            GestaltPrinciple::Similarity,
            GestaltPrinciple::Closure,
            GestaltPrinciple::Continuity,
            GestaltPrinciple::CommonFate,
            GestaltPrinciple::CommonRegion,
            GestaltPrinciple::Connectedness,
        ] {
            let json = serde_json::to_string(&g).unwrap();
            let back: GestaltPrinciple = serde_json::from_str(&json).unwrap();
            assert_eq!(g, back);
        }
    }

    #[test]
    fn test_probit_accuracy() {
        // Verify probit via d_prime: z(0.975) ≈ 1.96, z(0.5) = 0.
        // d'(0.975, 0.5) = z(0.975) - z(0.5) ≈ 1.96 - 0 = 1.96.
        let d = d_prime(0.975, 0.5).unwrap();
        assert!((d - 1.959_963_984_540_054).abs() < 1e-14); // AS241, ~1e-16 relative
    }

    #[test]
    fn test_d_prime_reference_90_10() {
        // d'(0.9, 0.1): z(0.9) ≈ 1.2816, z(0.1) ≈ -1.2816, d' ≈ 2.563.
        let d = d_prime(0.9, 0.1).unwrap();
        assert!((d - 2.563_103_131_089_201).abs() < 1e-14);
    }

    #[test]
    fn test_signal_detection_serde_roundtrip() {
        let sd = SignalDetection::new(0.8, 0.2).unwrap();
        let json = serde_json::to_string(&sd).unwrap();
        let back: SignalDetection = serde_json::from_str(&json).unwrap();
        assert_eq!(sd, back);
    }

    #[test]
    fn test_probit_extreme_tail_not_clamped() {
        // Regression: the old probit clamped p to [1e-10, 1 - 1e-10], so
        // z(1e-300) came out as -6.36 instead of -37.05.
        let d = d_prime(0.5, 1e-300).unwrap();
        assert!((d - 37.047_096_299_361_2).abs() < 1e-9);
    }

    #[test]
    fn test_probit_symmetry_and_monotonicity() {
        let mut prev = f64::NEG_INFINITY;
        for i in 1..1000 {
            let p = f64::from(i) / 1000.0;
            let z = probit(p);
            assert!(z > prev, "probit not increasing at {p}");
            assert!((z + probit(1.0 - p)).abs() < 1e-12, "asymmetric at {p}");
            prev = z;
        }
    }
}
