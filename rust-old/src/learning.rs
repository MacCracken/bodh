//! Learning — memory, forgetting curves, spaced repetition, conditioning.

use crate::math;
use serde::{Deserialize, Serialize};

use crate::error::{
    BodhError, Result, finite_result, validate_finite, validate_non_negative, validate_positive,
    validate_unit,
};

/// Exponential forgetting curve: retention as a function of time.
///
/// `R = e^(-t / S)`
///
/// where `t` is time elapsed and `S` is memory stability: the 1/e time
/// constant, i.e. the time at which retention falls to ~36.8% (not the
/// 90%-retention "stability" used by SuperMemo/FSRS). At `t = 0`, `R = 1.0`.
///
/// This is the common exponential idealization of Ebbinghaus (1885); his own
/// savings data are better fit by a power or log function (Wixted &
/// Ebbesen, 1991).
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if time is negative or stability is non-positive.
#[inline]
#[must_use = "returns the retention value without side effects"]
pub fn ebbinghaus_forgetting(time: f64, stability: f64) -> Result<f64> {
    validate_non_negative(time, "time")?;
    validate_positive(stability, "stability")?;
    Ok(math::exp(-time / stability))
}

/// Ebbinghaus forgetting curve with initial strength.
///
/// `R = strength * e^(-t / S)`
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if parameters are invalid.
#[inline]
#[must_use = "returns the retention value without side effects"]
pub fn ebbinghaus_forgetting_full(strength: f64, time: f64, stability: f64) -> Result<f64> {
    validate_finite(strength, "strength")?;
    let retention = ebbinghaus_forgetting(time, stability)?;
    Ok(strength * retention)
}

/// Geometric spaced repetition interval.
///
/// `interval = ease^(repetition - 1)` days
///
/// where `repetition` is the review number (1-indexed), the first interval
/// is 1 day, and `ease` is the ease factor (typically 2.5 for a well-learned
/// item).
///
/// This is a geometric growth model commonly used in modern spaced
/// repetition systems. It is *not* the literal SM-2 algorithm (which
/// uses hardcoded first intervals of 1 and 6 days), but captures the
/// same exponentially-growing interval principle.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if ease is non-positive or
/// repetition is 0, and [`BodhError::ComputationError`] if the interval
/// overflows (e.g. ease 2.5 at repetition 776).
#[inline]
#[must_use = "returns the interval without side effects"]
pub fn spaced_repetition_interval(repetition: u32, ease: f64) -> Result<f64> {
    validate_positive(ease, "ease")?;
    if repetition == 0 {
        return Err(BodhError::InvalidParameter(
            "repetition must be at least 1".into(),
        ));
    }
    let base = 1.0; // 1 day base interval
    // `repetition >= 1`, so `repetition - 1` cannot underflow. Saturate instead
    // of `as i32`, which wraps above i32::MAX (negative exponent, or an
    // overflow panic in debug builds at exactly 2^31).
    let exponent = i32::try_from(repetition - 1).unwrap_or(i32::MAX);
    finite_result(base * math::powi(ease, exponent), "interval")
}

/// Learning curve: performance as a function of practice trials.
///
/// Power law of practice: `T = a * N^(-b)`
///
/// where `N` is trial number, `a` is initial performance time, and `b` is
/// the learning rate (typically 0.2-0.5).
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if trial is 0 or parameters are invalid.
#[inline]
#[must_use = "returns the performance time without side effects"]
pub fn power_law_of_practice(trial: u32, initial_time: f64, learning_rate: f64) -> Result<f64> {
    if trial == 0 {
        return Err(BodhError::InvalidParameter(
            "trial must be at least 1".into(),
        ));
    }
    validate_positive(initial_time, "initial_time")?;
    validate_positive(learning_rate, "learning_rate")?;
    Ok(initial_time * math::powf(trial as f64, -learning_rate))
}

/// Reinforcement schedule types from operant conditioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ReinforcementSchedule {
    /// Reinforcement after a fixed number of responses.
    FixedRatio,
    /// Reinforcement after a variable number of responses (average).
    VariableRatio,
    /// Reinforcement after a fixed time interval.
    FixedInterval,
    /// Reinforcement after a variable time interval (average).
    VariableInterval,
    /// Every response is reinforced.
    Continuous,
}

impl ReinforcementSchedule {
    /// Relative resistance to extinction (higher = more resistant).
    ///
    /// Variable schedules produce higher resistance to extinction than fixed.
    #[inline]
    #[must_use]
    pub fn extinction_resistance(self) -> f64 {
        match self {
            Self::Continuous => 0.2,
            Self::FixedRatio => 0.5,
            Self::FixedInterval => 0.4,
            Self::VariableRatio => 0.9,
            Self::VariableInterval => 0.8,
        }
    }
}

/// Classical conditioning strength (Rescorla & Wagner, 1972).
///
/// `delta_V_X = alpha_X * beta * (lambda - sum_V)`
///
/// - `alpha`: salience of the CS being updated, in `[0, 1]`
/// - `beta`: learning rate set by the US, in `[0, 1]`
/// - `lambda`: asymptote the US supports on this trial (typically 1.0 on
///   reinforced trials, 0.0 on non-reinforced / extinction trials)
/// - `total_v`: summed associative strength of **all** CSs present on the
///   trial, not just the one being updated. Passing only the target CS's own
///   strength drops the model's defining prediction, blocking (Kamin, 1969):
///   after A is trained to `lambda`, an added B gains nothing on AB trials.
///
/// # Errors
///
/// Returns [`BodhError::InvalidParameter`] if alpha or beta is outside
/// `[0, 1]`, or lambda or total_v is non-finite.
#[inline]
#[must_use = "returns the change in associative strength without side effects"]
pub fn rescorla_wagner(alpha: f64, beta: f64, lambda: f64, total_v: f64) -> Result<f64> {
    validate_unit(alpha, "alpha")?;
    validate_unit(beta, "beta")?;
    validate_finite(lambda, "lambda")?;
    validate_finite(total_v, "total_v")?;
    finite_result(alpha * beta * (lambda - total_v), "delta_v")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ebbinghaus_at_t0() {
        // At t=0, retention should be 1.0.
        let r = ebbinghaus_forgetting(0.0, 1.0).unwrap();
        assert!((r - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_ebbinghaus_decay() {
        // At t=stability, retention should be e^(-1) ≈ 0.368.
        let r = ebbinghaus_forgetting(1.0, 1.0).unwrap();
        assert!((r - (-1.0_f64).exp()).abs() < 1e-10);
    }

    #[test]
    fn test_ebbinghaus_full_with_strength() {
        let r = ebbinghaus_forgetting_full(0.8, 0.0, 1.0).unwrap();
        assert!((r - 0.8).abs() < 1e-10);
    }

    #[test]
    fn test_ebbinghaus_monotonic_decay() {
        let r1 = ebbinghaus_forgetting(1.0, 2.0).unwrap();
        let r2 = ebbinghaus_forgetting(2.0, 2.0).unwrap();
        let r3 = ebbinghaus_forgetting(5.0, 2.0).unwrap();
        assert!(r1 > r2);
        assert!(r2 > r3);
    }

    #[test]
    fn test_spaced_repetition_first() {
        let interval = spaced_repetition_interval(1, 2.5).unwrap();
        assert!((interval - 1.0).abs() < 1e-10); // base interval
    }

    #[test]
    fn test_spaced_repetition_grows() {
        let i1 = spaced_repetition_interval(1, 2.5).unwrap();
        let i2 = spaced_repetition_interval(2, 2.5).unwrap();
        let i3 = spaced_repetition_interval(3, 2.5).unwrap();
        assert!(i2 > i1);
        assert!(i3 > i2);
    }

    #[test]
    fn test_power_law_of_practice() {
        // First trial should be initial_time.
        let t = power_law_of_practice(1, 10.0, 0.3).unwrap();
        assert!((t - 10.0).abs() < 1e-10);
    }

    #[test]
    fn test_power_law_improvement() {
        let t1 = power_law_of_practice(1, 10.0, 0.3).unwrap();
        let t10 = power_law_of_practice(10, 10.0, 0.3).unwrap();
        assert!(t10 < t1); // faster with practice
    }

    #[test]
    fn test_reinforcement_schedule_extinction() {
        let vr = ReinforcementSchedule::VariableRatio;
        let cont = ReinforcementSchedule::Continuous;
        assert!(vr.extinction_resistance() > cont.extinction_resistance());
    }

    #[test]
    fn test_rescorla_wagner_acquisition() {
        // Starting from V=0, learning should be positive.
        let dv = rescorla_wagner(0.5, 0.5, 1.0, 0.0).unwrap();
        assert!((dv - 0.25).abs() < 1e-10);
    }

    #[test]
    fn test_rescorla_wagner_asymptote() {
        // At V=lambda, no further learning.
        let dv = rescorla_wagner(0.5, 0.5, 1.0, 1.0).unwrap();
        assert!((dv - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_reinforcement_schedule_serde_roundtrip() {
        for sched in [
            ReinforcementSchedule::FixedRatio,
            ReinforcementSchedule::VariableRatio,
            ReinforcementSchedule::FixedInterval,
            ReinforcementSchedule::VariableInterval,
            ReinforcementSchedule::Continuous,
        ] {
            let json = serde_json::to_string(&sched).unwrap();
            let back: ReinforcementSchedule = serde_json::from_str(&json).unwrap();
            assert_eq!(sched, back);
        }
    }

    #[test]
    fn test_rescorla_wagner_closed_form() {
        // Repeated reinforced trials: V_n = lambda * (1 - (1 - alpha*beta)^n).
        let mut v = 0.0;
        for _ in 0..5 {
            v += rescorla_wagner(0.5, 0.5, 1.0, v).unwrap();
        }
        assert!((v - 0.762_695_312_5).abs() < 1e-12);
    }

    #[test]
    fn test_rescorla_wagner_blocking() {
        // Kamin blocking: train A to asymptote, then AB compound trials.
        let mut v_a: f64 = 0.0;
        for _ in 0..60 {
            v_a += rescorla_wagner(0.5, 0.5, 1.0, v_a).unwrap();
        }
        let dv_b = rescorla_wagner(0.5, 0.5, 1.0, v_a + 0.0).unwrap();
        assert!(dv_b.abs() < 1e-6, "B should be blocked, got {dv_b}");
    }

    #[test]
    fn test_rescorla_wagner_extinction() {
        // Non-reinforced trial: lambda = 0 drives V down.
        let dv = rescorla_wagner(0.3, 1.0, 0.0, 0.8).unwrap();
        assert!((dv + 0.24).abs() < 1e-12);
    }

    #[test]
    fn test_rescorla_wagner_rejects_out_of_range_rates() {
        // alpha * beta >= 2 diverges; the documented range is [0, 1].
        assert!(rescorla_wagner(1.5, 1.5, 1.0, 0.0).is_err());
        assert!(rescorla_wagner(-0.1, 0.5, 1.0, 0.0).is_err());
    }

    #[test]
    fn test_power_law_of_practice_reference() {
        // T(10; a = 10, b = 0.3) = 10 * 10^-0.3.
        let t = power_law_of_practice(10, 10.0, 0.3).unwrap();
        assert!((t - 5.011_872_336).abs() < 1e-8);
    }

    #[test]
    fn test_spaced_repetition_huge_repetition_no_panic() {
        // Regression: `repetition as i32 - 1` overflowed at 2^31 (debug panic)
        // and wrapped negative above it (returned a tiny interval).
        for rep in [1u32 << 31, 3_000_000_000, u32::MAX, 776] {
            assert!(matches!(
                spaced_repetition_interval(rep, 2.5),
                Err(BodhError::ComputationError(_))
            ));
        }
        // ease = 1 stays finite for any repetition; ease < 1 decays to 0.
        assert_eq!(spaced_repetition_interval(u32::MAX, 1.0).unwrap(), 1.0);
        assert_eq!(spaced_repetition_interval(u32::MAX, 0.5).unwrap(), 0.0);
    }
}
