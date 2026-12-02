//! Error types for the bodh psychology engine.

use alloc::{format, string::String};
use serde::{Deserialize, Serialize};

/// Errors that can occur in bodh operations.
#[derive(Debug, Clone, Serialize, Deserialize, thiserror::Error)]
#[non_exhaustive]
pub enum BodhError {
    /// A parameter was invalid (e.g., negative where positive required).
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    /// A model computation failed.
    #[error("model failed: {0}")]
    ModelFailed(String),

    /// A measurement or observation was invalid.
    #[error("measurement error: {0}")]
    MeasurementError(String),

    /// A general computation error.
    #[error("computation error: {0}")]
    ComputationError(String),
}

/// Result type alias for bodh operations.
pub type Result<T> = core::result::Result<T, BodhError>;

/// Build an [`BodhError::InvalidParameter`] for a failed check.
///
/// Kept out of line and marked cold so the `format!` machinery does not
/// bloat (or block inlining of) the hot validation paths.
#[cold]
#[inline(never)]
fn invalid(name: &str, requirement: &str, value: f64) -> BodhError {
    BodhError::InvalidParameter(format!("{name} must be {requirement}, got {value}"))
}

/// Validate that a value is finite and non-NaN.
#[inline]
pub(crate) fn validate_finite(value: f64, name: &str) -> Result<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(invalid(name, "finite", value))
    }
}

/// Validate that a value is positive (> 0).
#[inline]
pub(crate) fn validate_positive(value: f64, name: &str) -> Result<()> {
    validate_finite(value, name)?;
    if value > 0.0 {
        Ok(())
    } else {
        Err(invalid(name, "positive", value))
    }
}

/// Validate that a value is non-negative (>= 0).
#[inline]
pub(crate) fn validate_non_negative(value: f64, name: &str) -> Result<()> {
    validate_finite(value, name)?;
    if value >= 0.0 {
        Ok(())
    } else {
        Err(invalid(name, "non-negative", value))
    }
}

/// Validate that a value lies in the closed unit interval `[0, 1]`.
#[inline]
pub(crate) fn validate_unit(value: f64, name: &str) -> Result<()> {
    validate_finite(value, name)?;
    if (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(invalid(name, "in [0, 1]", value))
    }
}

/// Build the [`BodhError::ComputationError`] for a non-finite result (cold path).
#[cold]
#[inline(never)]
fn not_finite(name: &str, value: f64) -> BodhError {
    BodhError::ComputationError(format!("{name} is not finite (overflow), got {value}"))
}

/// Check that a computed result is finite.
///
/// Finite inputs can still overflow (e.g. `exp(800.0)` or `1e308 * 10.0`);
/// that is reported as [`BodhError::ComputationError`] rather than returned
/// as `Ok(±inf)` or `Ok(NaN)`.
#[inline]
pub(crate) fn finite_result(value: f64, name: &str) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(not_finite(name, value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validation_messages() {
        let msg = |r: Result<()>| match r {
            Err(BodhError::InvalidParameter(m)) => m,
            other => panic!("expected InvalidParameter, got {other:?}"),
        };
        assert_eq!(
            msg(validate_finite(f64::NAN, "x")),
            "x must be finite, got NaN"
        );
        assert_eq!(
            msg(validate_positive(0.0, "x")),
            "x must be positive, got 0"
        );
        assert_eq!(
            msg(validate_non_negative(-1.0, "x")),
            "x must be non-negative, got -1"
        );
        assert_eq!(msg(validate_unit(2.0, "x")), "x must be in [0, 1], got 2");
    }

    #[test]
    fn test_validate_unit() {
        assert!(validate_unit(0.0, "x").is_ok());
        assert!(validate_unit(1.0, "x").is_ok());
        assert!(validate_unit(-0.01, "x").is_err());
        assert!(validate_unit(1.01, "x").is_err());
        assert!(validate_unit(f64::NAN, "x").is_err());
    }

    #[test]
    fn test_finite_result() {
        assert_eq!(finite_result(2.5, "x").unwrap(), 2.5);
        assert!(matches!(
            finite_result(f64::INFINITY, "x"),
            Err(BodhError::ComputationError(_))
        ));
        assert!(finite_result(f64::NAN, "x").is_err());
    }

    #[test]
    fn test_error_display() {
        let err = BodhError::InvalidParameter("test".into());
        assert_eq!(err.to_string(), "invalid parameter: test");
    }

    #[test]
    fn test_error_serde_roundtrip() {
        let err = BodhError::ComputationError("overflow".into());
        let json = serde_json::to_string(&err).unwrap();
        let back: BodhError = serde_json::from_str(&json).unwrap();
        assert_eq!(err.to_string(), back.to_string());
    }

    #[test]
    fn test_validate_finite() {
        assert!(validate_finite(1.0, "x").is_ok());
        assert!(validate_finite(f64::NAN, "x").is_err());
        assert!(validate_finite(f64::INFINITY, "x").is_err());
    }

    #[test]
    fn test_validate_positive() {
        assert!(validate_positive(1.0, "x").is_ok());
        assert!(validate_positive(0.0, "x").is_err());
        assert!(validate_positive(-1.0, "x").is_err());
    }

    #[test]
    fn test_validate_non_negative() {
        assert!(validate_non_negative(0.0, "x").is_ok());
        assert!(validate_non_negative(1.0, "x").is_ok());
        assert!(validate_non_negative(-0.1, "x").is_err());
    }
}
