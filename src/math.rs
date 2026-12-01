//! Float math shims.
//!
//! `core` provides no transcendental `f64` functions. With the `std` feature,
//! bodh uses the platform's float intrinsics (fastest). Without it, it falls
//! back to [`libm`], which keeps the crate genuinely `no_std` and gives
//! bit-identical results on every platform.
//!
//! Dispatch is on the `std` *feature*, not on whether `std` happens to be
//! linked, so `cargo test --no-default-features` exercises the `libm` path.
//!
//! `sqrt` always goes through `libm`: IEEE 754 square root is correctly
//! rounded, so both paths agree bit-for-bit, and `libm` lowers it to the
//! hardware instruction on targets that have one.

/// Pick the `std` intrinsic when available, otherwise the `libm` routine.
macro_rules! std_or_libm {
    ($(#[$m:meta])* $name:ident($($arg:ident),+) => $method:ident / $libm:ident) => {
        $(#[$m])*
        #[inline(always)]
        #[must_use]
        pub(crate) fn $name($($arg: f64),+) -> f64 {
            #[cfg(feature = "std")]
            {
                std_or_libm!(@std $method $($arg),+)
            }
            #[cfg(not(feature = "std"))]
            {
                libm::$libm($($arg),+)
            }
        }
    };
    (@std $method:ident $x:ident) => { $x.$method() };
    (@std $method:ident $x:ident, $y:ident) => { $x.$method($y) };
}

std_or_libm!(
    /// `e^x`.
    exp(x) => exp / exp
);
std_or_libm!(
    /// Natural logarithm.
    ln(x) => ln / log
);
std_or_libm!(
    /// `ln(1 + x)`, accurate for small `x`.
    ln_1p(x) => ln_1p / log1p
);
std_or_libm!(
    /// Base-2 logarithm.
    log2(x) => log2 / log2
);
std_or_libm!(
    /// `x^y` for a real exponent.
    powf(x, y) => powf / pow
);
std_or_libm!(
    /// Hyperbolic tangent.
    tanh(x) => tanh / tanh
);
std_or_libm!(
    /// Four-quadrant arctangent of `y / x`, in radians (`y.atan2(x)`).
    atan2(y, x) => atan2 / atan2
);

/// `x^n` for an integer exponent.
///
/// `std` uses the `powi` intrinsic; the `libm` path uses `pow`, which is at
/// least as accurate (`powi` is not correctly rounded).
#[inline(always)]
#[must_use]
pub(crate) fn powi(x: f64, n: i32) -> f64 {
    #[cfg(feature = "std")]
    {
        x.powi(n)
    }
    #[cfg(not(feature = "std"))]
    {
        libm::pow(x, f64::from(n))
    }
}

/// Square root (correctly rounded on every path).
#[inline(always)]
#[must_use]
pub(crate) fn sqrt(x: f64) -> f64 {
    libm::sqrt(x)
}

/// Clamp to `[0, 1]`, mapping NaN to `0.0`.
///
/// `f64::clamp` propagates NaN; `f64::max` returns the non-NaN operand, so
/// this form sanitizes NaN at no extra cost.
#[inline(always)]
#[must_use]
#[expect(
    clippy::manual_clamp,
    reason = "f64::clamp propagates NaN; max/min deliberately map NaN to 0.0"
)]
pub(crate) fn clamp01(x: f64) -> f64 {
    x.max(0.0).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp01_sanitizes() {
        assert_eq!(clamp01(f64::NAN), 0.0);
        assert_eq!(clamp01(-1.0), 0.0);
        assert_eq!(clamp01(2.0), 1.0);
        assert_eq!(clamp01(f64::INFINITY), 1.0);
        assert_eq!(clamp01(f64::NEG_INFINITY), 0.0);
        assert_eq!(clamp01(0.25), 0.25);
    }

    #[test]
    fn matches_reference_values() {
        assert!((exp(1.0) - core::f64::consts::E).abs() < 1e-15);
        assert!((ln(core::f64::consts::E) - 1.0).abs() < 1e-15);
        assert!((log2(1024.0) - 10.0).abs() < 1e-15);
        assert!((powf(2.0, 10.0) - 1024.0).abs() < 1e-12);
        assert!((powi(3.0, 4) - 81.0).abs() < 1e-12);
        assert!((powi(2.0, -2) - 0.25).abs() < 1e-15);
        assert!(tanh(0.0).abs() < 1e-15);
        assert!((atan2(1.0, 1.0) - core::f64::consts::FRAC_PI_4).abs() < 1e-15);
        assert!((sqrt(16.0) - 4.0).abs() < 1e-15);
    }

    #[test]
    fn std_and_libm_paths_agree() {
        // Whichever path this build uses must match libm to within a few ULP.
        let close = |a: f64, b: f64| (a - b).abs() <= 8.0 * f64::EPSILON * a.abs().max(1.0);
        for i in -40..=40 {
            let x = f64::from(i) * 0.37;
            assert!(close(exp(x * 0.25), libm::exp(x * 0.25)), "exp({x})");
            assert!(close(tanh(x), libm::tanh(x)), "tanh({x})");
            assert!(close(atan2(x, 1.5), libm::atan2(x, 1.5)), "atan2({x})");
            assert!(close(powi(x, 3), libm::pow(x, 3.0)), "powi({x})");
            if x > 0.0 {
                assert!(close(ln(x), libm::log(x)), "ln({x})");
                assert!(close(ln_1p(x), libm::log1p(x)), "ln_1p({x})");
                assert!(close(log2(x), libm::log2(x)), "log2({x})");
                assert!(close(powf(x, 0.88), libm::pow(x, 0.88)), "powf({x})");
            }
        }
    }

    #[test]
    fn special_values_propagate() {
        assert!(ln(0.0).is_infinite() && ln(0.0) < 0.0);
        assert!(ln(-1.0).is_nan());
        assert!(sqrt(-1.0).is_nan());
        assert_eq!(exp(f64::NEG_INFINITY), 0.0);
        assert!(exp(1000.0).is_infinite());
    }
}
