``AdditiveSurrogate::fit`` and ``fit_backfit`` return ``Result``.
Each coordinate factors its normal equations with ``rgsafemath_core::SpdFactor``.
The private factor replaced a small or undefined pivot by the ridge, so a pilot point or a value that is not finite gave coefficients that are not finite.
The new ``Error::NormalEquations`` names the coordinate.
Equal columns, and a coordinate that is constant, still have a factor.
