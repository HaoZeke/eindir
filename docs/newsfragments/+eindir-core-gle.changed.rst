``eindir_core::gle`` now calls ``eindir-sample`` and keeps its public signatures.
``GleThermostat`` keeps the same exponential, noise factor and normal draws.
Its matrix products are summed in loops, so results can differ in the last bits.
The invalid inputs below returned a value before and now panic.
``GleThermostat::new`` and ``canonical`` panic when ``dt``, ``kb``, a drift entry or a covariance entry is not finite.
A temperature that is not finite counts as such an entry.
``sample_stationary`` panics when ``kb`` is not finite or the covariance has more columns than rows.
``optimal_sampling_drift`` panics when ``omega0`` is infinite.
``matrix_exp`` and ``ldl_sqrt`` panic on a 0 by 0 matrix.
``ldl_sqrt`` also panics on a matrix with more columns than rows.
``matrix_exp`` panics with more than ``i32::MAX`` squarings.
