# Sampler crate

`eindir-sample` 0.1.0 contains the sampling kernels shared by eindir, rgflux and anneal.
The crate depends on `rand`, `rand_distr`, `rgsafemath-core` and `thiserror`.
It does not depend on `eindir-core`.

`gle` is the colored-noise propagator: `T = exp(-dt A)` and the noise factor `S` with `S S^T = k_B (C - T C T^T)`.
`VelocityGle` updates Cartesian velocities in place, with a mass per coordinate and one tangent constraint.
`langevin` splits the step of Leimkuhler and Matthews (2013) into a kick, a drift, and an Ornstein-Uhlenbeck solve.
Warmup spends 1000 trajectories per chain on one window schedule. The default kernel is the no-U-turn sampler with Stan's windows and a target acceptance of 0.8 (Hoffman and Gelman, Journal of Machine Learning Research 15 (2014) 1593-1623; the Stan reference manual, "Warmup"). A caller can pass another kernel or a gradient budget.

`eindir-core` re-exports the historical colored-noise signatures and depends on this crate.
Publish this crate before `eindir-core`.

The velocity on a chain is whitened: `v ~ N(0, kT I)`, `dq/dt = L dK/dv`, and `dv/dt = -L^T grad U`, with `M^{-1} = L L^T`. A step here is an anneal step times `sqrt(kT)`. Acceptance is `min(1, exp(-(H_new - H_old) / kT))`. Warmup is one windowed path. The caller sets the kernel, the refresh, the target acceptance, and the trajectory count or the gradient budget.

```bash
cargo test -p eindir-sample
cargo clippy -p eindir-sample --all-targets -- -D warnings
```
