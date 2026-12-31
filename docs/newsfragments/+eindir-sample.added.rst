Add the sampler crate ``eindir-sample`` 0.1.0.
The crate contains the whitened kernels, metrics, constraints, warmup, colored noise, transforms, and diagnostics.
eindir, rgflux, and anneal share that crate.
``MetricRun`` owns the metric, the constraint, the bound tangent, and the previous kick.
A later step on a rank-one constraint does three metric products and matches ``baoab_on_metric``.
