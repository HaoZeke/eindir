# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- towncrier release notes start -->

## [0.12.1](https://github.com/HaoZeke/eindir/tree/v0.12.1) - 2027-01-01

### Added

- Add the sampler crate ``eindir-sample`` 0.1.0.
  The crate contains the whitened kernels, metrics, constraints, warmup, colored noise, transforms, and diagnostics.
  eindir, rgflux, and anneal share that crate.
  ``MetricRun`` owns the metric, the constraint, the bound tangent, and the previous kick.
  A later step on a rank-one constraint does three metric products and matches ``baoab_on_metric``.

### Developer

- The ``publish.yml`` workflow uploads ``eindir-sample`` and ``eindir-core`` to crates.io through the shared ``publish-crates`` action.
  A manual run from a branch uploads ``eindir-sample`` alone.
  Both crates use trusted publishing, and a version that crates.io already has is skipped.
  ``release.yml`` no longer uploads ``eindir-core`` with a stored crates.io token.
- ``compensated_delta`` now calls ``rgsafemath_core::two_sum``.

### Changed

- ``eindir-core`` and ``eindir-sample`` 0.1.1 depend on ``rgsafemath-core`` 0.27.1.
  No public function or type changes.
- ``eindir_core::gle`` now calls ``eindir-sample`` and keeps its public signatures.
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


## [0.12.0](https://github.com/HaoZeke/eindir/tree/v0.12.0) - 2026-12-31

### Added

- ``Bounds::try_new`` builds a box and returns a ``non_exhaustive`` ``BoundsError`` for sides of different lengths, an inverted pair, a coordinate that is not a number or a slack that is negative or not a number, where ``Bounds::new`` panics.
  ``Bounds::new`` now calls it and panics with the message of the error it returns.
  The Python ``Bounds`` constructor builds the box through ``Bounds::try_new`` and raises ``ValueError``.

### Developer

- ``preflight.py --base`` accepts a prepared release, whose fragments towncrier has moved into ``CHANGELOG.md``.

### Changed

- Route tempered surrogate weights through ``rgsafemath_core::exp_certified`` and compensated ``Sum2`` accumulation in ``AdditiveSurrogate::sample`` and ``ldl_sqrt``, and enforce ``disallowed-methods`` in ``clippy.toml`` against host ``f64`` elementary math.
- The crate depends on ``rgsafemath-core`` 0.25.
  ``AdditiveSurrogate::fit`` and ``fit_backfit`` return ``Result``.
  Each coordinate factors its normal equations with ``rgsafemath_core::SpdFactor``.
  The private factor replaced a small or undefined pivot by the ridge, so a pilot point or a value that is not finite gave coefficients that are not finite.
  The new ``Error::NormalEquations`` names the coordinate.
  Equal columns, and a coordinate that is constant, still have a factor.
- ``Bounds::new`` panics when a coordinate of ``low`` or ``high`` is not a number.
  Only that rejection is new.
  On main, ``assert!(slack >= T::zero())`` already panics for a NaN slack.
  A box with a NaN side contains no point.
- ``dlpk`` is an optional dependency that the ``capi`` feature turns on.
  Only the C ABI uses it, so a build without ``capi`` no longer compiles it.

### Fixed

- ``low_discrepancy_points`` and ``shifted_low_discrepancy_points`` raise ``ValueError`` when a bound is not a number.


## [0.11.0](https://github.com/HaoZeke/eindir/tree/v0.11.0) - 2026-12-24

### Security

- The dependencies are ``pyo3`` 0.29, ``numpy`` 0.29 and ``dlpk`` 0.4.1.
  ``pyo3`` 0.29 fixes RUSTSEC-2026-0176 and RUSTSEC-2026-0177, so those advisories are no longer ignored.
  ``PyBounds`` and ``PyFPair`` opt in to ``FromPyObject``, and a gradient array's cast error is mapped to ``PyErr``.

### Added

- ``Bounds::try_mkpoint`` draws the same point as ``Bounds::mkpoint`` and returns ``Error::OutOfBounds`` where that one panics: at a bound that is not finite, and at a width that overflows.
  The message names the coordinate, and so does the message of the panic.
- ``PyObjective::try_call`` and ``PyObjective::try_call_grad`` return the exception of the Python callable, where the methods of ``Objective`` and ``Gradient`` panic with it.

### Developer

- CI compares ``Cargo.lock`` with the published advisories by the policy in ``deny.toml``.
  A yanked crate is refused.
- ``AdditiveSurrogate::fit`` checks the number of pilot points first and takes each column mean from the sum of that column.
  The fit keeps its bits.

### Changed

- A Rust program that uses the feature ``capi`` or ``py-objective`` moves to the same ``dlpk``, ``pyo3`` and ``numpy``.
  The callback types of the module ``ffi`` name ``DLManagedTensorVersioned`` of ``dlpk``, 0.1.5 in 0.10.0, and ``PyObjective`` names types of ``pyo3``, 0.26 in 0.10.0.
  The C header, the layouts of the C structures and the Python package keep their interface.
- The crate depends on ``rgsafemath-core`` 0.11, which changes the last bits of ``Ackley`` and ``Rastrigin``.
  At 20000 points in four dimensions the values differ from 0.10.0 by at most 3.8e-16 of their size, and the gradients by at most 6.3e-16 of their largest component.
  ``Rosenbrock`` returns the same bits.
  Reference values that are compared bit for bit have to be written again.

### Fixed

- A Rust driver takes a gradient that a Python callable returns as a view with a stride, such as ``jacobian[:, 0]``.
  It panicked, although ``PyObjective.grad`` in Python returned the same array.
- The Halton designs write each row into the array they return, and the primes after the constant table live in a vector that may be empty.
  A panic while one thread holds that vector no longer makes every later design panic.
  The points keep their bits.
- ``halton_points``, ``shifted_halton_points`` and the designs that are built on them take bounds that are not contiguous, such as every second element of a longer array.
  They panicked when ``Bounds::low`` had a stride.
- The edit link on each page of the manual opens its Org source, and a generated reference page without an Org chapter has none.
  A missing page returns HTTP 404 with links to the manual.


## [0.10.0](https://github.com/HaoZeke/eindir/tree/v0.10.0) - 2026-12-23

### Removed

- The Meson options ``with_examples``, which stopped the configuration with an error, and ``with_cpp``, which did nothing.
- The module ``eindir_core::types``, which was empty.

### Added

- A C objective can take its points in device memory.
  ``eindir_objective_eval`` and ``eindir_objective_grad`` accept tensors on the device that the objective's descriptor names in ``tensor_device_type``, or on any device with ``EINDIR_TENSOR_DEVICE_ANY``, and hand them to the callbacks unchanged.
  eindir links no device runtime for this.
  A callback calls the new ``eindir_set_last_error`` to say why it fails.
  ``eindir_core_abi_stamp()`` reports ABI minor 3 and the feature bit ``EINDIR_ABI_FEATURE_DEVICE_TENSORS``.
  An objective without a descriptor still takes CPU tensors only.
- An objective can be made of tvm-ffi functions, one for each device type, and runs the one for the device of its point.
  In C++ the new header ``eindir-tvm-ffi.hpp`` has ``eindir::tvm_ffi_objective``, which returns an ``eindir_objective_t``.
  In Python the class is ``eindir.TvmFfiObjective``.
  tvm-ffi stays optional: only a program that includes the header or uses the class needs it.

### Fixed

- ``meson install`` and ``cmake --install`` install a library with the C ABI, and all three headers.
  Both built the crate without the feature ``capi``, so their library had no ``eindir_`` symbol, and they installed only the generated header.
  The file ``meson-eindir-core.pc`` now names the library and is in ``lib/pkgconfig`` instead of ``share/pkgconfig``.
  A Meson project that has eindir as a subproject gets it with ``dependency('eindir-core', fallback: 'eindir')``.
- The C functions reject a tensor whose dtype code DLPack does not list.
  Such a tensor crashed them while they wrote the error message.
- ``EindirObjectiveWrapper`` returns a gradient of NaN when the C gradient callback fails.
  It ignored the status and returned whatever the callback had left in the buffer, which was zero for a callback that wrote nothing, so a driver took a failure for a stationary point.
- ``Bounds::mkpoint`` panicked when a coordinate had ``low[i] == high[i]``, which ``Bounds::new`` accepts.
  It now returns that value for the coordinate and draws the others as before.
- The examples in the manual run.
  Those on the Quickstart page and in four tutorials imported names that the Python package does not have, and stopped with an ImportError.
  What only the crate has is now shown in Rust, and the page on the Python API lists every name with its parameters.
- The links between the pages of the manual work.
  They pointed at files that the site does not have.


## [0.9.0](https://github.com/HaoZeke/eindir/tree/v0.9.0) - 2026-12-23

### Changed

- The crate needs Rust 1.89, where 0.8.1 needed 1.88, and it depends on ``rgsafemath-core`` 0.10.1.
- ``Ackley``, ``Rastrigin`` and ``Rosenbrock`` add their terms with a compensated sum, and the first two no longer subtract nearly equal numbers close to their minimum.
  At a point 1e-10 away from the minimum in each of four coordinates, ``Rastrigin`` returned 0 and now returns 7.94e-18, and ``Ackley`` returned 4.0000047719e-10 and now returns 4.0000000053e-10.
  At random points of the usual domains the values differ from 0.8.1 by at most 1.2e-15 of their size, and the gradients by at most 1.7e-13 of their largest component.
  Reference values that are compared bit for bit have to be written again.
- ``llms-full.txt`` holds the manual and the skills.
  The changelog and the contributor guide are no longer copied into it.

### Fixed

- At coordinates near the largest ``f64``, ``Rastrigin`` and ``Ackley`` returned NaN.
  ``Rastrigin`` now returns ``+inf`` there, and ``Ackley`` returns 20.
- The C and Python skills follow the argument checks that 0.8.0 introduced.
  The C example expects the refusal of a point of the wrong length, and the Python script expects ``ValueError`` from reversed bounds and from ``Bounds.clip`` with a point of the wrong length.
- The guides name the library as ``libeindir_core.so.<major>.<minor>`` instead of the file name of one release.

### Developer

- CI, the skill checks and the documentation build also run on pushes to ``develop``.
  The two workflows that a tag starts stop when the tag does not match ``Cargo.toml``.
- ``deny.toml``, ``rustfmt.toml``, ``.editorconfig`` and ``SECURITY.md`` are new, and cocogitto 7 can read ``cog.toml``.


## [0.8.1](https://github.com/HaoZeke/eindir/tree/v0.8.1) - 2026-12-17

### Added

- The ``autodiff`` feature re-exports ``num_dual::Dual64`` and ``DualNum`` and adds ``directional_derivative``.
  A map ``R^n -> R^m`` written on that scalar dual number returns its value and the Jacobian-vector product along one seed.
  An empty point, a non-finite input, or a non-finite output is ``Error::OutOfBounds``.
  ``ForwardAd`` is unchanged and still differentiates a scalar field with one ``DualDVec64`` sweep.
- ``examples/quickstart.rs`` evaluates a sphere on eight Halton starts. ``cargo run --example quickstart`` runs it.

### Fixed

- ``Bounds::new`` panics when ``low[i]`` exceeds ``high[i]``. The message now says ``at most``, which matches the check: a zero-width interval is accepted.
- ``set_last_error`` builds the fallback C string with ``CString::from`` on a C literal, so an interior NUL in the caller message cannot panic a second time.

### Developer

- ``tools/check_links.py`` checks DOIs and http(s) links in the manual, changelog, and skills.

## [0.8.0](https://github.com/HaoZeke/eindir/tree/v0.8.0) - 2026-12-08

### Added

- Citation metadata and the Zenodo concept DOI are recorded in ``.zenodo.json`` and ``CITATION.cff`` at the repository root. ([#8](https://github.com/HaoZeke/eindir/issues/8))
- Fallible objectives and gradients, additively.
  ``TryObjective``, ``TryGradient`` and ``TryDifferentiableObjective`` have ``try_eval``, ``try_grad`` and ``try_value_and_gradient`` and an associated error type that a driver returns unchanged.
  Every ``Objective``, ``Gradient`` and ``DifferentiableObjective`` is also the matching ``Try*`` trait through a blanket impl, with ``Error = core::convert::Infallible``.
  ``NanOnError`` and ``PanicOnError`` adapt back to the infallible traits, and ``TryOracle``, ``TryFiniteDiffGradient`` and ``try_eval_batch_parallel`` build and evaluate fallible objectives.
  The ``capi`` feature adds ``eindir_try_objective_t`` with callbacks that return an ``int32_t`` status and write a message, ``eindir_try_objective_eval`` and ``_grad``, and the Rust ``EindirTryObjectiveWrapper`` with ``CallbackError``.
  ``eindir_objective_t``, its callbacks and its layout are unchanged.
  ``eindir_core_abi_stamp()`` reports ABI minor 2 and the feature bit ``EINDIR_ABI_FEATURE_TRY_CALLBACKS``.
  The design note is the Fallible objectives page of the manual.
- Task guides under ``skills/`` in the ``SKILL.md`` format: ``eindir-python`` for the Python package and the calls that fail, ``eindir-rust`` for objectives, gradients, the generalized Langevin equation thermostat and surrogates, ``eindir-c-abi`` for building against eindir and writing objectives in C and C++, and ``eindir-contributing`` for preparing a change.
  Each comes with scripts that run what it describes, and ``scripts/skills/run_skills.py`` checks and runs them all.
- The README has a quick start in Python and in Rust, with the output of each, and links to the manual, ``llms.txt``, ``llms-full.txt``, ``AGENTS.md`` and the skills.
  ``context7.json`` keeps fragments, tests and build files out of the Context7 index.
  It also lists the usage rules that are easy to get wrong.
- The documentation site serves ``llms.txt`` and ``llms-full.txt`` at its root.
- ``AGENTS.md`` gathers the build, test and docs commands as CI runs them, and the common tasks.
  It also lists the mistakes that are easy to make with the Python package, the crate and the C library, each checked against the code.
- ``llms.txt`` and ``llms-full.txt`` at the repository root, written from the manual, ``AGENTS.md`` and the skills by ``scripts/llms/build_llms.py``: an index of the pages in the llmstxt.org layout, and every page as Markdown in one file.
  The generator refuses to copy an absolute temp or home path into them.

### Developer

- CI and the release workflow run macOS jobs on ``macos-15``.
  The ``macos-14`` runner image is retired, and jobs that asked for it were cancelled without a runner.
- Removed ``myst-parser`` from Sphinx documentation configuration and updated GitHub Actions artifact pins.
- The Skills workflow checks that ``llms.txt`` and ``llms-full.txt`` match the manual, tests their generator, and runs every skill's examples and scripts against the checkout, so a guide that stops matching the code fails CI.

### Changed

- ``PanicOnError::value_and_gradient`` now panics with ``"value and gradient evaluation failed"`` instead of ``"objective evaluation failed"``, distinguishing gradient and fused failures from ``PanicOnError::eval``.
  Fallible C callback messages are now decoded losslessly into valid UTF-8 strings across ``CallbackError``, ``eindir_last_error()``, and ``message_out`` by doubling backslashes and escaping invalid UTF-8 bytes as lowercase ``\xhh`` sequences.
  Fixed four ``rustdoc`` link warnings on ``eindir_objective_t``, ``eindir_objective_bounds_low``, and ``eindir_objective_bounds_high``.

### Fixed

- The Bindings list on the Architecture page renders as a list again.
  Its three entries had been exported as section headings.
- The Installation page names the package's extras, ``plotter`` and ``testing``, instead of an ``RGPYCRUMBS_AUTO_DEPS`` variable that eindir never reads.
  The Contributing page no longer points at a ``benches/`` directory, and it says that CI tests through pip and maturin instead of pixi.
- The README's development section gives the cargo, maturin, pytest and pixi commands the repository uses, instead of ``pdm`` commands it has no configuration for.
  Its compatibility contract says that ``eindir_objective_descriptor_compatible`` requires ``schema_id`` to be set and equal on both sides.
- The contributing notes list ``rel`` with the other types ``cog.toml`` adds.
  They describe the checks and the version files, and they do not record the result of a particular commit.
- Truncating a fallible callback message to fit ``message_out`` no longer cuts a ``\xhh`` escape or a doubled backslash in half.
  The cut falls before the first escape that does not fit, so the written message always ends on an escape boundary and can stop up to three bytes short of the buffer.


## [0.7.0](https://github.com/HaoZeke/eindir/tree/v0.7.0) - 2026-11-02

### Added

- C API objective descriptors: `eindir_objective_descriptor()` reports
  the semantic objective contract, and
  `eindir_objective_descriptor_compatible()` checks it, with zero and
  empty fields as wildcards.

### Developer

- The `version` field in `Cargo.toml` is the only hand-written copy of
  the release version. `pyproject.toml` reads it through maturin, and
  `meson.build`, `CMakeLists.txt`, `pixi.toml` and `towncrier.toml` hold
  cogapp-generated copies refreshed by `tools/sync-version.sh`.
- CI runs `tools/check-version-drift.sh`, which reruns cogapp in
  `--check` mode, checks `Cargo.lock` and validates the changelog tag
  links, failing on any drift.
- Changelog headings link to the `v`-prefixed release tags.

### Changed

- `eindir_core_abi_stamp()` reports objective layout 3 for the new
  tensor fields.
- The meson and CMake projects report the crate version (previously a
  stale 0.5.0), and the meson pkg-config file drops its `_meson` version
  suffix.

### Fixed

- The generated `eindir-core.h` is valid C again: cbindgen no longer wraps
  it in a C++ namespace, and tensor arguments use the DLPack
  `struct DLManagedTensorVersioned` tag so C and C++ consumers can include
  it.


## [0.6.0](https://github.com/HaoZeke/eindir/tree/v0.6.0) - 2026-09-13

### Added

- Optional `autodiff` feature: `ForwardAd` wraps a `DualField` written
  once over `num-dual` and supplies an exact fused gradient.

### Fixed

- Drop the blanket `DifferentiableObjective` impl so a type can override
  `value_and_gradient` for a fused `(f, grad)` evaluation. Builtins now
  carry an explicit empty impl; downstream crates must do the same.


## [0.5.2](https://github.com/HaoZeke/eindir/tree/v0.5.2) - 2026-07-18

### Added

- Parallel `eval_batch` and Halton design generation via Rayon, with a
  multi-walker `eval_batch` path sized for population algorithms.

### Fixed

- Documented and hardened the C API FFI contracts (null handling, pointer
  lifetime and length requirements) for the Objective/Gradient surface.


## [0.5.1](https://github.com/HaoZeke/eindir/tree/v0.5.1) - 2026-07-10

### Added

- `features` module: `box_geometry` / `BoxGeometry` (dimension, mean width, aspect ratio), `isotropic_proposal_scale`, and `compensated_delta` for numerically safer acceptance-path energy differences.


## [0.5.0](https://github.com/HaoZeke/eindir/tree/v0.5.0) - 2026-06-26

### Added

- Expose the Objective/Gradient contract through the cargo-c C API, with
  ``eindir_objective_t`` as a ``repr(C)`` first-member embeddable handle for
  downstream C/C++ consumers.

### Fixed

- Cache the Halton prime table so high-dimensional low-discrepancy designs no
  longer stall on repeated prime generation.
- Correct analytic gradients for the built-in objective functions and split the
  Python objective-handle feature so optional bindings stay coherent.

### Miscellaneous

- Refresh Sphinx/orgmode site docs, repair reference navigation, and stabilize
  the documentation build pipeline.
- Resolve ``dlpk`` from crates.io (v0.1.5) instead of a git pin, unblocking
  registry publication of ``eindir-core``.


## [0.4.7](https://github.com/HaoZeke/eindir/tree/v0.4.7) - 2026-06-08

### Added

- Pointset improvements: shifted low-discrepancy replicas, anchored design centers, and anchored low-discrepancy designs.

### Fixed

- Additive finite-weight guard, GLE import cleanups, and Array1 test-local fixes.


## [0.4.4](https://github.com/HaoZeke/eindir/tree/v0.4.4) - 2026-06-08

### Added

- Fitted optimal-sampling GLE drift with a benchmarked colored-noise comparison against white noise.


## [0.4.3](https://github.com/HaoZeke/eindir/tree/v0.4.3) - 2026-06-08

### Added

- Native GLE colored-noise thermostat with optimal sampling.


## [0.4.2](https://github.com/HaoZeke/eindir/tree/v0.4.2) - 2026-06-07

### Added

- Separable rank-1 surrogate (Additive) + tempered independence sampler.


## [0.4.1](https://github.com/HaoZeke/eindir/tree/v0.4.1) - 2026-06-07

### Added

- Bounded low-discrepancy designs (pointset API).


## [0.4.0](https://github.com/HaoZeke/eindir/tree/v0.4.0) - 2026-06-04

### Added

- ReducedObjective (dimension-collapse via affine encode/decode on retained subspace) and ChebyshevSurrogate (total-degree on reduced box with analytic gradient).
Both are first-class Objective implementations.
Also tvm_ffi tensor interop and Array API namespace helpers.


## [0.3.0](https://github.com/HaoZeke/eindir/tree/v0.3.0) - 2026-04-26

### Added

- Objective trait with built-in Ackley, Rastrigin, Rosenbrock, Styblinski-Tang; FPair and Bounds types with proptest law witnesses.
- PyObjective adapter wrapping Python callables into the Objective<f64> algebra.


## [0.2.0](https://github.com/HaoZeke/eindir/tree/v0.2.0) - 2026-04-25

### Added

- Pixi workspace with default, python, and docs environments (replacing environment.yml and PDM).
- Replaced legacy MyST + furo docs with orgmode export + Sphinx (shibuya theme) pipeline.
- Scaffolded eindir-core Rust crate (lib + cdylib + staticlib) plus C/C++ bindings via cargo-c, pkg-config, meson, CMake.

### Changed

- Adopted cog for conventional commits + cargo-dist style releases; dropped legacy pre-commit and tbump.
- BREAKING: build system migrated from PDM to maturin mixed mode.
Python sources moved under python/eindir/; wheel ships Rust extension eindir._core.


## [0.1.0](https://github.com/HaoZeke/eindir/tree/v0.1.0) - 17-02-2024


No significant changes.


## [0.0.5](https://github.com/HaoZeke/eindir/tree/v0.0.5) - 17-02-2024


No significant changes.
