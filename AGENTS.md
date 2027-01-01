# Contributor guide

Working notes for changing or scripting against eindir.
The manual lives in `docs/orgmode/`.
`llms.txt` indexes it, and `llms-full.txt` has all of it in one file, with the skills.
Task guides with scripts that CI runs are under `skills/`.

## What eindir provides

`eindir-core` is a Rust crate (library name `eindir_core`) of primitives for optimisation and sampling within box bounds on R^D.
The anneal optimiser is built on it.

- Objectives within box bounds: `Objective<T>` over `Bounds<T>`, with `eval`, `eval_batch`, and `eval_batch_parallel`, which uses rayon from `EVAL_BATCH_PARALLEL_MIN` points up.
- Halton point sets: `low_discrepancy_points`, `shifted_low_discrepancy_points`, `boundary_anchored_low_discrepancy_points`, `halton_points`, `halton_unit`.
- Fallible evaluation: `TryObjective<T>`, `TryGradient<T>` and `TryDifferentiableObjective<T>` with an associated error type that passes through unchanged. Every `Objective` and `Gradient` is one with `Error = Infallible`. The adapters are `NanOnError`, `PanicOnError`, `TryOracle`, `TryFiniteDiffGradient` and `try_eval_batch_parallel`.
- Gradients: the `Gradient<T>` trait, `AnalyticGradient`, `FiniteDiffGradient`, `DifferentiableObjective` and, with the `autodiff` feature, scalar `Dual64`, `directional_derivative` and `ForwardAd`.
- A thermostat for the generalized Langevin equation (GLE): `GleThermostat`, `optimal_sampling_drift`, `matrix_exp`, `ldl_sqrt`.
- Surrogates: `AdditiveSurrogate`, `ChebyshevSurrogate`, `ReducedObjective`.
- Test functions: `Rastrigin`, `Rosenbrock`, `Ackley`, `StybTang2D`.

Bindings:

- Python: the `eindir` package, with the extension module `eindir._core`.
  It covers much less than the crate, and the pitfalls below say what it lacks.
- C: `libeindir_core` and `eindir-core.h`, built with the `capi` feature.
  C++ uses the same header, plus `include/eindir-core.hpp`.
  `include/eindir-tvm-ffi.hpp` makes objectives from tvm-ffi functions, and `TvmFfiObjective` does so in Python.

## Layout

- `Cargo.toml`: the crate, its feature flags and the only hand-written version.
- `src/`: the Rust sources, with the fallible traits in `fallible.rs`, the C ABI in `ffi.rs` and its fallible callbacks in `ffi_try.rs` and the `_core` extension in `python.rs` and `py_objective.rs`.
- `python/eindir/`: the pure-Python package (`NumLimit`, `ObjectiveFunction`, array API helpers, `viz`).
- `pytest/`: the pytest suite.
- `tests/`: Rust integration tests, `ffi_smoke.c`, `header_check.c`, `header_check.cpp` and `tvm_ffi_objective.cpp`.
- `include/`: `eindir-core.hpp` and `eindir-tvm-ffi.hpp`.
- `examples/`: the programs that the manual includes, and `batch_scale.rs`, which times `eval_batch_parallel` against the thread count.
- `cbindgen.toml`, `meson.build`, `CMakeLists.txt`: header generation and glue for C and C++ consumers.
- `docs/orgmode/`: the manual sources in Org, with the Sphinx settings in `docs/source/conf.py`.
- `docs/newsfragments/`: towncrier fragments for the next release.
- `tools/`: version sync and drift checks, `check_org_examples.py`, which runs the examples of the manual, and `check-native-install.sh`, which tries the Meson and CMake builds.
- `skills/`: task guides, each a `SKILL.md` with `scripts/` and `assets/`.
- `scripts/`: `llms/` writes `llms.txt`, and `skills/` checks and runs the guides.

## Toolchain

- Rust 1.89 or newer (edition 2024).
  Cargo 1.85 to 1.88 refuses to build with "requires rustc 1.89".
  A cargo before 1.85 stops at the manifest with "feature `edition2024` is required", and so do maturin, cbindgen and the version check, which goes through `cargo metadata`.
  Install a current stable, or prefix single commands with `RUSTUP_TOOLCHAIN=stable`.
- Python 3.10 or newer.
  The wheel is abi3 (`cp310`), and building it needs maturin 1.5 or newer, below 2.
- For C: cargo-c 0.10.17 or newer, DLPack 1.0 headers and a C99 compiler.
- [pixi](https://pixi.sh) supplies Rust, Python, maturin and the docs tools.
  Its environments are `default`, `python` and `docs`.

## Build

```bash
cargo build --release                    # Rust library; no C symbols
cargo build --release --features capi    # the same with the C ABI
maturin develop --features python        # eindir and eindir._core into the active virtualenv
cargo cinstall --release --prefix="$PREFIX" --libdir=lib   # C header, libraries, eindir-core.pc
```

## Test

`.github/workflows/ci.yml` runs these commands.

```bash
cargo fmt --all -- --check
cargo clippy --all-features --all-targets -- -D warnings
cargo test
cargo test --all-features
python -m pip install "maturin>=1.5,<2" pytest numpy apache-tvm-ffi==0.1.16
maturin develop --features python && pytest pytest/
python tools/check_org_examples.py       # the examples of the manual
tools/check-version-drift.sh             # needs cogapp: python3 -m pip install cogapp==3.6.0
```

Pytest skips one test unless `array-api-strict` is installed, and those that call tvm-ffi unless `apache-tvm-ffi` is.
The `ffi-smoke` job installs the C library with cargo-c and runs `tests/ffi_smoke.c` under valgrind.
The C ABI skill script does the same for its examples.
The job also runs `tests/tvm_ffi_objective.cpp`, with the headers and the library from the `apache-tvm-ffi` wheel, and `tools/check-native-install.sh`.
That script runs `ffi_smoke.c` against the libraries that Meson and CMake install, and in projects that contain this repository.
It needs `DLPACK_ROOT`, cbindgen, CMake, Meson 1.8 or newer and Ninja.

`.github/workflows/skills.yml` runs these.

```bash
python scripts/llms/build_llms.py --check                     # llms.txt and llms-full.txt are current
python -m unittest discover -s scripts/llms -p "test_*.py"     # the generator
python scripts/skills/run_skills.py                           # every SKILL.md, then its examples
```

`run_skills.py` runs each skill's code with the Python that runs it.
That Python needs eindir (`maturin develop --features python`) and cogapp.
Without cogapp, the contributing skill skips its version check.
The Rust and C skills also need cargo, rustfmt, clippy, cargo-c, and C and C++ compilers.
When valgrind is on PATH, the C ABI skill runs its examples under it as well.

## Docs

```bash
pixi run -e docs docbld    # Org to RST (orgbld), then Sphinx HTML in docs/build/
```

`docs/source/*.rst` is generated and ignored by git, so edit the Org files.
A page includes its Rust program from `examples/` with `#+INCLUDE`, so edit the program.
An `#+BEGIN_EXAMPLE` block after an example holds what the example prints, and CI compares the two.
Emacs installs ox-rst from Milkypostman's Emacs Lisp Package Archive (MELPA) the first time, so the first build needs network access.
After changing the manual or a skill, run `python3 scripts/llms/build_llms.py` and commit the two files it rewrites.

## Common tasks

- Python against the package: `skills/eindir-python/`.
- Rust against the crate: `skills/eindir-rust/`.
- C or C++ against the library, or a C objective for Rust drivers: `skills/eindir-c-abi/`.
- Preparing a commit, fragments, the docs build and version bumps: `skills/eindir-contributing/`.
  Its `scripts/preflight.py --base origin/main` checks the fragments, the llms files, the version copies and the commit subjects.
- A new Python export: the binding in `src/python.rs`, the re-export in `python/eindir/__init__.py` if it belongs in `eindir`, a test in `pytest/`, the expected surface in `skills/eindir-python/scripts/surface.py`, the Org page, and a fragment.
- A version bump: edit `version` in `Cargo.toml`, then run `tools/sync-version.sh`, `cargo update --workspace` and `tools/check-version-drift.sh`.
- A fragment: `docs/newsfragments/+<slug>.<type>.rst`, where `<type>` is one of `added`, `changed`, `fixed`, `removed`, `deprecated`, `security`, `dev` or `misc`.
  Code in a fragment takes double backticks, as in reStructuredText.
  Towncrier skips a file with an unknown type or in a subdirectory, without a warning.
  It also links an issue to a file whose name lacks the `+`.
  `preflight.py` reports all three.

## Pitfalls

Python, each reproduced by `skills/eindir-python/scripts/pitfalls.py`:

- `GleThermostat`, `optimal_sampling_drift`, `matrix_exp`, `ldl_sqrt`, `halton_unit`, the surrogates, the gradient adapters and the test-function types such as `Rastrigin` are Rust-only.
  `eindir._core.Bounds` and `PyObjective` exist, but `eindir.Bounds` does not.
- Read the version from `eindir._core.__version__`, since `eindir.__version__` does not exist.
- `_core` takes contiguous float64 NumPy arrays only: lists, integer arrays and strided views raise TypeError.
- `_core.Bounds` with `low > high` or a bound that is not finite, and `Bounds.clip` with a point of the wrong length, raise ValueError.
  eindir 0.5.1, the release before 0.8.0 on PyPI, checks none of this: `_core.Bounds` accepts `low > high`, and `contains` and `clip` look only at the coordinates the point has.
- A `PyObjective` called from another thread panics.
  The panic reaches Python as `pyo3_runtime.PanicException`, which derives from BaseException, so `except Exception` misses it.
- `PyObjective.eval` does not check the length of the point, and `PyObjective.grad` without `grad_fn` raises ValueError.
  Python has no finite-difference fallback.
- `NumLimit(low, high)` keeps `dims=1` unless told otherwise.
- `pip install "eindir[all]"` installs no extras, since the only extras are `plotter` and `testing`.

Rust (see `skills/eindir-rust/`):

- `FiniteDiffGradient` uses central differences with `h = 1e-5`, 2·dim evaluations per gradient.
- On a type that implements both `Objective` and `Gradient`, `x.dim()` is ambiguous (E0034), so write `Objective::dim(&x)`.
- `DifferentiableObjective` has no blanket impl, so add an empty `impl DifferentiableObjective<f64> for T {}`.
- `Bounds::new` panics on lengths that differ, on a slack that is negative or not a number, on a coordinate that is not a number, and on `low > high`.
  `Bounds::try_new` returns `BoundsError` for the same inputs.
  `mkpoint` panics on a bound that is not finite, and `try_mkpoint` returns `Error::OutOfBounds` for it.
- Do not implement `TryObjective` or `TryGradient` by hand for a type that implements `Objective` or `Gradient`: the blanket impls already cover it, and a second impl is E0119.
 Their methods are `dims`, `domain` and `grad_dims`, so that `x.dim()` stays unambiguous, and the gradient's error is `GradError`, so that `O::Error` is unambiguous under `TryDifferentiableObjective`.
- `GleThermostat::canonical(drift, dt, temperature, kb)` takes Boltzmann's constant as its fourth argument and has no mass argument.

C (see `skills/eindir-c-abi/`):

- Without the `capi` feature the library exports no `eindir_` symbols.
  cargo-c, `meson.build` and `CMakeLists.txt` enable it.
- A program linked against `target/<triple>/release` from `cargo cbuild` fails to start: the library's soname is `libeindir_core.so.<major>.<minor>` and no file of that name is there.
  Install with `cargo cinstall` and link the prefix.
- Ubuntu's `libdlpack-dev` is DLPack 0.6, which lacks `DLManagedTensorVersioned`.
  Use the v1.0 headers pinned in `ci.yml`.
- The `eval` and `grad` functions check every tensor before they call back, and set `eindir_last_error()` when they refuse one.
  It must be 1-D, with `dim` contiguous float64 values, on the device in the objective's descriptor or, without a descriptor, on the CPU.
  The Rust wrappers do not check the length of the point that they pass.
  A failing `eindir_objective_t` callback leaves `eindir_last_error()` as it was unless it calls `eindir_set_last_error()`.
  A failing `eindir_try_objective_t` callback sets it to the callback's message.
  A success clears it in neither case.
- `eindir_try_objective_t` is a separate handle with callbacks that return an `int32_t` status and write a message.
  `eindir_objective_t` keeps its callbacks and its layout, and a failure of its callbacks still reaches Rust only as NaN.
- A callback of `eindir_try_objective_t` writes its message bytes as they are, and eindir escapes them in `message_out`, `eindir_last_error()` and `CallbackError`.
  Each backslash is doubled as `\\` and each byte that is not valid UTF-8 becomes a lowercase `\xhh`, so a callback must not double backslashes itself.
  A buffer that is too small gets the message cut before the first UTF-8 sequence, `\xhh` or `\\` that does not fit, so it can stop up to three bytes short of `message_cap - 1`, while `eindir_last_error()` keeps the whole message.
- `schema_id` in a required descriptor is never a wildcard, although the header says empty fields are.

Repository:

- `cog` on PATH may be cocogitto, the commit checker.
  The version scripts need cogapp and call it as `python3 -m cogapp`.
- `cog.toml` lists `rel` among its extra commit types.
  It has no `[packages]` table, because cocogitto `7.0.0` stops at one ("unknown field `packages`").

Releases and the site:

- A `v*` tag uploads the crates to crates.io and the wheels to PyPI, so `main` can be ahead of both.
  Check `cargo info eindir-core` and `pip index versions eindir` before relying on a released feature.
- `.github/workflows/publish.yml` calls the shared `publish-crates` action for `eindir-sample` and `eindir-core`.
  The action uploads `eindir-sample` first and skips a version that crates.io already has.
  A manual run from a branch uploads `eindir-sample` only; `eindir-core` is uploaded only from a `v*` tag.
  `eindir-sample` has its own version in `crates/eindir-sample/Cargo.toml`, and the tag is checked against the root `Cargo.toml` only.
- On [the site](https://eindir.rgoswami.me/), a path that does not exist returns the front page with status 200, so that status does not prove that a page exists.
  Page sources are readable at `/_sources/<page>.rst.txt`, and `llms-full.txt` in the repository has all of them.
