---
name: eindir-contributing
description: Prepare a change to eindir for review. Covers which files to edit for code, the C ABI and the manual, the commit types cog accepts, towncrier fragments, and the docs build. Use before committing to eindir, or when the lint or skills CI jobs fail.
license: See LICENSE in the eindir repository
compatibility: The preflight script needs Python 3.11 or newer and git. The docs build needs pixi, and network access the first time, when Emacs fetches the ox-rst package.
---

# Contributing to eindir

Before you commit, run `scripts/preflight.py --base origin/main` from this skill.
It checks the fragments and your commit subjects, as described below.

## Where a change goes

- Rust API: edit `src/`, along with its tests in `tests/` or the module's `#[cfg(test)]` and the Org page that documents it.
- Python extension: edit `src/python.rs` and `src/py_objective.rs` (`eindir._core`), then update `pytest/` and `skills/eindir-python/scripts/surface.py`.
- Pure-Python package: edit `python/eindir/` and its tests in `pytest/`.
- C ABI: edit `src/ffi.rs`, from which cbindgen writes `eindir-core.h`.
  `tests/ffi_smoke.c`, `tests/header_check.c`, `tests/header_check.cpp` and the headers in `include/` must change with it.
- Manual: edit `docs/orgmode/**/*.org`.

`docs/source/*.rst` and `docs/build/` are generated and ignored by git, so edit the Org files.

## Commit subjects

`type(scope): description`, or `type: description`, with no period at the end.
cog accepts its built-in types (`feat`, `fix`, `docs`, `test`, `ci`, `chore`, `style`, `refactor`, `perf`, `build`, `revert`) and the ones `cog.toml` adds (`enh`, `bug`, `maint`, `prj`, `doc`, `tst`, `bld`, `gen`, `dat`, `bench`, `rel`).
It ignores case, which is why the `MAINT:` and `DOC:` commits of 2023 and early 2024 pass, but every commit since then writes the type in lowercase.
Do the same.
`feat`, `fix`, `docs`, `chore`, `ci` and `test` are the common ones.

## News fragments

Every change outside `docs/` gets a fragment in `docs/newsfragments/`, named `+<slug>.<type>.rst`, or `123.<type>.rst` to link issue or pull request 123.
`<type>` is one of `added`, `changed`, `fixed`, `removed`, `deprecated`, `security`, `dev` and `misc`.
Write a sentence or two in plain prose, with code in double backticks as in reStructuredText.
The fragment for the autodiff feature, an `added` one, read:

```rst
Optional ``autodiff`` feature: ``ForwardAd`` wraps a ``DualField`` written
once over ``num-dual`` and supplies an exact fused gradient.
```

towncrier also reads `.md` fragments (the 0.7.0 one was `c-header.fixed.md`, with single backticks) and copies the text into `CHANGELOG.md` as written.
Without a warning, it skips a file whose name has no known type or that sits in a subdirectory, and it drops an empty one.
A name that neither starts with `+` nor consists of digits becomes a link to an issue of that name.
`scripts/preflight.py` catches all four.

A release moves the fragments into `CHANGELOG.md`, as the [shared guide](https://github.com/stackhands/.github/blob/main/RELEASING.md) describes.
It also gives every file the new version, so a change leaves the version alone.

## Docs

```bash
pixi install -e docs
pixi run -e docs docbld     # the manual in docs/build/
```

Keep the build free of Sphinx warnings.

A page includes its Rust program from `examples/` with `#+INCLUDE`, so edit the program.
CI runs these programs and the Python blocks of the manual, and compares what each prints with the `#+BEGIN_EXAMPLE` block after it.

## Scripts

`scripts/preflight.py` prints one line per check: ok, FAIL or skip.

```bash
python3 scripts/preflight.py                        # fragments
python3 scripts/preflight.py --base origin/main     # also subjects and a fragment for the change
python3 scripts/preflight.py --subject "fix(ffi): reject NULL bounds"
```

It exits 1 when a check fails.
