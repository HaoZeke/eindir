The ``publish.yml`` workflow uploads ``eindir-sample`` and ``eindir-core`` to crates.io through the shared ``publish-crates`` action.
A manual run from a branch uploads ``eindir-sample`` alone.
Both crates use trusted publishing, and a version that crates.io already has is skipped.
``release.yml`` no longer uploads ``eindir-core`` with a stored crates.io token.
