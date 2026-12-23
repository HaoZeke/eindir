``meson install`` and ``cmake --install`` install a library with the C ABI, and all three headers.
Both built the crate without the feature ``capi``, so their library had no ``eindir_`` symbol, and they installed only the generated header.
The file ``meson-eindir-core.pc`` now names the library and is in ``lib/pkgconfig`` instead of ``share/pkgconfig``.
A Meson project that has eindir as a subproject gets it with ``dependency('eindir-core', fallback: 'eindir')``.
