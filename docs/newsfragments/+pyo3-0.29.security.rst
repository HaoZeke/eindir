The dependencies are ``pyo3`` 0.29, ``numpy`` 0.29 and ``dlpk`` 0.4.1.
``pyo3`` 0.29 fixes RUSTSEC-2026-0176 and RUSTSEC-2026-0177, so those advisories are no longer ignored.
``PyBounds`` and ``PyFPair`` opt in to ``FromPyObject``, and a gradient array's cast error is mapped to ``PyErr``.
