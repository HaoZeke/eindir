``halton_points``, ``shifted_halton_points`` and the designs that are built on them take bounds that are not contiguous, such as every second element of a longer array.
They panicked when ``Bounds::low`` had a stride.
