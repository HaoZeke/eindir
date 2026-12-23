A Rust driver takes a gradient that a Python callable returns as a view with a stride, such as ``jacobian[:, 0]``.
It panicked, although ``PyObjective.grad`` in Python returned the same array.
