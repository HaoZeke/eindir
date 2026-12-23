The crate depends on ``rgsafemath-core`` 0.11, which changes the last bits of ``Ackley`` and ``Rastrigin``.
At 20000 points in four dimensions the values differ from 0.10.0 by at most 3.8e-16 of their size, and the gradients by at most 6.3e-16 of their largest component.
``Rosenbrock`` returns the same bits.
Reference values that are compared bit for bit have to be written again.
