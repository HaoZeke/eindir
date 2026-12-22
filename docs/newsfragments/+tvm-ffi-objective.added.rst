An objective can be made of tvm-ffi functions, one for each device type, and runs the one for the device of its point.
In C++ the new header ``eindir-tvm-ffi.hpp`` has ``eindir::tvm_ffi_objective``, which returns an ``eindir_objective_t``.
In Python the class is ``eindir.TvmFfiObjective``.
tvm-ffi stays optional: only a program that includes the header or uses the class needs it.
