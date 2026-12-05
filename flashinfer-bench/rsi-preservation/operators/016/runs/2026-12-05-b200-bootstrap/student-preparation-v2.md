Updated the TMA load binding in `kernel.py`. At module import, Python binds `_tma_load` to `tma.async_load` when available and to `tma.async_copy_global_to_shared` otherwise. The JIT AST now references only the selected builtin.

`py_compile` passed, and all three Q, K, and V load calls retain their original arguments. The edit was limited to the compatibility binding. Exact SM100 compilation remains for the evaluator.
