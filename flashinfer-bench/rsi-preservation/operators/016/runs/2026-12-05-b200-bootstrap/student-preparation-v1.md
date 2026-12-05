Added an unpromoted TMA compatibility shim in `kernel.py`. It selects `tma.async_load` when available on Triton 3.9 and retains `tma.async_copy_global_to_shared` on stock Triton 3.6. Both builtins accept the same descriptor, coordinates, barrier, and destination arguments, so the shim forwards all four directly for each Q, K, and V load.

`py_compile` passed. Static inspection of both installed TMA modules confirmed the selected builtins, argument order, and defaults. Reversing only the shim and three call names reproduced submission 107416’s SHA-256, confirming that launch settings, tiling, shapes, dtypes, barriers, numeric rules, and destination arguments were preserved.

Both exact SM100 compiler probes are pending with the coordinator. The local `_gluon_long` frontend error does not explain the official `_tiny` and `_one_key` runtime errors, whose detail fields are empty.
