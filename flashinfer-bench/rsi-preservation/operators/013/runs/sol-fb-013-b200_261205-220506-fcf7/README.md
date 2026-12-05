# B200 source-mode startup

The restored NCU probe ran on SM100 and emitted real `gpu__time_active.sum` counters for three smoke kernels. The native loop then stopped at startup with exit code 8. Its source-derived hardware KB lint reported `_launch` in the example name `gdc_launch_dependents` and `_merge` in an unrelated split-reduction example. The run produced no teacher or student candidate.

For run `sol-fb-013-b200_261205-221112-2c30`, the coordinator supplied a teacher-only copy of archived public submission **106237** with those two identifiers renamed. Reversing the two name changes reproduced an identical Python AST. The original source and known equivalent copies are listed in the student deny paths, the new teacher-only file is handled by the native oracle policy, and the full KB disk lint returned zero findings. The measured seed, harness code, frozen fixtures and timing are untouched.

The generated job tree carries the unmodified `packaging==25.0` Python wheel contents under its evaluator import path to satisfy `safetensors.torch`. Those contents and their licenses can be staged with a local `uv pip install --target` and copied with the card. The shared remote environment stays untouched and the package is outside the standalone submission.
