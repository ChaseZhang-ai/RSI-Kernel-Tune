import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource
from triton.runtime.jit import mangle_type

# The host dispatch only uses torch to query SM count. Supply that fact and
# metadata-only FP16 tensors to exercise dispatch without loading a CUDA driver.
sys.modules["torch"] = SimpleNamespace(
    cuda=SimpleNamespace(
        get_device_properties=lambda device: SimpleNamespace(multi_processor_count=148)
    )
)
path = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("seed_kernel", path)
seed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seed)


class Tensor:
    dtype = "float16"
    device = "cuda"

    def __init__(self, shape, contiguous=True):
        self.shape = shape
        self.contiguous = contiguous

    def is_contiguous(self):
        return self.contiguous

    def stride(self):
        return self.shape[1] if self.contiguous else self.shape[1] + 1, 1

    def data_ptr(self):
        return 0x10000


compiled = {}


class Capture:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        return self.compile

    def compile(self, *args, **kwargs):
        fn = self.fn
        options = {k: kwargs.pop(k) for k in ("num_warps", "num_stages") if k in kwargs}
        inputs = dict(zip(fn.arg_names, args)) | kwargs
        consts = {
            name: inputs[name]
            for i, name in enumerate(fn.arg_names)
            if i in fn.constexprs
        }
        signature = {
            name: ("constexpr" if name in consts else mangle_type(value))
            for name, value in inputs.items()
        }
        key = fn.__name__, str(signature), repr(consts), str(options)
        if key in compiled:
            return key
        cls = GluonASTSource if fn.__name__ == "_matmul" else ASTSource
        obj = triton.compile(
            cls(fn, signature, consts),
            target=GPUTarget("cuda", 100, 32),
            options=options,
        )
        result = dict(
            kernel=fn.__name__,
            constexprs={k: str(v) for k, v in consts.items()},
            **options,
            shared_bytes=obj.metadata.shared,
            tmem_columns=getattr(obj.metadata, "tmem_size", None),
        )
        compiled[key] = result
        print(json.dumps(result), flush=True)
        return key


for name in ("_gemv", "_vector_gemm", "_small_gemm", "_strided_gemm", "_matmul"):
    setattr(seed, name, Capture(getattr(seed, name)))
workloads = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()]
for m in [w["axes"]["M"] for w in workloads]:
    seed.run(Tensor((m, 4096)), Tensor((2048, 4096)), Tensor((m, 2048)))
seed.run(Tensor((64, 4096), False), Tensor((2048, 4096)), Tensor((64, 2048)))
print(
    f"SM100 compilation completed for {len(compiled)} configurations across {len(workloads)} rows and the strided fallback."
)
