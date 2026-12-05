"""Compile the distinct launch signatures selected by the exact operator 013 seed."""
import importlib.util
import json
import sys
from pathlib import Path

import torch
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

kernel_file, card_file = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location("operator013_seed", kernel_file)
seed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seed)

pointer_types = {torch.bfloat16: "*bf16", torch.float32: "*fp32", torch.int32: "*i32"}
launches = {}

class Capture:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        def capture(*args, **options):
            signature, constants = {}, {}
            for i, (name, value) in enumerate(zip(self.fn.arg_names, args, strict=True)):
                if i in self.fn.constexprs:
                    signature[name] = "constexpr"
                    constants[name] = value
                elif isinstance(value, torch.Tensor):
                    signature[name] = pointer_types[value.dtype]
                elif isinstance(value, float):
                    signature[name] = "fp32"
                else:
                    raise TypeError(f"Unexpected parameter {name}: {type(value)}")
            key = self.fn.__name__, tuple(signature.items()), tuple(constants.items()), tuple(options.items())
            if key not in launches:
                launches[key] = (self.fn, signature, constants, options, [])
            launches[key][-1].append(workload["name"])
        return capture

for name in ("_small", "_decode", "_merge", "_chunked", "_chunked_merge"):
    setattr(seed, name, Capture(getattr(seed, name)))

card = json.loads(card_file.read_text())
for workload in card["group"]:
    axes = workload["workload"]["axes"]
    batch, pages, count = axes["batch_size"], axes["num_pages"], axes["num_kv_indices"]
    def tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")
    seed.run(tensor((batch, 32, 128), torch.bfloat16),
             tensor((pages, 1, 8, 128), torch.bfloat16),
             tensor((pages, 1, 8, 128), torch.bfloat16),
             tensor((batch + 1,), torch.int32), tensor((count,), torch.int32),
             workload["workload"]["inputs"]["sm_scale"]["value"],
             tensor((batch, 32, 128), torch.bfloat16),
             tensor((batch, 32), torch.float32))

results = []
for fn, signature, constants, options, workloads in launches.values():
    result = compile(ASTSource(fn, signature, constexprs=constants),
                     target=GPUTarget("cuda", 100, 32), options=options)
    results.append({"kernel": fn.__name__, "signature": signature, "constants": constants,
                    "options": options, "workloads": workloads,
                    "shared_bytes": result.metadata.shared, "cubin_bytes": len(result.asm["cubin"])})
print(json.dumps(results, indent=2))
