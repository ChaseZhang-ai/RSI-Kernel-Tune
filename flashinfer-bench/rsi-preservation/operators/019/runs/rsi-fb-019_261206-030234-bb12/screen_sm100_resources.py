"""Compare cubin resources for a locked-control prefill signature without using a GPU."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

repository=Path.cwd()
sys.path.insert(0,str(repository/"flashinfer-bench/rsi-preservation/operators/019/runs/2026-12-05-bootstrap"))
sys.modules["torch"]=ModuleType("torch")
from check_sm100 import KernelLaunch, TensorArgument

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    args = parser.parse_args()
    spec=importlib.util.spec_from_file_location("kernel", args.kernel)
    kernel=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    cases={}
    launch=KernelLaunch(kernel._tiled_attention,cases)
    for rows,keys,warps in ((32,32,4),(32,64,4),(64,32,4),(64,32,8),(64,64,8)):
        for stages in (1,2):
            launch.record(*(TensorArgument("bf16") for _ in range(4)),
                          *(TensorArgument("i32") for _ in range(3)),
                          TensorArgument("bf16"),TensorArgument("fp32"),
                          0.06,3,4,rows,keys,1,num_warps=warps,num_stages=stages)
    cuobjdump=Path(triton.__file__).parent/"backends/nvidia/bin/cuobjdump"
    with TemporaryDirectory() as temporary:
        file=Path(temporary)/"attention.cubin"
        for (_,sig,constants,warps,stages),(fn,attrs) in cases.items():
            info={"rows":dict(constants)["ROWS"],"keys":dict(constants)["KEYS"],
                  "warps":warps,"stages":stages,"triton":triton.__version__}
            try:
                comp=triton.compile(ASTSource(fn,dict(sig),dict(constants),attrs=attrs),
                                    target=GPUTarget("cuda",100,32),
                                    options={"num_warps":warps,"num_stages":stages})
                file.write_bytes(comp.asm["cubin"])
                resource=subprocess.check_output([cuobjdump,"--dump-resource-usage",file],text=True)
                info.update(shared=comp.metadata.shared,resource=dict(re.findall(r"(REG|STACK|LOCAL):(\d+)",resource)))
            except Exception as error:
                info["error"]=str(error).replace(str(Path(__file__).parent.resolve()),"<probe>")
            print(json.dumps(info),flush=True)

if __name__ == "__main__":
    main()
