"""Smoke all GEMM dispatches, including operand and accumulator slot reuse."""

import gemm_smoke


if __name__ == "__main__":
    gemm_smoke.EXPORT_SHA256 = "5e8f961d3239ff5a40eb914be3de471dc7db5f37ab4272419bc96fef0ef3eb19"
    try:
        gemm_smoke.main()
    except AssertionError as failure:
        print(failure)
        print("PROBE FAIL max_diff=n/a")
        raise
