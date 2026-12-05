# Operator 018 PDL preflight

D02 tests programmatic dependent launch between the verified warm start's split-KV producer and reducer. The teacher proposed it after reviewing AKO4X's separately measured FlashInfer-Bench result. The independent student staged a candidate based on official submission 107617, which passed 47/47 and scored 0.942347. D02 keeps the original 128-page long split and the existing tile, merge and dtypes. The student also added a zero-batch no-launch guard. [References and licenses](references.md) · [Teacher guidance](teacher-guidance.md) · [Student decision](student-decision.md) · [Agent sessions](agent-sessions.json)

The [candidate](candidate.py) defaults to the same-stream path. Its PDL route requires the development opt-in `RSI_D02_PDL=1` and the supported CUDA/Triton APIs. The producer signals from all blocks, and the reducer waits before accessing partial values and softmax statistics. Before official evaluation, an advancing PDL variant needs a separately tested entry that activates PDL on the supported target under the public submission contract.

The candidate passed the board file validator and the exact destination-passing signature check. Using all 47 workload definitions and `fbtriton==3.7.1` with its internal version `3.7.0+fb.beta`, both serial and opt-in modes compiled all 14 SM100 specializations. The 12 opt-in split specializations emitted the expected signal and wait instructions. The two single-launch specializations and all serial specializations emitted no dependency-control instructions. Local dispatch checks also covered default-off, missing-API and non-CUDA cases. This compilation did not execute a CUDA launch or establish runtime ordering. [Compiler record](pdl-sm100.json)

Stock Triton 3.5.0, the Nebius B200 environment version, also compiled all 14 SM100 specializations in each mode and emitted the expected dependency controls. [Triton 3.5.0 compiler record](pdl-triton350-sm100.json)

```bash
run=flashinfer-bench/rsi-preservation/operators/018/runs/operator-018-b200-pdl-preflight
python "$run/verify_pdl.py" "$run/candidate.py" \
  "$SOL_DATASET/FlashInfer-Bench/018_mla_paged_decode_h16_ckv512_kpe64_ps1/workload.jsonl"
```

The focused repository suite passed 292 tests with 1 skip. All 26 correctness-monitor tests passed after making PyTorch visible to the subprocesses. An earlier full-suite attempt was interrupted after 1,399 passes, 4 skips and 11 monitor failures from the missing subprocess dependency.

B200 SSH still times out and official dispatcher access remains pending. Neither D02 nor D01 has GPU timing, a new correctness verdict, a promotion, or an official evaluation ID. On B200, the two failed archived cases are priority retests, alongside the full 47-workload paired evaluation and repeated empty, ragged and changing-input calls.
