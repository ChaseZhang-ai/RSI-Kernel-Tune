#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: bash prepare.sh SOL_DATASET_DIR KERNEL_212_BOARD_JSON" >&2
    exit 2
fi

dataset=$(realpath "$1")
board=$(realpath "$2")
current=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
cd "$(git -C "$current" rev-parse --show-toplevel)"

task=sol-rsi-fb-003
definition=FlashInfer-Bench/003_fused_add_rmsnorm_h7168
source_oracle="$dataset/$definition/reference.py"
test -s "$source_oracle"
# The KB lint derives terms from the basename. Name the exact copy for its operator.
oracle="$PWD/.artifacts/oracles/003_fused_add_rmsnorm_h7168.py"
mkdir -p "$(dirname "$oracle")"
cp "$source_oracle" "$oracle"

forge init "$task" --leaderboard sol-execbench --dataset "$dataset" \
    --definition "$definition" --workload 0-7 --sol-board "$board" --language triton \
    --init-kernel "$current/kernel.py" \
    --prior "$current/prior/B200_CAMPAIGN.json" \
    --prior "$current/prior/CAMPAIGN.md" \
    --prior "$current/prior/HARDWARE.md" \
    --prior "$current/prior/REFERENCE_NOTES.md" \
    --prior "$current/official-feedback.json" \
    --prior "$current/prior/baseline-b200.json"

task_dir="tasks/$task"
cp "$current/task.toml" "$task_dir/task.toml"
# forge run uses this shipped probe before it enables Nsight Compute channels.
cp src/rsi_kernel_tune/card_template/eval/ncu_probe.py "$task_dir/leaderboard/card/eval/"

# The benchmark's math reference is the source oracle. Each comparison job
# restores the archived seed in its fresh execution tree before using the same judge.
python3 - "$oracle" "$source_oracle" "$task_dir/leaderboard/card/loop.toml.example" <<'PY'
import json
import sys
from pathlib import Path

oracle, source_oracle, template = sys.argv[1:]
with Path(template).open("a") as loop:
    loop.write(f"\noracle = {json.dumps(oracle)}\n")
    loop.write(f"ref_source_paths = {json.dumps([source_oracle])}\n")
    loop.write('ref_name = "B200 full-coverage seed, official submission 106583"\n')
    loop.write('ref_mode = "cmd:cp prior/kernel.py kernel.py && python3 eval/bench.py --mode all"\n')
PY

forge prior build "$task_dir"
forge new "$task_dir" --dry-run
