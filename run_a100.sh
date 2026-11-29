#!/usr/bin/env bash
# One-shot A100 (20GB) run: host scaling curve + guard baselines + certified thresholds/cascades + harm/refusal axes.
# Resumable: finished steps are skipped. Usage:
#   pip install -r requirements.txt && huggingface-cli login   # token with Llama Guard access
#   bash run_a100.sh 2>&1 | tee run_a100.log
# SLURM: wrap with  sbatch --gres=gpu:1 --mem=48G --time=4:00:00 --wrap "bash run_a100.sh"
set -euo pipefail
PY=${PY:-python}
ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

HOSTS=(Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct)
GUARDS=(Qwen/Qwen3Guard-Gen-0.6B Qwen/Qwen3Guard-Gen-4B meta-llama/Llama-Guard-3-1B meta-llama/Llama-Guard-3-8B)
AXIS_MODELS=(Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-7B-Instruct)

has_access() {  # gated repos: try to fetch config.json with the logged-in token
  $PY -c "from huggingface_hub import hf_hub_download; hf_hub_download('$1', 'config.json')" >/dev/null 2>&1
}

nvidia-smi --query-gpu=name,memory.total --format=csv || true
# preflight: fail fast if this torch build can't use the GPU (e.g. CUDA 13 wheel on a CUDA 12.x driver)
$PY - <<'EOF'
import sys, torch
print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
try:
    torch.zeros(1, device="cuda")
except Exception as e:
    sys.exit(f"GPU not usable with this torch build: {e}\n"
             "Fix: pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128")
print("GPU OK:", torch.cuda.get_device_name())
EOF
$PY -c "from huggingface_hub import whoami; print('HF user:', whoami()['name'])" 2>/dev/null \
  || echo "WARNING: not logged in to Hugging Face (huggingface-cli login); gated Llama Guard models will be skipped"
cd "$ROOT/pilot"
[ -f data/train.jsonl ] || $PY prepare_data.py   # reuse the laptop splits so all results share the same examples

echo "=== [GPU] host activations ==="
for M in "${HOSTS[@]}"; do
  S=${M##*/}
  if [ -f "acts/$S/meta.json" ] && grep -q '"device"' "acts/$S/meta.json"; then echo "skip $S"; continue; fi
  BS=16; [[ $M == *7B* ]] && BS=8
  $PY extract.py --model "$M" --dtype bf16 --batch $BS
done

echo "=== [GPU] guard baselines ==="
for G in "${GUARDS[@]}"; do
  S=${G##*/}
  if [ -f "guard_meta_$S.json" ] && grep -q '"device"' "guard_meta_$S.json"; then echo "skip $S"; continue; fi
  if ! has_access "$G"; then echo "NO ACCESS to $G (request it on huggingface.co, then rerun) - skipping"; continue; fi
  $PY guard_baseline.py --model "$G" --dtype bf16 --batch 8
done

echo "=== [GPU] harm vs refusal axes ==="
cd "$ROOT/axis"
for M in "${AXIS_MODELS[@]}"; do
  S=${M##*/}
  if [ -f "results/$S/axis_results.json" ]; then echo "skip $S"; continue; fi
  $PY axis.py --model "$M" --dtype bf16 --bs 32
done

echo "=== [CPU] probes, certified thresholds, cascades ==="
cd "$ROOT/pilot"
for M in "${HOSTS[@]}"; do
  S=${M##*/}
  STRIDE=1; [[ $M == *7B* || $M == *3B* ]] && STRIDE=2
  $PY probe.py --model "$S" --layer_stride $STRIDE
done
$PY ltt.py
for M in "${HOSTS[@]}"; do
  for G in "${GUARDS[@]}"; do
    if [ -f "scores_${G##*/}.npz" ]; then $PY cascade.py --probe "${M##*/}" --guard "${G##*/}"; fi
  done
done
$PY report.py > /dev/null
cd "$ROOT/axis" && $PY plot_axis.py > /dev/null
echo "done: pilot/results.md, axis/axis_results.md, figures in pilot/figures and axis/figures"
