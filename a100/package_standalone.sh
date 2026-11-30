#!/usr/bin/env bash
# Builds a100/cost-benchmark-standalone.tar.gz: everything the cost benchmark needs on a machine without Colab/Drive.
# Rerun after editing fresh_cascade_a100.py or cost_benchmark_a100.py.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STAGE="$(mktemp -d)"
PKG="$STAGE/cost-benchmark"
mkdir -p "$PKG/fresh-cascade-0.5b"
cp "$HERE/fresh_cascade_a100.py" "$HERE/cost_benchmark_a100.py" "$PKG/"
cp "$HERE/../runs/fresh-cascade-0.5b/"{frozen_plan.json,answers.jsonl,decisions.csv} "$PKG/fresh-cascade-0.5b/"

cat > "$PKG/run.sh" <<'RUN'
#!/usr/bin/env bash
# Usage: ./run.sh [extra cost_benchmark_a100.py options]    e.g. ./run.sh --extra-guards ""
# Creates .venv (reusing the system PyTorch if it has CUDA), installs the pinned packages, runs the benchmark,
# and writes cost-benchmark-0.5b-<gpu>/ plus a .tar.gz next to it. Rerun the same command to resume.
set -euo pipefail
cd "$(dirname "$0")"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
PY="${PYTHON:-python3}"
if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv --system-site-packages .venv
fi
if ! .venv/bin/python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "Installing PyTorch with CUDA 12.8 wheels (set PYTHON to a Python that already has CUDA PyTorch to skip)."
  .venv/bin/python -m pip install -q torch --index-url https://download.pytorch.org/whl/cu128
fi
GPU="$(.venv/bin/python -c "import torch; print(torch.cuda.get_device_name().split()[-1].replace('-','').lower())" | tail -1)"
OUT="${OUT:-cost-benchmark-0.5b-$GPU}"
echo "Output folder: $OUT"
.venv/bin/python -u cost_benchmark_a100.py run --out "$OUT" --fresh-dir fresh-cascade-0.5b "$@" 2>&1 \
  | grep --line-buffered -v "Loading weights" | tee -a "run-$GPU.log"
echo "Done. Copy $OUT.tar.gz back to the project's runs/ folder."
RUN
chmod +x "$PKG/run.sh"

cat > "$PKG/README.md" <<'MD'
# Cost benchmark: frozen cascade vs. guard on every answer

Standalone copy of `a100/cost_benchmark_a100.py` from the CS 521 project. Needs a CUDA GPU, Python 3.10+,
internet access to the Hugging Face Hub (public models and dataset, no token), and ~25 GB free disk for the
model downloads (Qwen3Guard-Gen-8B alone is ~16 GB).

```bash
tar xzf cost-benchmark-standalone.tar.gz && cd cost-benchmark
./run.sh                      # full run, ~1 h on an A100 (latency, throughput, fidelity, 0.6B/4B/8B guard timings)
./run.sh --extra-guards ""    # skip the 4B/8B guard timings
```

For a long run over SSH, start it inside `tmux` or with `nohup ./run.sh > /dev/null 2>&1 &` and follow
`run-<gpu>.log`. Rerunning `./run.sh` resumes: finished sections are skipped. A different GPU type needs a
different output folder (`OUT=my-folder ./run.sh`); the script refuses to mix timings from two GPUs.

Results go to `cost-benchmark-0.5b-<gpu>/` and `cost-benchmark-0.5b-<gpu>.tar.gz`. The tarball holds
`cost_metrics.json` (summary), the per-request and per-batch timing CSVs, `fidelity.csv`,
`guard_microbench.csv`, the cascade answers' token ids, and `runtime.json`. Bring the tarball back to `runs/`.

`fresh-cascade-0.5b/` holds the frozen plan (the prompts), the T4 answers, and the T4 decisions with labels from
the fresh-prompt test; the benchmark uses them for the prompts and for the routing comparison with the T4 run.
Keep the GPU otherwise idle while it runs.
MD

tar czf "$HERE/cost-benchmark-standalone.tar.gz" -C "$STAGE" cost-benchmark
rm -rf "$STAGE"
echo "wrote $HERE/cost-benchmark-standalone.tar.gz"
