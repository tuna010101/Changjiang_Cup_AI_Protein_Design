#!/usr/bin/env bash
# Poll until remote P1 releases the GPU, smoke-test CUDA, then run 34 x 10 ns.
# Does not start OpenMM while scripts/04 or scripts/15 still occupy the device.
set -euo pipefail

ROOT="/root/autodl-tmp/changjiang"
PORT="$ROOT/runs/portfolio_nov30"
PY="$ROOT/envs/openmm/bin/python"
MD_PY="$PORT/scripts/run_openmm_complex_md.py"
MANIFEST="$PORT/p1_md_openmm/md_manifest.tsv"
INPUTS="$PORT/p1_md_openmm/inputs"
OUT="$PORT/p1_md_openmm"
SMOKE="$PORT/p1_md_openmm/smoke"
LOG="$PORT/remote_md_openmm.log"
PIDFILE="$PORT/remote_md_after_p1.pid"
P1_DONE="$PORT/REMOTE_P1_DONE"
MD_DONE="$PORT/REMOTE_MD_DONE"

cd "$ROOT"
mkdir -p "$OUT" "$SMOKE"

if [ -f "$PIDFILE" ]; then
  old="$(tr -dc '0-9' < "$PIDFILE" || true)"
  if [ -n "${old}" ] && kill -0 "$old" 2>/dev/null; then
    echo "[MD-WAIT] already running pid=${old}"
    exit 0
  fi
fi
echo $$ > "$PIDFILE"

log() { echo "[MD-WAIT] $(date -Is) $*" | tee -a "$LOG"; }

gpu_idle() {
  if ps -ww -eo args | grep -E 'scripts/04_score_candidates\.py|scripts/15_score_chai1_local\.py' | grep -v grep >/dev/null; then
    return 1
  fi
  local free_mib
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -dc '0-9' || true)"
  [ -n "${free_mib}" ] && [ "${free_mib}" -gt 26624 ]
}

log "pid=$$ waiting for REMOTE_P1_DONE; OpenMM will not start while scoring holds the GPU"
while [ ! -f "$P1_DONE" ]; do
  sleep 30
done

log "REMOTE_P1_DONE present; confirming no scripts/04 or scripts/15 and free VRAM > 26 GiB"
until gpu_idle; do
  sleep 30
done

log "GPU idle; CUDA smoke on manifest row 1 for 0.05 ns"
LD_PRELOAD=/usr/local/cuda-12.8/lib64/libnvrtc.so.12 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  "$PY" -u "$MD_PY" \
    --manifest "$MANIFEST" \
    --inputs_dir "$INPUTS" \
    --out_dir "$SMOKE" \
    --prod_ns 0.05 \
    --smoke_only \
    --require_cuda >> "$LOG" 2>&1

smoke_csv="$SMOKE/md_summary.csv"
status="$(awk -F, 'NR==2 {print $3}' "$smoke_csv")"
platform="$(awk -F, 'NR==2 {print $4}' "$smoke_csv")"
if [ "$status" != "ok" ] || [[ "$platform" != CUDA* ]]; then
  log "smoke failed status=${status} platform=${platform}"
  exit 1
fi
log "smoke passed platform=${platform}; starting 40 x 10 ns"

LD_PRELOAD=/usr/local/cuda-12.8/lib64/libnvrtc.so.12 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  "$PY" -u "$MD_PY" \
    --manifest "$MANIFEST" \
    --inputs_dir "$INPUTS" \
    --out_dir "$OUT" \
    --prod_ns 10.0 >> "$LOG" 2>&1

echo "REMOTE_MD_DONE $(date -Is)" | tee "$MD_DONE" | tee -a "$LOG"
