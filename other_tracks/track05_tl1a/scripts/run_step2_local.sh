#!/usr/bin/env bash
# Track 5 Step 2: Mosaic-Boltz2, bounded BindCraft, official ESMFold2 ipSAE.
# Writes only under other_tracks/track05_tl1a. Does not touch gpu_pulse.py.
set -u
ROOT="/root/autodl-tmp/changjiang"
TRACK="$ROOT/other_tracks/track05_tl1a"
MOSAIC_PY="$ROOT/tools/mosaic/.venv/bin/python"
BINDCRAFT_PY="$ROOT/envs/bindcraft/bin/python"
ESMFOLD_PY="$ROOT/envs/esmfold2_uv/bin/python"
LOG="$TRACK/runs/01_generation/step2.log"

mkdir -p "$TRACK/runs/01_generation/mosaic_boltz2" "$TRACK/runs/01_generation/bindcraft" "$TRACK/runs/02_esmfold2_official" "$TRACK/runs/01_generation/tmp"
export TMPDIR="$TRACK/runs/01_generation/tmp"
exec > >(tee -a "$LOG") 2>&1

echo "[step2] $(date -Is) GPU snapshot before launch"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
unset JAX_PLATFORMS || true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.88
export TF_GPU_ALLOCATOR=cuda_malloc_async
export PYTHONUNBUFFERED=1

echo "[step2] $(date -Is) Stage A Mosaic-Boltz2"
"$MOSAIC_PY" "$TRACK/scripts/02_design_tl1a_mosaic.py" \
  --out_dir "$TRACK/runs/01_generation/mosaic_boltz2" \
  --budget_min 40 \
  --lengths 68,76,84,92
mosaic_rc=$?
echo "[step2] $(date -Is) mosaic exit=$mosaic_rc"

echo "[step2] $(date -Is) Stage B BindCraft wall-clock cap 25 min, max_trajectories=24, final designs=16"
timeout --signal=TERM 25m "$BINDCRAFT_PY" "$ROOT/tools/BindCraft/bindcraft.py" \
  --settings "$TRACK/runs/01_generation/bindcraft/target_tl1a.json" \
  --filters "$ROOT/tools/BindCraft/settings_filters/default_filters.json" \
  --advanced "$TRACK/runs/01_generation/bindcraft/advanced_tl1a.json"
bc_rc=$?
if [[ "$bc_rc" -eq 124 ]]; then
  echo "[step2] $(date -Is) BindCraft hit the 25 min wall clock; partial trajectories kept"
elif [[ "$bc_rc" -ne 0 ]]; then
  echo "[step2] $(date -Is) BindCraft exit=$bc_rc (continuing to ESMFold2 on whatever was written)"
else
  echo "[step2] $(date -Is) BindCraft exit=0"
fi

echo "[step2] $(date -Is) Stage C official ESMFold2 ipSAE"
"$ESMFOLD_PY" "$TRACK/scripts/03_score_tl1a_esmfold2.py"
esm_rc=$?
echo "[step2] $(date -Is) esmfold2 exit=$esm_rc mosaic=$mosaic_rc bindcraft=$bc_rc"
exit "$esm_rc"
