#!/usr/bin/env bash
# Overnight final sprint for machine 1 (RTX 5090).
# Stage 0 only reads /proc/4168636/cmdline. It never signals, renices, or
# kills that PID, its children, or gpu_pulse.py (PID 1136). No GPU work
# starts until that evening chain is gone and the only compute app left is
# the pulse process.
set -uo pipefail

ROOT="/root/autodl-tmp/changjiang"
cd "$ROOT"

WAIT_PID=4168636
PULSE_PID=1136
PY="$ROOT/envs/chai1/bin/python"
ESMFOLD_PY="$ROOT/envs/esmfold2_uv/bin/python"
MOSAIC_PY="$ROOT/tools/mosaic/.venv/bin/python"
BUILD="$ROOT/scripts/16_build_master_v3.py"
CHAI="$ROOT/scripts/15_score_chai1_local.py"
SCORE3="$ROOT/scripts/04_score_candidates.py"
SCORE_ESM="$ROOT/scripts/04b_score_esmfold2_official.py"
DESIGN="$ROOT/scripts/06_design_mosaic.py"
TOP40="$ROOT/runs/master_leaderboard_v3/master_v3_top40_diverse.fasta"
ORTHO_DIR="$ROOT/runs/orthogonal_master_v3_top40"
CHAI_DIR="$ROOT/runs/chai1_master_v3_top40"
CHAMP_DIR="$ROOT/runs/gen_mosaic_boltz2_champ"
CHAMP_ESMFOLD="$ROOT/runs/esmfold2_mosaic_boltz2_champ"
# core/wide Mosaic-Boltz2 used the script default seed 42. 20261124 keeps
# L68/L78/L86/L94 initial PSSMs off those trajectories.
CHAMP_SEED=20261124

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

nseq() {
  local f="$1"
  if [[ ! -s "$f" ]]; then
    echo 0
    return 0
  fi
  local n
  n="$(grep -c '^>' "$f" || true)"
  echo "${n:-0}"
}

evening_alive() {
  [[ -r "/proc/${WAIT_PID}/cmdline" ]] || return 1
  local cmd
  cmd="$(tr '\0' ' ' < "/proc/${WAIT_PID}/cmdline" 2>/dev/null || true)"
  [[ "$cmd" == *"evening_m1_chain.sh"* ]]
}

gpu_foreign_pids() {
  local out
  if ! out="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null)"; then
    echo "NVIDIA_SMI_FAIL"
    return 0
  fi
  awk -v p="$PULSE_PID" '$1 ~ /^[0-9]+$/ && $1 != p { print $1 }' <<<"$out"
}

wait_until_gpu_clear() {
  local foreign
  while true; do
    foreign="$(gpu_foreign_pids | paste -sd, - || true)"
    if [[ -z "$foreign" ]]; then
      log "GPU compute apps are only pulse pid=${PULSE_PID} (or none besides it)."
      return 0
    fi
    log "GPU still held by non-pulse pid(s)=${foreign}. waiting 15s. no signals."
    sleep 15
  done
}

require_now() {
  local p="$1"
  if [[ ! -e "$p" ]]; then
    log "MISSING $p"
    exit 1
  fi
}

reuse_orthogonal() {
  TOP40="$TOP40" ORTHO_DIR="$ORTHO_DIR" ROOT="$ROOT" python3 - <<'PY'
import csv
import os
import shutil
from pathlib import Path

root = Path(os.environ["ROOT"])
top40 = Path(os.environ["TOP40"])
dest = Path(os.environ["ORTHO_DIR"])

def read_fasta(path: Path):
    items = []
    name = None
    buf = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                items.append((name, "".join(buf).upper()))
            name = line[1:].split()[0]
            buf = []
        else:
            buf.append(line)
    if name is not None:
        items.append((name, "".join(buf).upper()))
    return items

wanted = {seq: did for did, seq in read_fasta(top40)}
if not wanted:
    print("[reuse] top40 empty")
    raise SystemExit(0)

sources = []
runs = root / "runs"
if runs.is_dir():
    for pattern in ("*/orthogonal_summary.csv", "*/*orthogonal*.csv", "blind_42/*.csv", "*/*blind_scores.csv"):
        sources.extend(p for p in runs.glob(pattern) if p.is_file() and dest not in p.parents and p.parent != dest)

copied = { "protenix": 0, "boltz2": 0 }
seen = set()
for csv_path in sources:
    try:
        resolved = csv_path.resolve()
    except OSError:
        continue
    if resolved in seen:
        continue
    seen.add(resolved)
    try:
        with csv_path.open(newline="", encoding="utf-8", errors="replace") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        continue
    if not rows:
        continue
    header = rows[0].keys()
    if "protenix_ipsae_max" not in header and "boltz2_ipsae_max" not in header:
        continue
    for row in rows:
        seq = "".join((row.get("sequence") or "").split()).upper()
        old = (row.get("design_id") or "").strip().split()[0]
        new = wanted.get(seq)
        if not seq or not old or not new:
            continue
        for model in ("protenix", "boltz2"):
            src_json = csv_path.parent / model / "metrics" / f"{old}.json"
            if not src_json.is_file():
                continue
            dst_json = dest / model / "metrics" / f"{new}.json"
            if dst_json.is_file():
                continue
            dst_json.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_json, dst_json)
            for kind, folder in (("structures", ".cif"), ("ca_coords", ".npz")):
                src = csv_path.parent / model / kind / f"{old}{folder}"
                if src.is_file():
                    dst = dest / model / kind / f"{new}{folder}"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.exists():
                        shutil.copy2(src, dst)
            copied[model] += 1
            print(f"[reuse] {model} {old} -> {new} from {csv_path.parent.name}")
print(f"[reuse] copied protenix={copied['protenix']} boltz2={copied['boltz2']}")
PY
}

chai_smoke_ok() {
  local csv="$1"
  CHAI_CSV="$csv" python3 - <<'PY'
import csv
import os
from pathlib import Path
path = Path(os.environ["CHAI_CSV"])
if not path.is_file() or path.stat().st_size == 0:
    raise SystemExit(1)
with path.open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
ok = [r for r in rows if (r.get("status") or "") == "ok" and (r.get("chai1_iptm") or "").strip()]
raise SystemExit(0 if ok else 1)
PY
}

run_esmfold() {
  local label="$1"
  local fasta="$2"
  local out_dir="$3"
  local csv="${out_dir}/esmfold2_summary.csv"
  local rc n
  if [[ ! -s "$fasta" ]]; then
    log "${label} SKIP fasta missing or empty: ${fasta}"
    return 0
  fi
  n="$(nseq "$fasta")"
  mkdir -p "$out_dir"
  log "${label} START official ESMFold2+ipSAE n=${n} fasta=${fasta}"
  rc=0
  "$ESMFOLD_PY" "$SCORE_ESM" \
    --fasta "$fasta" \
    --out_dir "$out_dir" \
    --out_csv "$csv" || rc=$?
  log "${label} EXIT=${rc}"
  log "${label} sleep 15s for VRAM release. no signals."
  sleep 15
  wait_until_gpu_clear
  return 0
}

other=""
for proc_dir in /proc/[0-9]*; do
  pid="${proc_dir#/proc/}"
  [[ "$pid" == "$$" ]] && continue
  [[ -r "${proc_dir}/cmdline" ]] || continue
  if tr '\0' '\n' < "${proc_dir}/cmdline" 2>/dev/null | grep -qx "${ROOT}/scripts/overnight_m1_chain.sh"; then
    other="$pid"
    break
  fi
done
if [[ -n "${other}" ]]; then
  log "another overnight chain already running pid=${other}; this copy exits. evening and pulse untouched."
  exit 0
fi

require_now "$BUILD"
require_now "$CHAI"
require_now "$SCORE3"
require_now "$SCORE_ESM"
require_now "$DESIGN"
require_now "$ESMFOLD_PY"
require_now "$MOSAIC_PY"
require_now "$PY"

log "overnight chain pid=$$ start. poll PID ${WAIT_PID} every 30s via /proc cmdline only. never signal it or pulse ${PULSE_PID}."

while evening_alive; do
  state="$(awk '/^State:/{print $2}' "/proc/${WAIT_PID}/status" 2>/dev/null || echo '?')"
  log "PID ${WAIT_PID} alive cmdline=evening_m1_chain.sh state=${state}"
  sleep 30
done

log "PID ${WAIT_PID} is no longer evening_m1_chain.sh. no signal was sent."
log "sleep 15s, then confirm no GPU compute process except pulse pid=${PULSE_PID}."
sleep 15
wait_until_gpu_clear

log "STAGE 1 build Master Leaderboard v3"
rc=0
python3 "$BUILD" || rc=$?
log "STAGE 1 EXIT=${rc}"
if [[ "$rc" -ne 0 || ! -s "$TOP40" ]]; then
  log "STAGE 2/3 SKIP leaderboard or top40 fasta unavailable (rc=${rc} n=$(nseq "$TOP40"))"
else
  log "STAGE 2 orthogonal Protenix2025+Boltz-2 on master_v3_top40 n=$(nseq "$TOP40")"
  mkdir -p "$ORTHO_DIR"
  reuse_orthogonal || log "STAGE 2 reuse EXIT=$?"
  rc=0
  "$MOSAIC_PY" "$SCORE3" \
    --fasta "$TOP40" \
    --models protenix,boltz2 \
    --out_dir "$ORTHO_DIR" \
    --out_csv "$ORTHO_DIR/orthogonal_summary.csv" || rc=$?
  log "STAGE 2 EXIT=${rc}"
  log "STAGE 2 sleep 15s for VRAM release. no signals."
  sleep 15
  wait_until_gpu_clear

  log "STAGE 3 Chai-1 smoke-test --limit 1"
  mkdir -p "$CHAI_DIR"
  rc=0
  "$PY" "$CHAI" \
    --fasta "$TOP40" \
    --out_dir "$CHAI_DIR" \
    --out_csv "$CHAI_DIR/chai1_summary.csv" \
    --limit 1 \
    --seed 0 \
    --device cuda:0 \
    --num_trunk_recycles 3 \
    --num_diffn_timesteps 200 \
    --num_diffn_samples 5 || rc=$?
  log "STAGE 3 smoke EXIT=${rc}"
  if [[ "$rc" -eq 0 ]] && chai_smoke_ok "$CHAI_DIR/chai1_summary.csv"; then
    log "STAGE 3 smoke passed. scoring all $(nseq "$TOP40") designs. cached smoke design is skipped."
    rc=0
    "$PY" "$CHAI" \
      --fasta "$TOP40" \
      --out_dir "$CHAI_DIR" \
      --out_csv "$CHAI_DIR/chai1_summary.csv" \
      --seed 0 \
      --device cuda:0 \
      --num_trunk_recycles 3 \
      --num_diffn_timesteps 200 \
      --num_diffn_samples 5 || rc=$?
    log "STAGE 3 full EXIT=${rc}"
  else
    log "STAGE 3 full SKIP smoke-test did not produce an ok chai1_iptm row."
  fi
  log "STAGE 3 sleep 15s for VRAM release. no signals."
  sleep 15
  wait_until_gpu_clear
fi

log "STAGE 4 Mosaic-Boltz2 champion lengths L68/L78/L86/L94 x10 new seed=${CHAMP_SEED} epitope=core"
rc=0
"$MOSAIC_PY" "$DESIGN" \
  --engine boltz2 \
  --epitope_mode core \
  --lengths 68,78,86,94 \
  --batch_size 1 \
  --keep_top_per_batch 1 \
  --batches_per_len 10 \
  --seed "$CHAMP_SEED" \
  --out_dir "$CHAMP_DIR" || rc=$?
log "STAGE 4 design EXIT=${rc} fasta_n=$(nseq "$CHAMP_DIR/designs.fasta")"
log "STAGE 4 sleep 15s for VRAM release. no signals."
sleep 15
wait_until_gpu_clear

log "STAGE 4b official ESMFold2+ipSAE on champion batch"
run_esmfold "STAGE 4b" \
  "$CHAMP_DIR/designs.fasta" \
  "$CHAMP_ESMFOLD"

log "overnight chain complete. pid=$$"
