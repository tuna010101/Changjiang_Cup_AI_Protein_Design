#!/usr/bin/env bash
# Evening seamless relay for machine 1 (RTX 5090).
# Stage 0 polls PID 4014781 by reading /proc only.
# This script never signals, renices, or kills that PID, its Mosaic-Boltz2
# Wide children, or gpu_pulse.py (PID 1136).
set -uo pipefail

ROOT="/root/autodl-tmp/changjiang"
cd "$ROOT"

WAIT_PID=4014781
PULSE_PID=1136
ESMFOLD_PY="$ROOT/envs/esmfold2_uv/bin/python"
MOSAIC_PY="$ROOT/tools/mosaic/.venv/bin/python"
SCORE="$ROOT/scripts/04b_score_esmfold2_official.py"
SCORE3="$ROOT/scripts/04_score_candidates.py"
WIDE_FASTA="$ROOT/runs/gen_mosaic_boltz2_wide/designs.fasta"
BINDCRAFT_CSV="/root/autodl-cloud/changjiang_sync/bindcraft_wide/mpnn_design_stats.csv"
LEADERBOARD="$ROOT/runs/master_leaderboard/master_ranked_v2.csv"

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

supervisor_alive() {
  [[ -r "/proc/${WAIT_PID}/cmdline" ]] || return 1
  local cmd
  cmd="$(tr '\0' ' ' < "/proc/${WAIT_PID}/cmdline" 2>/dev/null || true)"
  [[ "$cmd" == *"daytime_m1_supervisor.sh"* ]]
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
  log "${label} START official ESMFold2+ipSAE n=${n} fasta=${fasta} out_csv=${csv}"
  rc=0
  "$ESMFOLD_PY" "$SCORE" \
    --fasta "$fasta" \
    --out_dir "$out_dir" \
    --out_csv "$csv" || rc=$?
  log "${label} EXIT=${rc}"
  log "${label} sleep 15s for VRAM release. no signals."
  sleep 15
  wait_until_gpu_clear
  return 0
}

merge_evo_fasta() {
  local out="$ROOT/runs/esmfold2_directed_evo_all/evo_all_unique.fasta"
  mkdir -p "$ROOT/runs/esmfold2_directed_evo_all"
  OUT_FASTA="$out" python3 - <<'PY'
import os
from pathlib import Path

root = Path("/root/autodl-tmp/changjiang")
sources = [
    root / "runs/directed_evo_pilot/evo_pilot_top_for_esmfold2.fasta",
    root / "runs/directed_evo_boltz2/evo_boltz2_top_for_esmfold2.fasta",
    root / "runs/directed_evo_topclusters/evo_clusters_top_for_esmfold2.fasta",
    root / "runs/directed_evo_v2_clusters/evo_v2_top_for_esmfold2.fasta",
]
out = Path(os.environ["OUT_FASTA"])

def parse(path: Path):
    name = None
    buf = []
    items = []
    for line in path.read_text().splitlines():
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

records = []
seen_seq = {}
seen_id = set()
for src in sources:
    if not src.is_file() or src.stat().st_size == 0:
        print(f"[evo-merge] MISSING {src}")
        continue
    n_in = n_dup = 0
    for did, seq in parse(src):
        n_in += 1
        if not did or not seq:
            continue
        if seq in seen_seq:
            n_dup += 1
            continue
        oid = did
        k = 2
        while did in seen_id:
            did = f"{oid}__src{k}"
            k += 1
        seen_id.add(did)
        seen_seq[seq] = did
        records.append((did, seq))
    print(f"[evo-merge] {src.name} in={n_in} seq_dups={n_dup}")

out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w") as fh:
    for did, seq in records:
        fh.write(f">{did}\n{seq}\n")
print(f"[evo-merge] WROTE {out} unique={len(records)}")
PY
}

export_bindcraft_0cys() {
  local out="$ROOT/runs/esmfold2_bindcraft_wide/bindcraft_wide_0cys.fasta"
  mkdir -p "$ROOT/runs/esmfold2_bindcraft_wide"
  BINDCRAFT_CSV="$BINDCRAFT_CSV" OUT_FASTA="$out" python3 - <<'PY'
import csv
import os
from pathlib import Path

src = Path(os.environ["BINDCRAFT_CSV"])
out = Path(os.environ["OUT_FASTA"])
if not src.is_file() or src.stat().st_size == 0:
    print(f"[bindcraft-0cys] NO_CSV {src}")
    raise SystemExit(2)

rows = []
seen_seq = set()
seen_id = set()
n = n_cys = 0
with src.open(newline="") as fh:
    for row in csv.DictReader(fh):
        n += 1
        seq = "".join((row.get("Sequence") or "").split()).upper()
        did = (row.get("Design") or "").strip().split()[0]
        if not seq or not did:
            continue
        if "C" in seq:
            n_cys += 1
            continue
        if seq in seen_seq:
            continue
        oid = did
        k = 2
        while did in seen_id:
            did = f"{oid}__dup{k}"
            k += 1
        seen_seq.add(seq)
        seen_id.add(did)
        rows.append((did, seq))

if not rows:
    print(f"[bindcraft-0cys] NO_0CYS rows={n} with_C={n_cys}")
    raise SystemExit(2)

out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w") as fh:
    for did, seq in rows:
        fh.write(f">{did}\n{seq}\n")
print(f"[bindcraft-0cys] WROTE {out} unique_0cys={len(rows)} rows={n} with_C={n_cys}")
PY
}

export_leaderboard_top50() {
  local out="$ROOT/runs/orthogonal_master_v2_top50/top50.fasta"
  mkdir -p "$ROOT/runs/orthogonal_master_v2_top50"
  LEADERBOARD="$LEADERBOARD" OUT_FASTA="$out" python3 - <<'PY'
import csv
import os
from pathlib import Path

src = Path(os.environ["LEADERBOARD"])
out = Path(os.environ["OUT_FASTA"])
if not src.is_file() or src.stat().st_size == 0:
    print(f"[top50] MISSING {src}")
    raise SystemExit(2)

parsed = []
with src.open(newline="") as fh:
    for i, row in enumerate(csv.DictReader(fh)):
        seq = "".join((row.get("sequence") or row.get("Sequence") or "").split()).upper()
        did = (row.get("design_id") or row.get("Design") or row.get("id") or "").strip().split()[0]
        raw = (row.get("rank") or row.get("Rank") or "").strip()
        try:
            rank = int(float(raw))
        except ValueError:
            rank = i + 1
        if seq and did:
            parsed.append((rank, i, did, seq))
parsed.sort()

picked = []
seen_seq = set()
seen_id = set()
for rank, _i, did, seq in parsed:
    if seq in seen_seq:
        continue
    oid = did
    k = 2
    while did in seen_id:
        did = f"{oid}__r{rank}_{k}"
        k += 1
    seen_seq.add(seq)
    seen_id.add(did)
    picked.append((rank, did, seq))
    if len(picked) >= 50:
        break

if not picked:
    print(f"[top50] EMPTY {src}")
    raise SystemExit(2)

out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w") as fh:
    for rank, did, seq in picked:
        fh.write(f">{did} rank={rank}\n{seq}\n")
print(f"[top50] WROTE {out} n={len(picked)} from {src} rows={len(parsed)}")
PY
}

require_now() {
  local p="$1"
  if [[ ! -e "$p" ]]; then
    log "MISSING $p"
    exit 1
  fi
}

require_now "$ESMFOLD_PY"
require_now "$MOSAIC_PY"
require_now "$SCORE"
require_now "$SCORE3"

other=""
for proc_dir in /proc/[0-9]*; do
  pid="${proc_dir#/proc/}"
  [[ "$pid" == "$$" ]] && continue
  [[ -r "${proc_dir}/cmdline" ]] || continue
  if tr '\0' '\n' < "${proc_dir}/cmdline" 2>/dev/null | grep -qx "${ROOT}/scripts/evening_m1_chain.sh"; then
    other="$pid"
    break
  fi
done
if [[ -n "${other}" ]]; then
  log "another evening chain already running pid=${other}; this copy exits. supervisor untouched."
  exit 0
fi

log "evening chain pid=$$ start. poll PID ${WAIT_PID} every 30s via /proc. never signal it or pulse ${PULSE_PID}."
log "wide designs currently $(nseq "$WIDE_FASTA")/60"

while supervisor_alive; do
  log "PID ${WAIT_PID} alive state=$(awk '/^State:/{print $2}' "/proc/${WAIT_PID}/status" 2>/dev/null || echo '?') designs=$(nseq "$WIDE_FASTA")/60"
  sleep 30
done

log "PID ${WAIT_PID} is no longer daytime_m1_supervisor.sh. no signal was sent. designs=$(nseq "$WIDE_FASTA")/60"
log "sleep 15s, then confirm no GPU compute process except pulse pid=${PULSE_PID}."
sleep 15
wait_until_gpu_clear

log "STAGE 1 official ESMFold2+ipSAE mosaic-boltz2-wide -> runs/esmfold2_mosaic_boltz2_wide"
run_esmfold "STAGE 1" \
  "$WIDE_FASTA" \
  "$ROOT/runs/esmfold2_mosaic_boltz2_wide"

log "STAGE 2 merge directed-evolution elites, then official ESMFold2+ipSAE"
merge_evo_fasta || log "STAGE 2 merge EXIT=$?"
run_esmfold "STAGE 2" \
  "$ROOT/runs/esmfold2_directed_evo_all/evo_all_unique.fasta" \
  "$ROOT/runs/esmfold2_directed_evo_all"

log "STAGE 3 official ESMFold2+ipSAE rfd3 0-Cys -> runs/esmfold2_rfd3"
run_esmfold "STAGE 3" \
  "$ROOT/runs/gen_rfd3/rfd3_safe_0cys.fasta" \
  "$ROOT/runs/esmfold2_rfd3"

log "STAGE 4 official ESMFold2+ipSAE pxdesign batch1 rest360 -> runs/esmfold2_pxdesign_b1_rest360"
run_esmfold "STAGE 4" \
  "$ROOT/runs/gen_pxdesign/pxdesign_batch1_rest360.fasta" \
  "$ROOT/runs/esmfold2_pxdesign_b1_rest360"

log "STAGE 5a BindCraft Wide 0-Cys export if mpnn_design_stats.csv has designs"
bc_rc=0
export_bindcraft_0cys || bc_rc=$?
if [[ "$bc_rc" -eq 0 ]]; then
  run_esmfold "STAGE 5a" \
    "$ROOT/runs/esmfold2_bindcraft_wide/bindcraft_wide_0cys.fasta" \
    "$ROOT/runs/esmfold2_bindcraft_wide"
else
  log "STAGE 5a SKIP no 0-Cys BindCraft Wide export (rc=${bc_rc})"
fi

log "STAGE 5b orthogonal Protenix2025+Boltz-2 on master_ranked_v2.csv Top-50"
top_rc=0
export_leaderboard_top50 || top_rc=$?
top_fasta="$ROOT/runs/orthogonal_master_v2_top50/top50.fasta"
top_dir="$ROOT/runs/orthogonal_master_v2_top50"
if [[ "$top_rc" -eq 0 && -s "$top_fasta" ]]; then
  log "STAGE 5b START n=$(nseq "$top_fasta") models=protenix,boltz2"
  rc=0
  "$MOSAIC_PY" "$SCORE3" \
    --fasta "$top_fasta" \
    --models protenix,boltz2 \
    --out_dir "$top_dir" \
    --out_csv "$top_dir/orthogonal_summary.csv" || rc=$?
  log "STAGE 5b EXIT=${rc}"
  log "STAGE 5b sleep 15s for VRAM release. no signals."
  sleep 15
  wait_until_gpu_clear
else
  log "STAGE 5b SKIP master_ranked_v2.csv Top-50 unavailable (rc=${top_rc})"
fi

log "evening chain complete. pid=$$"
