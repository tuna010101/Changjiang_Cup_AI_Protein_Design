#!/usr/bin/env bash
# Daytime Machine-1 supervisor.
#
# Iron rule: NEVER signal PID 3910634 (Mosaic-Boltz2 core), and NEVER signal
# its parent 3815010 while 3910634 is still the live core job. Both processes
# share PGID/SID 3815010, so this script only ever signals one positive PID
# (kill -s TERM -- <pid>). It never uses a negative process-group id, never
# uses pkill/killall, and never signals gpu_pulse PID 1136.
#
# Phase A: poll 3910634 every 30s. After it exits on its own, let overnight
# STAGE 3a (official ESMFold2 on gen_mosaic_boltz2) finish, then stop 3815010
# before STAGE 3b (Mosaic-Protenix2025 wide). If that wide job is already up,
# SIGTERM only that protenix process.
# Phase B: official ESMFold2 + ipSAE on every on-disk pool that is not yet scored.
# Phase C: if Mosaic-Boltz2 official ipSAE>=0.70 rate is >=20%, start
# Mosaic-Boltz2 wide; otherwise score the library Top-50 with the full
# esmfold2+protenix+boltz2 trio. No idle minute between those GPU jobs.

set -uo pipefail

ROOT="/root/autodl-tmp/changjiang"
cd "$ROOT"

MOSAIC_PID=3910634
PARENT_PID=3815010
PULSE_PID=1136

MOSAIC_PY="$ROOT/tools/mosaic/.venv/bin/python"
ESMFOLD_PY="$ROOT/envs/esmfold2_uv/bin/python"
SCORE="$ROOT/scripts/04b_score_esmfold2_official.py"
SCORE3="$ROOT/scripts/04_score_candidates.py"
DESIGN="$ROOT/scripts/06_design_mosaic.py"
CHAIN_LOG="$ROOT/runs/overnight_m1_chain.log"
PIDFILE="$ROOT/runs/daytime_m1_supervisor.pid"

PROTECTED_CORE_MARK="--epitope_mode core"
CORE_OUT="runs/gen_mosaic_boltz2"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

nseq() {
  local f="$1" n
  if [[ ! -s "$f" ]]; then
    echo 0
    return 0
  fi
  n="$(grep -c '^>' "$f" 2>/dev/null || true)"
  echo "${n:-0}"
}

proc_cmd() {
  local pid="$1"
  if [[ -r "/proc/${pid}/cmdline" ]]; then
    tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true
    return 0
  fi
  ps -ww -p "$pid" -o args= 2>/dev/null || true
}

mosaic_alive() {
  local cmd
  cmd="$(proc_cmd "$MOSAIC_PID")"
  [[ -n "$cmd" ]] || return 1
  [[ "$cmd" == *"06_design_mosaic.py"* ]] || return 1
  [[ "$cmd" == *"--engine boltz2"* ]] || return 1
  [[ "$cmd" == *"$PROTECTED_CORE_MARK"* ]] || return 1
  [[ "$cmd" == *"$CORE_OUT"* ]] || return 1
  [[ "$cmd" != *"gen_mosaic_boltz2_wide"* ]] || return 1
  return 0
}

parent_alive() {
  local cmd
  cmd="$(proc_cmd "$PARENT_PID")"
  [[ "$cmd" == *"overnight_m1_chain.sh"* ]]
}

# Refuse any signal that could hit the live core job or the shared process group.
safe_term() {
  local pid="$1"
  local reason="$2"
  local expect="$3"
  local cmd

  if [[ ! "$pid" =~ ^[0-9]+$ ]]; then
    log "REFUSE signal: pid '$pid' is not a single positive integer ($reason)"
    return 1
  fi
  if [[ "$pid" == "$MOSAIC_PID" || "$pid" == "$PULSE_PID" ]]; then
    log "REFUSE signal to protected pid $pid ($reason)"
    return 1
  fi
  if mosaic_alive; then
    log "REFUSE signal to $pid while Mosaic-Boltz2 $MOSAIC_PID is alive ($reason)"
    return 1
  fi
  cmd="$(proc_cmd "$pid")"
  if [[ -z "$cmd" ]]; then
    log "pid $pid already exited ($reason)"
    return 0
  fi
  if [[ "$cmd" == *"06_design_mosaic.py"* && "$cmd" == *"--engine boltz2"* && "$cmd" == *"$PROTECTED_CORE_MARK"* ]]; then
    log "REFUSE signal: cmdline is Mosaic-Boltz2 core ($pid)"
    return 1
  fi
  case "$expect" in
    parent)
      [[ "$cmd" == *"overnight_m1_chain.sh"* ]] || {
        log "REFUSE parent signal: cmdline mismatch for $pid"
        return 1
      }
      if find_stage3a_pid >/dev/null; then
        log "REFUSE parent signal while STAGE 3a ESMFold2 is still running"
        return 1
      fi
      ;;
    protenix_wide)
      [[ "$cmd" == *"06_design_mosaic.py"* ]] || {
        log "REFUSE protenix signal: not design script ($pid)"
        return 1
      }
      [[ "$cmd" == *"--engine protenix"* && "$cmd" == *"--epitope_mode wide"* && "$cmd" == *"gen_mosaic_protenix_wide"* ]] || {
        log "REFUSE protenix signal: cmdline is not Mosaic-Protenix2025 wide ($pid)"
        return 1
      }
      ;;
    *)
      log "REFUSE signal: unknown expect '$expect'"
      return 1
      ;;
  esac
  log "SIGTERM pid=$pid expect=$expect reason=$reason"
  kill -s TERM -- "$pid"
}

each_pid_cmd() {
  local pid cmd
  for pid in /proc/[0-9]*; do
    pid="${pid#/proc/}"
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    [[ "$pid" == "$MOSAIC_PID" || "$pid" == "$PULSE_PID" || "$pid" == "$$" ]] && continue
    [[ -r "/proc/${pid}/cmdline" ]] || continue
    cmd="$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)"
    [[ -n "$cmd" ]] || continue
    printf '%s\t%s\n' "$pid" "$cmd"
  done
}

find_stage3a_pid() {
  local pid cmd
  while IFS=$'\t' read -r pid cmd; do
    if [[ "$cmd" == *"04b_score_esmfold2_official.py"* && "$cmd" == *"esmfold2_mosaic_boltz2"* ]]; then
      echo "$pid"
      return 0
    fi
  done < <(each_pid_cmd)
  return 1
}

find_protenix_wide_pid() {
  local pid cmd
  while IFS=$'\t' read -r pid cmd; do
    if [[ "$cmd" == *"06_design_mosaic.py"* && "$cmd" == *"--engine protenix"* && "$cmd" == *"--epitope_mode wide"* && "$cmd" == *"gen_mosaic_protenix_wide"* ]]; then
      echo "$pid"
      return 0
    fi
  done < <(each_pid_cmd)
  return 1
}

stop_protenix_wide() {
  local pid i
  pid="$(find_protenix_wide_pid || true)"
  [[ -n "$pid" ]] || return 0
  safe_term "$pid" "stop Mosaic-Protenix2025 wide" protenix_wide || return 1
  for i in 1 2 3 4 5 6; do
    if [[ -z "$(proc_cmd "$pid")" ]]; then
      log "protenix wide pid=$pid exited after SIGTERM"
      return 0
    fi
    sleep 5
  done
  if [[ -n "$(find_protenix_wide_pid || true)" && "$(find_protenix_wide_pid || true)" == "$pid" ]]; then
    if mosaic_alive; then
      log "REFUSE SIGKILL: mosaic became alive again"
      return 1
    fi
    log "SIGKILL pid=$pid after SIGTERM was ignored (protenix wide only)"
    kill -s KILL -- "$pid"
  fi
}

csv_rows() {
  local csv="$1"
  if [[ ! -s "$csv" ]]; then
    echo 0
    return 0
  fi
  local n
  n="$(wc -l < "$csv")"
  if [[ "$n" -le 1 ]]; then
    echo 0
  else
    echo $((n - 1))
  fi
}

metrics_complete() {
  local out_dir="$1"
  local fasta="$2"
  local metric_dir="$out_dir/esmfold2/metrics"
  local need have
  [[ -d "$metric_dir" ]] || return 1
  need="$(nseq "$fasta")"
  [[ "$need" -gt 0 ]] || return 1
  have="$(find "$metric_dir" -maxdepth 1 -name '*.json' | wc -l)"
  [[ "$have" -ge "$need" ]]
}

csv_complete() {
  local csv="$1"
  local fasta="$2"
  local need have
  need="$(nseq "$fasta")"
  have="$(csv_rows "$csv")"
  [[ "$need" -gt 0 && "$have" -ge "$need" ]]
}

emit_summary_from_cache() {
  local fasta="$1"
  local out_dir="$2"
  local csv="$3"
  "$ESMFOLD_PY" - "$fasta" "$out_dir" "$csv" <<'PY'
import csv, json, sys
from pathlib import Path

sys.path.insert(0, "/root/autodl-tmp/changjiang/scripts")
from ipsae_utils import compute_sequence_developability

fasta, out_dir, csv_path = sys.argv[1:]
items = []
name, buf = None, []
for line in Path(fasta).read_text().splitlines():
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

metric_dir = Path(out_dir) / "esmfold2" / "metrics"
rows = []
for cid, seq in items:
    jf = metric_dir / f"{cid}.json"
    if not jf.exists():
        raise SystemExit(f"missing metric {jf}")
    rec = json.loads(jf.read_text())
    dev = compute_sequence_developability(seq)
    row = {"design_id": cid, "sequence": seq, **dev}
    for k, v in rec.items():
        if k not in ("design_id", "model"):
            row[f"esmfold2_{k}"] = v
    rows.append(row)
out = Path(csv_path)
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"[cache-csv] {len(rows)} rows -> {out}")
PY
}

gpu_busy_except_pulse() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | awk -v p="$PULSE_PID" '$1 ~ /^[0-9]+$/ && $1 != p { found=1 } END { exit (found ? 0 : 1) }'
}

wait_gpu_settle() {
  local i
  for i in 1 2 3 4 5; do
    if gpu_busy_except_pulse; then
      log "GPU still held by a job other than pulse pid=$PULSE_PID; waiting 3s. not signaling anyone."
      sleep 3
    else
      return 0
    fi
  done
  log "GPU still busy after 15s; next step starts anyway"
}

run_official() {
  local label="$1"
  local fasta="$2"
  local out_dir="$3"
  local csv="$out_dir/esmfold2_summary.csv"
  local rc

  if [[ ! -s "$fasta" ]]; then
    log "$label SKIP fasta missing or empty: $fasta"
    return 0
  fi
  if csv_complete "$csv" "$fasta"; then
    log "$label SKIP already scored ($csv, n=$(csv_rows "$csv"))"
    return 0
  fi
  mkdir -p "$out_dir"
  if metrics_complete "$out_dir" "$fasta"; then
    log "$label cache complete; writing $csv without refolding"
    if emit_summary_from_cache "$fasta" "$out_dir" "$csv"; then
      log "$label cache CSV ready"
      return 0
    fi
    log "$label cache CSV emit failed; falling through to official scorer (it resumes from JSON)"
  fi
  log "$label START official ESMFold2 --out_csv $csv"
  rc=0
  "$ESMFOLD_PY" "$SCORE" --fasta "$fasta" --out_dir "$out_dir" --out_csv "$csv" || rc=$?
  log "$label EXIT=$rc"
  wait_gpu_settle
  return 0
}

phase_a_wait_mosaic() {
  local n
  log "PHASE A watch Mosaic-Boltz2 pid=$MOSAIC_PID every 30s. no signals."
  while mosaic_alive; do
    n="$(nseq "$ROOT/runs/gen_mosaic_boltz2/designs.fasta")"
    log "Mosaic-Boltz2 pid=$MOSAIC_PID alive parent=$PARENT_PID designs=${n}/60"
    sleep 30
  done
  log "Mosaic-Boltz2 pid=$MOSAIC_PID is no longer the live core job (natural exit or cmdline changed). no signal was sent."
}

phase_a_block_stage3b() {
  local seen_3a=0
  local esm ptx waited
  waited=0
  log "PHASE A intercept: allow STAGE 3a, block STAGE 3b. mosaic must stay dead."
  while parent_alive; do
    if mosaic_alive; then
      log "core Mosaic-Boltz2 is alive again; intercept suspended"
      sleep 30
      continue
    fi
    ptx="$(find_protenix_wide_pid || true)"
    if [[ -n "$ptx" ]]; then
      log "STAGE 3b protenix wide already running pid=$ptx; terminating that pid only"
      stop_protenix_wide || true
      if parent_alive && ! mosaic_alive; then
        safe_term "$PARENT_PID" "parent still up after protenix wide stop" parent || true
      fi
      break
    fi
    esm="$(find_stage3a_pid || true)"
    if [[ -n "$esm" ]]; then
      seen_3a=1
      log "STAGE 3a ESMFold2 running pid=$esm; waiting. not signaling parent or mosaic."
      sleep 5
      continue
    fi
    if [[ "$seen_3a" == 1 ]]; then
      log "STAGE 3a process ended. stopping parent $PARENT_PID before Protenix wide."
      safe_term "$PARENT_PID" "post-STAGE-3a pause" parent || true
      sleep 2
      stop_protenix_wide || true
      break
    fi
    if [[ -f "$CHAIN_LOG" ]] && grep -q "STAGE 3a exit=" "$CHAIN_LOG" && ! grep -q "STAGE 3b " "$CHAIN_LOG"; then
      log "overnight log shows STAGE 3a exit and no STAGE 3b. stopping parent."
      safe_term "$PARENT_PID" "log: 3a done, 3b absent" parent || true
      sleep 2
      stop_protenix_wide || true
      break
    fi
    if [[ -f "$CHAIN_LOG" ]] && grep -q "STAGE 3b " "$CHAIN_LOG"; then
      log "overnight log shows STAGE 3b banner. stopping parent, then any protenix wide pid."
      safe_term "$PARENT_PID" "log: stage 3b banner" parent || true
      sleep 2
      stop_protenix_wide || true
      break
    fi
    waited=$((waited + 5))
    log "waiting for STAGE 3a to start (${waited}s). parent=$PARENT_PID still alive, no signal yet."
    if [[ "$waited" -ge 90 ]]; then
      log "STAGE 3a did not start within 90s. stopping parent so Phase B can score designs.fasta itself."
      safe_term "$PARENT_PID" "stage 3a never started" parent || true
      break
    fi
    sleep 5
  done

  if mosaic_alive; then
    log "REFUSE to enter Phase B: Mosaic-Boltz2 is alive"
    return 1
  fi
  esm="$(find_stage3a_pid || true)"
  while [[ -n "$esm" ]]; do
    log "STAGE 3a still running pid=$esm after parent handling; waiting for it to finish"
    sleep 10
    esm="$(find_stage3a_pid || true)"
    if mosaic_alive; then
      log "REFUSE to continue: Mosaic-Boltz2 is alive"
      return 1
    fi
  done
  stop_protenix_wide || true
  if parent_alive && ! mosaic_alive && ! find_stage3a_pid >/dev/null; then
    if [[ -f "$CHAIN_LOG" ]] && grep -q "STAGE 3b " "$CHAIN_LOG"; then
      safe_term "$PARENT_PID" "final block of stage 3b" parent || true
    fi
  fi
  wait_gpu_settle
  log "PHASE A intercept done. parent_alive=$(parent_alive && echo yes || echo no)"
}

phase_b_score_library() {
  log "PHASE B official ESMFold2 library rescore"
  run_official "B1 mosaic-boltz2" \
    "$ROOT/runs/gen_mosaic_boltz2/designs.fasta" \
    "$ROOT/runs/esmfold2_mosaic_boltz2"
  run_official "B2 pxdesign-b2" \
    "$ROOT/runs/gen_pxdesign/pxdesign_batch2_40.fasta" \
    "$ROOT/runs/esmfold2_pxdesign_b2"
  run_official "B3 bindcraft-core" \
    "/root/autodl-cloud/changjiang_sync/bindcraft_core/bindcraft_core_all_0cys.fasta" \
    "$ROOT/runs/esmfold2_bindcraft_core"
  run_official "B4 boltzgen" \
    "$ROOT/runs/gen_boltzgen/boltzgen_all_0cys.fasta" \
    "$ROOT/runs/esmfold2_boltzgen"
}

phase_c_followon() {
  local decision hit n rate
  local top_fasta="$ROOT/runs/esmfold2_library_top50/top50.fasta"
  local top_dir="$ROOT/runs/orthogonal_top50_esm_protenix_boltz2"
  mkdir -p "$ROOT/runs/esmfold2_library_top50"
  decision="$(
    /usr/bin/python3 - <<'PY'
import csv
from pathlib import Path

mosaic = Path("/root/autodl-tmp/changjiang/runs/esmfold2_mosaic_boltz2/esmfold2_summary.csv")
pools = [
    ("mosaic_boltz2", mosaic),
    ("pxdesign_b2", Path("/root/autodl-tmp/changjiang/runs/esmfold2_pxdesign_b2/esmfold2_summary.csv")),
    ("bindcraft_core", Path("/root/autodl-tmp/changjiang/runs/esmfold2_bindcraft_core/esmfold2_summary.csv")),
    ("boltzgen", Path("/root/autodl-tmp/changjiang/runs/esmfold2_boltzgen/esmfold2_summary.csv")),
]

def ipsae(row):
    for key in ("esmfold2_ipsae_max", "ipsae_max"):
        raw = (row.get(key) or "").strip()
        if raw:
            try:
                return float(raw)
            except ValueError:
                return None
    return None

hit = n = 0
if mosaic.exists() and mosaic.stat().st_size:
    with mosaic.open(newline="") as fh:
        for row in csv.DictReader(fh):
            val = ipsae(row)
            if val is None:
                continue
            n += 1
            if val >= 0.70:
                hit += 1
rate = (hit / n) if n else 0.0
print(f"{'WIDE' if n and rate >= 0.20 else 'ORTHO'} {hit} {n} {rate:.6f}")

ranked = []
for tag, path in pools:
    if not path.exists() or path.stat().st_size == 0:
        continue
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            val = ipsae(row)
            seq = (row.get("sequence") or "").strip()
            did = (row.get("design_id") or "").strip()
            if val is None or not seq or not did:
                continue
            ranked.append((val, f"{tag}__{did}", seq))
ranked.sort(key=lambda x: (-x[0], x[1]))
top = ranked[:50]
out = Path("/root/autodl-tmp/changjiang/runs/esmfold2_library_top50/top50.fasta")
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w") as fh:
    for val, did, seq in top:
        fh.write(f">{did} ipsae_max={val:.4f}\n{seq}\n")
print(f"TOP {len(top)}", flush=True)
PY
  )"
  log "PHASE C decision raw: $(echo "$decision" | tr '\n' ' ')"
  read -r decision hit n rate <<<"$(echo "$decision" | head -n 1)"
  log "Mosaic-Boltz2 official ipSAE>=0.70 : ${hit}/${n} = ${rate} (threshold 0.20)"
  if [[ "$decision" == "WIDE" ]]; then
    log "conversion >= 20%. starting Mosaic-Boltz2 wide immediately."
    "$MOSAIC_PY" "$DESIGN" \
      --engine boltz2 \
      --epitope_mode wide \
      --lengths 62,70,78,86,94 \
      --batch_size 1 \
      --keep_top_per_batch 1 \
      --batches_per_len 12 \
      --out_dir "$ROOT/runs/gen_mosaic_boltz2_wide"
    log "Mosaic-Boltz2 wide EXIT=$?"
    return 0
  fi
  if [[ ! -s "$top_fasta" ]]; then
    log "PHASE C no Top-50 fasta; nothing to score. library CSVs may be empty."
    return 0
  fi
  log "conversion < 20% or mosaic CSV empty. starting orthogonal esmfold2+protenix+boltz2 on Top-50."
  mkdir -p "$top_dir"
  "$MOSAIC_PY" "$SCORE3" \
    --fasta "$top_fasta" \
    --models esmfold2,protenix,boltz2 \
    --out_dir "$top_dir" \
    --out_csv "$top_dir/orthogonal_summary.csv"
  log "orthogonal Top-50 EXIT=$?"
}

main() {
  if [[ -f "$PIDFILE" ]]; then
    local old
    old="$(cat "$PIDFILE" 2>/dev/null || true)"
    if [[ "$old" =~ ^[0-9]+$ && "$old" != "$$" ]] && [[ "$(proc_cmd "$old")" == *"daytime_m1_supervisor.sh"* ]]; then
      log "supervisor already running pid=$old; this copy exits without touching mosaic."
      exit 0
    fi
  fi
  echo "$$" > "$PIDFILE"
  log "daytime supervisor pid=$$ start. protected mosaic=$MOSAIC_PID parent=$PARENT_PID pulse=$PULSE_PID."
  log "signal policy: positive PID only, and never while mosaic core is alive. process group will not be signaled."
  if mosaic_alive; then
    phase_a_wait_mosaic
  else
    log "Mosaic-Boltz2 core is already gone at startup. entering intercept."
  fi
  phase_a_block_stage3b
  phase_b_score_library
  phase_c_followon
  log "daytime supervisor complete."
}

main "$@"
