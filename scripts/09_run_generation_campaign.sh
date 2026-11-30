#!/usr/bin/env bash
# IL-7Ra minibinder 生成轮换总控（盲测结束后再启动）。
# 直接执行本脚本会占用 GPU 跑 Protenix / Boltz2 / BindCraft，然后用官方 ESMFold2 口径过门禁。
# 审计只允许 `bash -n`，不要在本文件的准备阶段执行它。
set -euo pipefail

ROOT="/root/autodl-tmp/changjiang"
cd "$ROOT"

MOSAIC_PY="${MOSAIC_PY:-$ROOT/tools/mosaic/.venv/bin/python}"
BINDCRAFT_PY="${BINDCRAFT_PY:-$ROOT/envs/bindcraft/bin/python}"
ESMFOLD_PY="${ESMFOLD_PY:-$ROOT/envs/esmfold2_uv/bin/python}"
BINDCRAFT_DIR="$ROOT/tools/BindCraft"

# 轮换与每批上限。加大这些变量即可续跑下一批，已完成的 design_id / trajectory 会跳过。
ROUNDS="${ROUNDS:-1}"
BATCHES_PER_ROUND="${BATCHES_PER_ROUND:-1}"
BATCH_SIZE="${BATCH_SIZE:-2}"
LENGTHS="${LENGTHS:-64,72,80,88,96}"
EPITOPE_MODE="${EPITOPE_MODE:-core}"
APGM_STEPS="${APGM_STEPS:-75}"
SHARP_STEPS="${SHARP_STEPS:-25}"
GREEDY_STEPS="${GREEDY_STEPS:-40}"
KEEP_TOP="${KEEP_TOP:-2}"
SEED="${SEED:-42}"

# BindCraft：每轮每个表位新增的 relaxed trajectory 上限，以及单批墙钟上限。
BC_TRAJ_PER_BATCH="${BC_TRAJ_PER_BATCH:-4}"
BC_TIMEOUT="${BC_TIMEOUT:-6h}"

DIR_PROTENIX="$ROOT/runs/gen_mosaic_protenix"
DIR_BOLTZ2="$ROOT/runs/gen_mosaic_boltz2"
DIR_CORE="$ROOT/runs/bindcraft/out_core"
DIR_WIDE="$ROOT/runs/bindcraft/out_wide"
CFG_CORE="$ROOT/runs/bindcraft/configs/il7ra_core_hotspots.json"
CFG_WIDE="$ROOT/runs/bindcraft/configs/il7ra_wide_epitope.json"
CFG_ADV="$ROOT/runs/bindcraft/configs/advanced_4stage_multimer.json"
CFG_FILTERS="$BINDCRAFT_DIR/settings_filters/default_filters.json"
RUNTIME_DIR="$ROOT/runs/bindcraft/configs/runtime"
LOG_DIR="$ROOT/runs/gen_campaign_logs"
STATE="$LOG_DIR/campaign_state.env"

mkdir -p "$DIR_PROTENIX" "$DIR_BOLTZ2" "$DIR_CORE" "$DIR_WIDE" "$RUNTIME_DIR" "$LOG_DIR"
exec 9>"$LOG_DIR/campaign.lock"
if ! flock -n 9; then
  echo "[campaign] 已有一轮总控在跑（$LOG_DIR/campaign.lock）。" >&2
  exit 1
fi

# 真正开跑时使用 GPU。这里清掉审计时可能残留的 CPU 平台锁定。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
unset JAX_PLATFORMS || true
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.92}"
export PYTHONUNBUFFERED=1

COMPLETED_ROUNDS=0
if [[ -f "$STATE" ]]; then
  # shellcheck disable=SC1090
  source "$STATE"
fi

run_logged() {
  local log="$1"
  shift
  {
    echo "[$(date -Is)] $*"
    "$@"
  } 2>&1 | tee -a "$log"
}

run_logged_allow_timeout() {
  local log="$1"
  shift
  set +e
  run_logged "$log" "$@"
  local rc=$?
  set -e
  if [[ "$rc" -eq 124 ]]; then
    echo "[$(date -Is)] 本批达到墙钟上限 ${BC_TIMEOUT}，按断点保留已写结果。" | tee -a "$log"
    return 0
  fi
  return "$rc"
}

print_score_stats() {
  local metrics="$1"
  local label="$2"
  METRICS_DIR="$metrics" STAGE_LABEL="$label" python3 - << 'PY'
import json
import os
from pathlib import Path

metrics = Path(os.environ["METRICS_DIR"])
label = os.environ["STAGE_LABEL"]
rows = []
if metrics.is_dir():
    for path in sorted(metrics.glob("*.json")):
        rec = json.loads(path.read_text())
        rows.append(
            (
                str(rec.get("design_id", path.stem)),
                float(rec.get("ipsae_max", 0.0)),
                float(rec.get("iptm", 0.0)),
                int(rec.get("length", 0) or 0),
            )
        )
rows.sort(key=lambda item: item[1], reverse=True)
print(f"[score-stats] {label} scored={len(rows)}")
for thr in (0.50, 0.60, 0.70):
    n_hi = sum(score >= thr for _, score, _, _ in rows)
    print(f"[score-stats] {label} ipSAE>={thr:.2f}: {n_hi}/{len(rows)}  (监控阈值，不是官方硬门槛)")
for rank, (design_id, score, iptm, length) in enumerate(rows[:8], 1):
    print(f"[score-stats] {label} top{rank:02d} {design_id} L={length} ipSAE={score:.3f} ipTM={iptm:.3f}")
PY
}

score_new_fasta() {
  local label="$1"
  local fasta="$2"
  local out_dir="$3"
  local log="$4"
  if [[ ! -s "$fasta" ]]; then
    echo "[score] ${label} 还没有 FASTA，跳过门禁。" | tee -a "$log"
    return 0
  fi
  mkdir -p "$out_dir"
  echo "[score] ${label} 将新序列送入官方 ESMFold2 口径（已有 json 会跳过）。" | tee -a "$log"
  run_logged "$log" \
    "$ESMFOLD_PY" "$ROOT/scripts/04b_score_esmfold2_official.py" \
    --fasta "$fasta" \
    --out_dir "$out_dir" \
    --out_csv "$out_dir/esmfold2_scores.csv"
  print_score_stats "$out_dir/esmfold2/metrics" "$label" | tee -a "$log"
}

collect_bindcraft_fasta() {
  local design_dir="$1"
  local fasta="$2"
  DESIGN_DIR="$design_dir" OUT_FASTA="$fasta" python3 - << 'PY'
import csv
import os
from pathlib import Path

design = Path(os.environ["DESIGN_DIR"])
out = Path(os.environ["OUT_FASTA"])
records = []
seen = set()

def add(design_id, seq):
    design_id = design_id.strip().split()[0]
    seq = "".join(seq.split()).upper()
    if not design_id or not seq or design_id in seen:
        return
    seen.add(design_id)
    records.append((design_id, seq))

csv_path = design / "mpnn_design_stats.csv"
if csv_path.exists():
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            add(row.get("Design") or "", row.get("Sequence") or "")

seq_dir = design / "MPNN" / "Sequences"
if seq_dir.is_dir():
    for path in sorted(seq_dir.glob("*.fasta")):
        name = None
        buf = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    add(name, "".join(buf))
                name = line[1:]
                buf = []
            else:
                buf.append(line)
        if name is not None:
            add(name, "".join(buf))

out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w") as handle:
    for design_id, seq in records:
        handle.write(f">{design_id}\n{seq}\n")
n_cys = sum("C" in seq for _, seq in records)
n_len = sum(not (40 <= len(seq) <= 100) for _, seq in records)
print(f"[bindcraft-fasta] {out} n={len(records)} with_C={n_cys} outside_40_100={n_len}")
PY
}

write_bindcraft_runtime() {
  local src_settings="$1"
  local out_settings="$2"
  local out_adv="$3"
  local design_dir="$4"
  SRC_SETTINGS="$src_settings" SRC_ADV="$CFG_ADV" OUT_SETTINGS="$out_settings" OUT_ADV="$out_adv" \
    DESIGN_DIR="$design_dir" EXTRA_TRAJ="$BC_TRAJ_PER_BATCH" python3 - << 'PY'
import json
import os
from pathlib import Path

design = Path(os.environ["DESIGN_DIR"])
relaxed = design / "Trajectory" / "Relaxed"
existing = 0
if relaxed.is_dir():
    existing = sum(1 for path in relaxed.glob("*.pdb") if not path.name.startswith("."))
extra = int(os.environ["EXTRA_TRAJ"])
cap = existing + extra
settings = json.loads(Path(os.environ["SRC_SETTINGS"]).read_text())
advanced = json.loads(Path(os.environ["SRC_ADV"]).read_text())
lengths = [int(x) for x in settings["lengths"]]
if min(lengths) < 50 or max(lengths) > 98:
    raise SystemExit(f"BindCraft lengths {lengths} are outside [50, 98]")
if "C" not in str(advanced.get("omit_AAs", "")):
    raise SystemExit("advanced omit_AAs does not contain C")
settings["design_path"] = str(design) + "/"
settings["number_of_final_designs"] = max(int(settings["number_of_final_designs"]), cap)
advanced["max_trajectories"] = cap
Path(os.environ["OUT_SETTINGS"]).write_text(json.dumps(settings, indent=2) + "\n")
Path(os.environ["OUT_ADV"]).write_text(json.dumps(advanced, indent=2) + "\n")
print(
    f"[bindcraft] {design.name}: existing_relaxed={existing} "
    f"batch={extra} max_trajectories={cap} final_ceiling={settings['number_of_final_designs']}"
)
PY
}

preflight() {
  echo "[preflight] 检查解释器、绝对路径、长度和热点编号（CPU，不调用 jax.devices）。"
  [[ -x "$MOSAIC_PY" && -x "$BINDCRAFT_PY" && -x "$ESMFOLD_PY" ]]
  [[ -f "$ROOT/scripts/06_design_mosaic.py" && -f "$ROOT/scripts/04b_score_esmfold2_official.py" ]]
  [[ -f "$CFG_CORE" && -f "$CFG_WIDE" && -f "$CFG_ADV" && -f "$CFG_FILTERS" ]]
  [[ -f "$BINDCRAFT_DIR/bindcraft.py" ]]
  CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu "$MOSAIC_PY" - << 'PY'
import json
import os
import sys
from pathlib import Path

root = Path("/root/autodl-tmp/changjiang")
sys.path.insert(0, str(root / "scripts"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

import importlib.util
spec = importlib.util.spec_from_file_location("design_mosaic", root / "scripts" / "06_design_mosaic.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seq, chain = mod.load_wt_crop_target()
assert chain.name == "B"
for preset in ("core", "wide"):
    idxs = mod.EPITOPE_PRESETS[preset]
    for pdb_res, aa, uniprot in mod.CORE_HOTSPOTS:
        idx = mod.pdb_to_idx(pdb_res)
        assert idx in idxs, (preset, pdb_res, idx)
        assert seq[idx] == aa
        assert idx == pdb_res - 17
        assert (pdb_res - 1) - idx == 16
        assert 21 + 16 + idx == uniprot
print("[preflight] mosaic hotspot idx = pdb_resseq - 17; B58/B80/B139 = V78/L100/Y159")

adv = json.loads((root / "runs/bindcraft/configs/advanced_4stage_multimer.json").read_text())
assert "C" in adv["omit_AAs"]
for key in ("af_params_dir", "dssp_path", "dalphaball_path"):
    path = Path(adv[key])
    assert path.is_absolute() and path.exists(), path
assert Path(adv["af_params_dir"], "params", "params_model_1_multimer_v3.npz").is_file()
for name in ("il7ra_core_hotspots.json", "il7ra_wide_epitope.json"):
    cfg = json.loads((root / "runs/bindcraft/configs" / name).read_text())
    assert cfg["chains"] == "B"
    assert cfg["starting_pdb"].endswith("3DI3_B_WT_I66.pdb")
    assert Path(cfg["starting_pdb"]).is_file()
    lengths = [int(x) for x in cfg["lengths"]]
    assert 50 <= min(lengths) and max(lengths) <= 98, lengths
    assert 40 <= min(lengths) and max(lengths) <= 100
print("[preflight] bindcraft paths, omit_AAs=C, lengths inside [50, 98]")
PY
  # 竞赛长度红线：Mosaic 固定长度也必须落在 40..100，且本战役使用 64..96。
  LENGTHS="$LENGTHS" python3 - << 'PY'
import os
lengths = [int(x) for x in os.environ["LENGTHS"].split(",") if x.strip()]
expect = [64, 72, 80, 88, 96]
if lengths != expect:
    raise SystemExit(f"LENGTHS must stay {expect}, got {lengths}")
if any(n < 40 or n > 100 for n in lengths):
    raise SystemExit(f"LENGTHS outside 40..100: {lengths}")
print("[preflight] mosaic lengths", lengths)
PY
}

run_mosaic_stage() {
  local round="$1"
  local engine="$2"
  local out_dir="$3"
  local log="$LOG_DIR/round$(printf '%03d' "$round")_${engine}.log"
  local batches=$((round * BATCHES_PER_ROUND))
  echo "[stage] round ${round} mosaic-${engine} cumulative_batches_per_len=${batches}" | tee -a "$log"
  run_logged "$log" \
    "$MOSAIC_PY" "$ROOT/scripts/06_design_mosaic.py" \
    --engine "$engine" \
    --lengths "$LENGTHS" \
    --epitope_mode "$EPITOPE_MODE" \
    --batches_per_len "$batches" \
    --batch_size "$BATCH_SIZE" \
    --apgm_steps "$APGM_STEPS" \
    --sharp_steps "$SHARP_STEPS" \
    --greedy_steps "$GREEDY_STEPS" \
    --keep_top_per_batch "$KEEP_TOP" \
    --seed "$SEED" \
    --out_dir "$out_dir"
  score_new_fasta "mosaic-${engine}" "$out_dir/designs.fasta" "$out_dir/screen" "$log"
}

run_bindcraft_stage() {
  local round="$1"
  local label="$2"
  local settings="$3"
  local design_dir="$4"
  local log="$LOG_DIR/round$(printf '%03d' "$round")_bindcraft_${label}.log"
  local run_settings="$RUNTIME_DIR/${label}_round$(printf '%03d' "$round").json"
  local run_adv="$RUNTIME_DIR/${label}_round$(printf '%03d' "$round")_advanced.json"
  write_bindcraft_runtime "$settings" "$run_settings" "$run_adv" "$design_dir" | tee -a "$log"
  local cmd=("$BINDCRAFT_PY" "$BINDCRAFT_DIR/bindcraft.py" --settings "$run_settings" --filters "$CFG_FILTERS" --advanced "$run_adv")
  if command -v timeout >/dev/null 2>&1; then
    run_logged_allow_timeout "$log" timeout --signal=TERM "$BC_TIMEOUT" "${cmd[@]}"
  else
    echo "[bindcraft] 系统没有 timeout，本批只受 trajectory 上限约束。" | tee -a "$log"
    run_logged "$log" "${cmd[@]}"
  fi
  local fasta="$design_dir/binders_for_esmfold2.fasta"
  collect_bindcraft_fasta "$design_dir" "$fasta" | tee -a "$log"
  score_new_fasta "bindcraft-${label}" "$fasta" "$design_dir/screen" "$log"
}

preflight
echo "[campaign] rounds=${ROUNDS} completed=${COMPLETED_ROUNDS} epitope=${EPITOPE_MODE} lengths=${LENGTHS}"
echo "[campaign] mosaic batches/round=${BATCHES_PER_ROUND} batch_size=${BATCH_SIZE} keep_top=${KEEP_TOP}"
echo "[campaign] bindcraft new_relaxed/batch=${BC_TRAJ_PER_BATCH} timeout=${BC_TIMEOUT}"

for ((round = COMPLETED_ROUNDS + 1; round <= ROUNDS; round++)); do
  echo "[campaign] ===== round ${round}/${ROUNDS} ====="
  run_mosaic_stage "$round" protenix "$DIR_PROTENIX"
  run_mosaic_stage "$round" boltz2 "$DIR_BOLTZ2"
  run_bindcraft_stage "$round" core "$CFG_CORE" "$DIR_CORE"
  run_bindcraft_stage "$round" wide "$CFG_WIDE" "$DIR_WIDE"
  echo "COMPLETED_ROUNDS=${round}" > "$STATE"
  echo "[campaign] round ${round} 完成，断点已写入 $STATE"
done

echo "[campaign] 全部轮次结束。日志在 $LOG_DIR"
