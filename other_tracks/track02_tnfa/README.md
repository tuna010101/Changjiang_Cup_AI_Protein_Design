# Track 2 — De Novo TNF-α (`TNFSF2` Homotrimer) VHH Nanobody Design

> **Target:** Human Tumor Necrosis Factor-alpha (`TNF-α / TNFSF2`, UniProt `P01375`, soluble homotrimer ectodomain `Val77–Leu233`, `157 aa × 3 = 471 aa`, intramolecular disulfide `Cys69–Cys101` per protomer, `0` N-glycan sequons; crystal reference `PDB 1TNF` / `5M2M` / `8ZUI`)  
> **Modality:** VHH Nanobody (`122–129 aa`, exact `2` framework cysteines, `0` chemical liabilities, $C_3$ trimer-compatible receptor blockade)

---

## 1. Biological Rationale & Dual-Epitope Trimer Blockade

1. **Dual Receptor-Blocking Epitope Architecture ([TNFA_STRUCTURAL_LOCK.md](literature/TNFA_STRUCTURAL_LOCK.md)):**
   - **`tnfr_cleft` (`33` inter-protomer hotspots: `12` on Chain A + `21` on Chain B):** Directly straddles the receptor-binding groove occupied by TNFR1 (`8ZUI`, `7KPB`) and TNFR2 (`3ALQ`).
   - **`ada_vhh3_rim` (`22` outer-rim hotspots: `11` on Chain A + `11` on Chain B):** Anchors the Adalimumab Fab (`3WD5`) and Llama VHH3 (`5M2M`) neutralizing epitope on the accessible lateral rim of the homotrimer.
2. **Multi-Engine Generation & $C_3$ Trimer Scoring:**
   - Designed candidates across all 6 liability-free camelid/engineered VHH frameworks (`data/vhh_frameworks.json`) using **ESMFold2 Simplex-APGM** (`design_esmfold2_vhh.py`), **Boltz-2 VHH hallucination** (`scripts/04_design_tnfa_boltz2_vhh.py`), **Protenix VHH hallucination** (`scripts/03_design_tnfa_protenix_vhh.py`), and **RFantibody backbone diffusion + PSSM single/double-mutant rescue** (`redesign_crystal_docked_vhh.py`).
   - Every candidate was scored against the **full 471-residue $C_3$ homotrimer (`A+B+C+VHH`) + ColabFold MSA** (`scripts/02_score_tnfa_trimer_esmfold2.py`) and verified for $C_3$ cyclic-permutation steric compatibility (`scripts/tnfa_trimer_geometry.py`).

---

## 2. Benchmark Against Crystal Positive Controls & MILP 20-Seat Portfolio

In official 471-residue homotrimer ESMFold2 evaluation (`runs/01_positive_controls/esmfold2/pos_controls.csv`), crystal anti-TNF nanobodies exhibit wide variance (`5M2I` VHH1: `ipSAE = 0.7446`, `5M2M` VHH3: `ipSAE = 0.6358`, `8Z8M` TNF30: `ipSAE = 0.0639`, `5M2J` VHH2: `ipSAE = 0.0000`).

From `45` unique hard-passing trimer VHHs, the MILP portfolio solver (`runs/05_portfolio_drill/audit.json`) selected **20 diverse VHHs with 0 compliance violations**:

| Metric / Constraint | Track 2 Portfolio (`20` Seats) | Hard Requirement |
| :--- | :---: | :---: |
| **Full-Trimer (`471 aa`) Official `ipSAE` (Min / Median / Max)** | `0.0108` / **`0.1596`** / **`0.5294`** | Maximize |
| **Full-Trimer (`471 aa`) Official `ipTM` (Min / Median / Max)** | `0.7152` / **`0.7945`** / **`0.8648`** | Maximize |
| **Sequence Length Range** | `122–129 aa` | `100–150 aa` |
| **Exact Canonical Disulfide (`2 Cys`) & Zero Liabilities (`chem = 0`)** | **`20 / 20` (100%)** | `100%` |
| **Max Identity vs. 18 Known Anti-TNF VHH/Fab & WT TNF-α (`>=80%` cov)** | **`69.49%`** | `<= 70.0%` |
| **Max Pairwise `CDR1+2+3` / `CDR3` Identity Across 20 Seats** | **`39.39%`** / **`46.67%`** | `< 50.0%` |
| **Distinct VHH Frameworks Covered** | **`6 / 6`** (`syn4:5, cam5:5, lla3:3, cam1:3, alp6:2, alp2:2`) | $\ge 4$ |
| **Multi-Engine Origin Representation** | **ESMFold2-APGM (`17`) + Boltz-2-APGM (`3`)** | Multi-origin |
