# Track 6 — De Novo TNFR1 (`TNFRSF1A`) Antagonist VHH Nanobody Design

> **Target:** Human Tumor Necrosis Factor Receptor Superfamily Member 1A (`TNFR1 / TNFRSF1A`, UniProt `P19438-1`, full mature ectodomain `Leu30–Thr211`, `182 aa` spanning `CRD1–CRD4`, 12 intramolecular disulfide bonds / 24 cysteines, 3 N-linked glycosylation sequons `N54/N145/N151`; crystal reference `PDB 9S3I` / `8ZUI` / `7KPB`)  
> **Modality:** VHH Nanobody (`122–129 aa`, exact `2` framework cysteines, `0` chemical liabilities, selective CRD2/CRD3 TNF-binding footprint blockade)

---

## 1. Biological Rationale & CRD2/CRD3 TNF-Footprint Locking

1. **Precision Orthosteric Antagonism Across CRD2 & CRD3 ([TNFR1_STRUCTURAL_LOCK.md](literature/TNFR1_STRUCTURAL_LOCK.md)):**
   - Human TNFR1 contains four cysteine-rich domains (`CRD1`: mature `14–53`, `CRD2`: `54–96`, `CRD3`: `97–137`, `CRD4`: `138–167`) stabilized by a dense ladder of 12 disulfide bonds.
   - Structural contact union across human TNF-α–TNFR1 complexes (`8ZUI` and `7KPB`) defines a **34-residue orthosteric footprint (`tnf_footprint`)** concentrated across `CRD2` and `CRD3` (`mature 32, 38, 56–67, 69–81, 107–111, 113, 115`), avoiding the three N-glycan sequons (`mature 25, 116, 122`).
2. **Direct Full-Ectodomain (`182 aa`) Simplex-APGM Hallucination & Official Scoring:**
   - Designed VHH CDRs across all 6 liability-free camelid/synthetic frameworks directly against the `182 aa` full mature ectodomain (`data/tnfr1_target_spec.json`), followed by official single-seed ESMFold2 scoring with full ColabFold MSA and per-CRD contact decomposition (`scripts/tnfr1_geometry.py`).

---

## 2. Benchmark Against Literature Positive Controls & MILP 20-Seat Portfolio

Under the exact same official ESMFold2 protocol (`runs/03_esmfold2_official/lit_controls/lit_controls.csv`), the deposited cryo-EM anti-TNFR1 domain antibody **`DOM1h` (`EMD-60549`) achieves an `ipSAE` of only `0.0162` (`ipTM = 0.4275`)**, and the native cytokine ligand **Lymphotoxin-α (`1TNR`) achieves `ipSAE = 0.4296` (`ipTM = 0.7383`)**.

Our designed VHHs (`367` unique valid candidates) dramatically outperform both reference controls on the identical scale, reaching a **20-seat floor official `ipSAE` of `0.6239`, median of `0.6845`, and top `ipSAE` of `0.8692` (`ipTM` floor `0.8096`, median `0.8600`, top `0.9318`)** with **0 compliance violations**:

| Metric / Constraint | Track 6 Portfolio (`20` Seats, `runs/05_portfolio_drill/audit.json`) | Hard Requirement |
| :--- | :---: | :---: |
| **Full-Ectodomain (`182 aa` + MSA) Official `ipSAE` (Min / Median / Max)** | `0.6239` / **`0.6845`** / **`0.8692`** | Maximize |
| **Full-Ectodomain (`182 aa` + MSA) Official `ipTM` (Min / Median / Max)** | `0.8096` / **`0.8600`** / **`0.9318`** | Maximize |
| **Sequence Length Range** | `121–129 aa` | `100–150 aa` |
| **Exact Canonical Disulfide (`2 Cys`) & Zero Liabilities (`chem = 0`)** | **`20 / 20` (100%)** | `100%` |
| **Max Identity vs. Known TNFR1 Binders (`DOM1h` & Ligands, `>=80%` cov)** | **`67.23%`** | `<= 70.0%` |
| **Max Pairwise `CDR1+2+3` / `CDR3` Identity Across 20 Seats** | **`40.00%`** / **`47.37%`** | `< 50.0%` |
| **Distinct VHH Frameworks Covered** | **`8`** (`alp6:5, alp2:4, lla3:3, cam1:3, cam5:2, syn4:1, other_L121/124:2`) | $\ge 4$ |

### Top-10 Selected VHH Candidates (`runs/05_portfolio_drill/portfolio_20.csv`, Sequences Redacted)

| Rank | Design ID | Framework | Len | Official `ipSAE` | Official `ipTM` | Binder `pLDDT` | CRD2/CRD3 Contacts (`<5 Å`) | Footprint Contacts | Glycan `ND2` Min (Å) | Known ID (%) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `ef2_vhh_alp6_y37_sol_L122_tnf_footprint_s70049_b0` | `alp6_y37_sol` | 122 | **`0.8692`** | **`0.9318`** | **`92.98`** | `4 / 20` | 9 | `3.50` | `62.18` |
| 2 | `ef2_vhh_alp6_y37_sol_L122_tnf_footprint_s6150035_b0` | `alp6_y37_sol` | 122 | **`0.8651`** | `0.9309` | `92.52` | `4 / 16` | 9 | `6.67` | `66.09` |
| 3 | `ef2_vhh_syn4_glew_sol_L126_tnf_footprint_s6130021_b0` | `syn4_glew_sol` | 126 | **`0.7906`** | `0.8994` | `90.46` | `2 / 13` | 7 | `10.05` | `66.39` |
| 4 | `ef2_vhh_lla3_kqrel_L123_tnf_footprint_s6120014_b0` | `lla3_kqrel` | 123 | **`0.7837`** | `0.8935` | `89.84` | `3 / 14` | 9 | `10.29` | `61.02` |
| 5 | `ef2_vhh_alp2_keref_L128_tnf_footprint_s510007_b0` | `alp2_keref` | 128 | **`0.7681`** | `0.8811` | `86.47` | `4 / 20` | 9 | `3.31` | `63.87` |
| 6 | `ef2_vhh_alp2_keref_L128_tnf_footprint_s6110007_b0` | `alp2_keref` | 128 | **`0.7615`** | `0.8797` | `91.26` | `2 / 15` | 8 | `6.35` | `62.18` |
| 7 | `ef2_vhh_alp6_y37_sol_L122_tnf_footprint_s550035_b0` | `alp6_y37_sol` | 122 | **`0.7564`** | `0.8695` | `85.24` | `5 / 18` | 10 | `3.27` | `62.18` |
| 8 | `ef2_vhh_lla3_kqrel_L123_tnf_footprint_s2120014_b0` | `lla3_kqrel` | 123 | **`0.7364`** | `0.8907` | `90.93` | `4 / 16` | 9 | `5.74` | `65.22` |
| 9 | `ef2_vhh_cam5_ferg_long_L129_tnf_footprint_s540028_b0` | `cam5_ferg_long` | 129 | **`0.7186`** | `0.8571` | `88.79` | `3 / 20` | 8 | `7.19` | `61.34` |
| 10 | `rfg_rf596_d1_0_eakclean_cdrscrub` | `other_L124` | 124 | **`0.7051`** | `0.8537` | `88.11` | `21 / 6` | 19 | `15.74` | `67.23` |
