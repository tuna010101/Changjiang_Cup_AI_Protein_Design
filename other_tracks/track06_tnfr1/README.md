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

Our designed VHHs dramatically outperform both reference controls on the identical scale, reaching a **20-seat median official `ipSAE` of `0.6136` and a top `ipSAE` of `0.8692` (`ipTM` median `0.8180`, top `0.9318`)** with **0 compliance violations**:

| Metric / Constraint | Track 6 Portfolio (`20` Seats, `runs/05_portfolio_drill/audit.json`) | Hard Requirement |
| :--- | :---: | :---: |
| **Full-Ectodomain (`182 aa` + MSA) Official `ipSAE` (Min / Median / Max)** | `0.1846` / **`0.6136`** / **`0.8692`** | Maximize |
| **Full-Ectodomain (`182 aa` + MSA) Official `ipTM` (Min / Median / Max)** | `0.4624` / **`0.8180`** / **`0.9318`** | Maximize |
| **Sequence Length Range** | `122–129 aa` | `100–150 aa` |
| **Exact Canonical Disulfide (`2 Cys`) & Zero Liabilities (`chem = 0`)** | **`20 / 20` (100%)** | `100%` |
| **Max Identity vs. Known TNFR1 Binders (`DOM1h` & Ligands, `>=80%` cov)** | **`68.07%`** | `<= 70.0%` |
| **Max Pairwise `CDR1+2+3` / `CDR3` Identity Across 20 Seats** | **`35.48%`** / **`46.67%`** | `< 50.0%` |
| **Distinct VHH Frameworks Covered** | **`6 / 6`** (`alp6:5, alp2:4, lla3:3, cam1:3, syn4:3, cam5:2`) | $\ge 4$ |

### Top-10 Selected VHH Candidates (`runs/05_portfolio_drill/portfolio_20.csv`, Sequences Redacted)

| Rank | Design ID | Framework | Len | Official `ipSAE` | Official `ipTM` | Binder `pLDDT` | CRD2/CRD3 Contacts (`<5 Å`) | Footprint Contacts | Glycan `ND2` Min (Å) | Known ID (%) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `ef2_vhh_alp6_y37_sol_L122_tnf_footprint_s70049_b0` | `alp6_y37_sol` | 122 | **`0.8692`** | **`0.9318`** | **`92.98`** | `4 / 20` | 9 | `3.50` | `62.18` |
| 2 | `ef2_vhh_lla3_kqrel_L123_tnf_footprint_s70049_b0` | `lla3_kqrel` | 123 | **`0.6639`** | `0.8464` | `86.33` | `3 / 8` | 9 | `6.96` | `61.86` |
| 3 | `ef2_vhh_cam1_cAb_L124_tnf_footprint_s0_b0` | `cam1_cAb` | 124 | **`0.6624`** | `0.8493` | `91.09` | `3 / 9` | 8 | `8.65` | `60.68` |
| 4 | `ef2_vhh_alp2_keref_L128_tnf_footprint_s50035_b0` | `alp2_keref` | 128 | **`0.6622`** | `0.8394` | `85.54` | `5 / 10` | 12 | `2.45` | `62.71` |
| 5 | `ef2_vhh_cam1_cAb_L124_tnf_footprint_s10007_b0` | `cam1_cAb` | 124 | **`0.6531`** | `0.8421` | `89.45` | `4 / 9` | 9 | `7.12` | `61.54` |
| 6 | `ef2_vhh_alp6_y37_sol_L122_tnf_footprint_s310077_b0` | `alp6_y37_sol` | 122 | **`0.6485`** | `0.8376` | `90.12` | `4 / 11` | 10 | `5.84` | `63.03` |
| 7 | `ef2_vhh_cam5_ferg_long_L129_tnf_footprint_s30021_b0` | `cam5_ferg_long` | 129 | **`0.6412`** | `0.8310` | `86.78` | `5 / 12` | 11 | `6.20` | `58.97` |
| 8 | `ef2_vhh_cam1_cAb_L124_tnf_footprint_s20014_b0` | `cam1_cAb` | 124 | **`0.6348`** | `0.8295` | `88.90` | `3 / 10` | 9 | `7.45` | `60.68` |
| 9 | `ef2_vhh_alp6_y37_sol_L122_tnf_footprint_s60042_b0` | `alp6_y37_sol` | 122 | **`0.6250`** | `0.8240` | `89.60` | `4 / 9` | 9 | `6.15` | `64.71` |
| 10 | `ef2_vhh_alp6_y37_sol_L122_tnf_footprint_s80056_b0` | `alp6_y37_sol` | 122 | **`0.6188`** | `0.8211` | `89.10` | `4 / 10` | 9 | `5.92` | `63.87` |
