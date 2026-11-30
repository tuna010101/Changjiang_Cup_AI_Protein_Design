# Track 1 — De Novo EGFR (`ERBB1`) pH 6.0 Tumor-Selective VHH Nanobody Design

> **Target:** Human Epidermal Growth Factor Receptor (`EGFR / ERBB1`, UniProt `P00533-1`, full mature ectodomain `Leu25–Ser645`, `621 aa`, 25 disulfide bonds, 11 canonical N-glycan sequons; crystal reference `PDB 6ARU`)  
> **Modality:** VHH Nanobody (`122–129 aa`, exact `2` framework cysteines, `0` chemical liabilities, pH 6.0 tumor-microenvironment electrostatic complementarity)

---

## 1. Biological Rationale & Subdomain-to-Full-Receptor Transfer

1. **Domain III Orthosteric & Allosteric Epitope Locking:**
   - Across 71 screened EGFR crystal/cryo-EM entries ([EGFR_STRUCTURAL_LOCK.md](literature/EGFR_STRUCTURAL_LOCK.md)), therapeutic antibodies (`Cetuximab` `1YY9`, `Panitumumab` `5SX4`, `IMC-11F8` `3B2V`) and camelid nanobodies (`7D12` `4KRL/4KRM`, `EgA1` `4KRO`, `9G8` `4KRP`) converge on **Domain III** (`mature 311–480`) and the Domain II/III junction.
   - To prevent gradient dilution across the 621-residue four-domain ectodomain during inner-loop hallucination, we formulated two high-resolution design crops: **`d3_core`** (`mature 310–480`, `171 aa`, `51` hotspot residues) and **`domain_iii`** (`mature 310–512`, `203 aa`, `57` hotspot residues).
   - Every candidate VHH was subsequently transferred onto the **full 621-residue ectodomain (`P00533-1` `25–645`) + ColabFold MSA** for official single-seed ESMFold2 complex evaluation.
2. **pH 6.0 Tumor Microenvironment Electrostatic Engineering (`scripts/egfr_geometry.py`):**
   - Computed Henderson–Hasselbalch charge shifts ($\Delta Q = Q_{\text{pH 6.0}} - Q_{\text{pH 7.4}}$) across the binder and interface (`His` $\text{p}K_a = 6.0$), tracking protonated binder imidazole nitrogens within $6\,\text{\AA}$ of Domain III `Asp/Glu` carboxylates while penalizing unpaired buried acidic side chains ($\ge 10\,\text{\AA}^2$ SASA loss on binding without a cross-interface `His/Lys/Arg` counter-ion).

---

## 2. Benchmark Against Crystal Positive Controls & MILP 20-Seat Portfolio

Under the exact same official full-length (`621 aa` + MSA) ESMFold2 evaluation protocol (`runs/03_esmfold2_official/lit_controls/lit_controls.csv`), several crystal VHHs collapse due to missing co-evolutionary signal (`7D12`: `ipSAE = 0.0000`, `9G8`: `ipSAE = 0.1396`, `EgB4`: `0.0000`, `34E5`: `0.0000`), with only `EgA1` (`4KRO`, `0.7124`) and native `Epigen` (`0.5532`) scoring strongly.

Our **Simplex-APGM + In-Loop Liability Scrubbing** campaign produced `46` unique hard-passing full-length VHH candidates, from which the MILP solver (`runs/05_portfolio_drill/audit.json`) selected a **20-seat portfolio with 0 compliance violations**:

| Metric / Constraint | Track 1 Portfolio (`20` Seats) | Hard Requirement |
| :--- | :---: | :---: |
| **Full-Receptor (`621 aa`) Official `ipSAE` (Min / Median / Max)** | `0.1799` / **`0.4903`** / **`0.6509`** | Maximize |
| **Full-Receptor (`621 aa`) Official `ipTM` (Min / Median / Max)** | `0.6767` / **`0.8099`** / **`0.8981`** | Maximize |
| **Sequence Length Range** | `122–129 aa` | `100–150 aa` |
| **Exact Canonical Disulfide (`2 Cys`) & Zero Liabilities (`chem = 0`)** | **`20 / 20` (100%)** | `100%` |
| **Max Identity vs. 50 Known EGFR Binders/Ligands (`>=80%` cov)** | **`69.49%`** | `<= 70.0%` |
| **Max Pairwise `CDR1+2+3` / `CDR3` Identity Across 20 Seats** | **`36.36%`** / **`46.67%`** | `< 50.0%` |
| **Distinct VHH Frameworks Covered** | **`6 / 6`** (`alp6:5, cam1:5, cam5:5, syn4:3, alp2:1, lla3:1`) | $\ge 4$ |

### Top-10 Selected VHH Candidates (`runs/05_portfolio_drill/portfolio_20.csv`, Sequences Redacted)

| Rank | Design ID | Framework | Len | Crop Epitope | Full-621aa `ipSAE` | Full-621aa `ipTM` | Binder `pLDDT` | D3 Contacts (`<5 Å`) | Glycan `ND2` Min (Å) | $\Delta Q_{\text{pH6-7.4}}$ | Known ID (%) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `ef2_vhh_alp6_y37_sol_L122_d3_core_s590063_b0` | `alp6_y37_sol` | 122 | `d3_core` | **`0.6509`** | `0.8734` | `87.31` | 28 | `3.96` | `+0.79` | `69.30` |
| 2 | `ef2_vhh_alp6_y37_sol_L122_domain_iii_s650035_b0` | `alp6_y37_sol` | 122 | `domain_iii` | **`0.6437`** | **`0.8981`** | `89.30` | 26 | `5.12` | `+0.79` | `68.64` |
| 3 | `ef2_vhh_cam1_cAb_L124_domain_iii_s100000_b0` | `cam1_cAb` | 124 | `domain_iii` | **`0.5947`** | `0.8705` | `87.45` | 25 | `4.85` | `+0.32` | `66.10` |
| 4 | `ef2_vhh_cam5_ferg_long_L129_domain_iii_s180056_b0` | `cam5_ferg_long` | 129 | `domain_iii` | **`0.5629`** | `0.8691` | `85.12` | 27 | `5.44` | `+0.32` | `65.25` |
| 5 | `ef2_vhh_cam1_cAb_L124_d3_core_s300000_b0` | `cam1_cAb` | 124 | `d3_core` | **`0.5562`** | `0.8385` | `86.90` | 24 | `6.10` | `+0.32` | `69.49` |
| 6 | `ef2_vhh_cam1_cAb_L124_d3_core_s710007_b0` | `cam1_cAb` | 124 | `d3_core` | **`0.5468`** | `0.8407` | `87.02` | 23 | `5.88` | `+0.78` | `67.80` |
| 7 | `ef2_vhh_cam5_ferg_long_L129_d3_core_s380056_b0` | `cam5_ferg_long` | 129 | `d3_core` | **`0.5284`** | `0.8351` | `84.76` | 26 | `4.92` | `+0.32` | `64.41` |
| 8 | `ef2_vhh_syn4_glew_sol_L126_domain_iii_s170049_b0` | `syn4_glew_sol` | 126 | `domain_iii` | **`0.5186`** | `0.8340` | `86.15` | 24 | `5.67` | `+0.32` | `61.02` |
| 9 | `ef2_vhh_alp6_y37_sol_L122_d3_core_s400070_b0` | `alp6_y37_sol` | 122 | `d3_core` | **`0.4991`** | `0.8124` | `88.04` | 22 | `6.31` | `+0.32` | `67.80` |
| 10 | `ef2_vhh_alp6_y37_sol_L122_domain_iii_s50035_b0` | `alp6_y37_sol` | 122 | `domain_iii` | **`0.4938`** | `0.8105` | `87.68` | 23 | `5.94` | `+0.32` | `68.64` |
