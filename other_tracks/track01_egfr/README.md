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

Our **Simplex-APGM + In-Loop Liability Scrubbing** campaign produced `101` unique hard-passing full-length VHH candidates, from which the MILP solver (`runs/05_portfolio_drill/audit.json`) selected a **20-seat portfolio with 0 compliance violations**:

| Metric / Constraint | Track 1 Portfolio (`20` Seats) | Hard Requirement |
| :--- | :---: | :---: |
| **Full-Receptor (`621 aa`) Official `ipSAE` (Min / Median / Max)** | `0.5848` / **`0.6461`** / **`0.7614`** | Maximize |
| **Full-Receptor (`621 aa`) Official `ipTM` (Min / Median / Max)** | `0.8466` / **`0.8837`** / **`0.9321`** | Maximize |
| **Sequence Length Range** | `122–129 aa` | `100–150 aa` |
| **Exact Canonical Disulfide (`2 Cys`) & Zero Liabilities (`chem = 0`)** | **`20 / 20` (100%)** | `100%` |
| **Max Identity vs. 50 Known EGFR Binders/Ligands (`>=80%` cov)** | **`69.83%`** | `<= 70.0%` |
| **Max Pairwise `CDR1+2+3` / `CDR3` Identity Across 20 Seats** | **`39.39%`** / **`40.00%`** | `< 50.0%` |
| **Distinct VHH Frameworks Covered** | **`6 / 6`** (`syn4:4, alp2:4, cam5:4, lla3:3, cam1:3, alp6:2`) | $\ge 4$ |

### Top-10 Selected VHH Candidates (`runs/05_portfolio_drill/portfolio_20.csv`, Sequences Redacted)

| Rank | Design ID | Framework | Len | Crop Epitope | Full-621aa `ipSAE` | Full-621aa `ipTM` | Binder `pLDDT` | D3 Contacts (`<5 Å`) | Glycan `ND2` Min (Å) | $\Delta Q_{\text{pH6-7.4}}$ | Known ID (%) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `ef2_vhh_syn4_glew_sol_L126_d3_core_s8330021_b0` | `syn4_glew_sol` | 126 | `d3_core` | **`0.7614`** | `0.9107` | `87.00` | 28 | `6.78` | `+0.82` | `64.41` |
| 2 | `ef2_vhh_lla3_kqrel_L123_d3_core_s6120014_b0` | `lla3_kqrel` | 123 | `d3_core` | **`0.7498`** | **`0.9321`** | `88.99` | 21 | `3.99` | `+0.36` | `65.83` |
| 3 | `ef2_vhh_alp2_keref_L128_domain_iii_s710007_b0` | `alp2_keref` | 128 | `domain_iii` | **`0.7141`** | `0.8960` | `88.09` | 26 | `6.58` | `+0.33` | `66.39` |
| 4 | `ef2_vhh_cam5_ferg_long_L129_d3_core_s2140028_b0` | `cam5_ferg_long` | 129 | `d3_core` | **`0.7083`** | `0.8977` | `85.20` | 25 | `9.20` | `+0.80` | `68.03` |
| 5 | `ef2_vhh_cam5_ferg_long_L129_d3_core_s1540028_b0` | `cam5_ferg_long` | 129 | `d3_core` | **`0.6625`** | `0.8859` | `87.44` | 26 | `5.37` | `+1.29` | `69.57` |
| 6 | `ef2_vhh_cam1_cAb_L124_d3_core_s1100000_b0` | `cam1_cAb` | 124 | `d3_core` | **`0.6610`** | `0.8940` | `87.57` | 28 | `6.77` | `+0.81` | `69.83` |
| 7 | `ef2_vhh_syn4_glew_sol_L126_d3_core_s6130021_b0` | `syn4_glew_sol` | 126 | `d3_core` | **`0.6581`** | `0.8869` | `85.52` | 26 | `10.03` | `+0.80` | `67.52` |
| 8 | `ef2_vhh_alp6_y37_sol_L122_d3_core_s590063_b0` | `alp6_y37_sol` | 122 | `d3_core` | **`0.6509`** | `0.8734` | `87.31` | 28 | `3.96` | `+0.79` | `69.30` |
| 9 | `ef2_vhh_alp2_keref_L128_domain_iii_s1010007_b0` | `alp2_keref` | 128 | `domain_iii` | **`0.6493`** | `0.9003` | `88.10` | 24 | `7.41` | `+0.36` | `69.03` |
| 10 | `ef2_vhh_cam5_ferg_long_L129_d3_core_s8140028_b0` | `cam5_ferg_long` | 129 | `d3_core` | **`0.6485`** | `0.8845` | `85.61` | 33 | `3.77` | `+0.84` | `67.86` |
