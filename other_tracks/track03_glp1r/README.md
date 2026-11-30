# Track 3 — De Novo GLP-1R Agonist VHH Nanobody Design

> **Target:** Human Glucagon-Like Peptide-1 Receptor (`GLP-1R`, UniProt `P43220`, active class-B1 GPCR conformation `PDB 6X18` chain R, `384` coordinate-resolved residues spanning the Extracellular Domain `ECD` and all seven transmembrane helices `TM1–TM7`)  
> **Modality:** VHH Nanobody (`122–129 aa`, exact `2` framework cysteines, `0` chemical liabilities, active-state orthosteric pocket engagement & N-glycan clearance)

---

## 1. Biological Rationale & High-Fidelity 105aa-ECD-to-384aa-7TM Transfer

1. **Subdomain Crop Optimization (`105 aa` ECD $\rightarrow$ `384 aa` Full GPCR):**
   - In the active GLP-1R–Gs cryo-EM structure (`6X18`), native GLP-1 (`7–36`) contacts **55** receptor residues (`20` on the resolved `105 aa` ECD and `35` across `ECL1/2/3` and `TM1/2/3/5/7`; see [GLP1R_STRUCTURAL_LOCK.md](literature/GLP1R_STRUCTURAL_LOCK.md)).
   - Directly running gradient hallucination on the full 384-residue 7TM receptor dilutes gradient signal across the transmembrane bundle, whereas standard RFantibody generation (`runs/03_esmfold2_official/rfantibody_185153`) achieved a median official `ipSAE` of `0.0000` (max `0.1986`).
   - We decoupled the problem by running **19-AA Simplex-APGM direct hallucination** against the high-resolution **`105 aa` ECD crop** (`data/glp1r_ecd_crop_spec.json`, targeting `ecd_orthosteric` 20 hotspots and `upper_ecd_orthosteric` 15 hotspots), then transferring every clean VHH onto the **full 384-residue 7TM receptor + 7,482-row ColabFold MSA** (`data/glp1r_target_spec.json`) for official evaluation.
2. **Active vs. Inactive (`6X18` vs. `6LN2`) Rigid-Core Steric Audit (`scripts/glp1r_geometry.py`):**
   - Superimposes the 144 common-core Cα atoms of `TM1–5` and `TM7` onto active `6X18` and inactive `6LN2`, quantifying orthosteric pocket inward penetration depth (native GLP-1 reaches `9.40 Å`), ECD/TMD contact recovery, and minimum clearance from the three ECD N-linked glycosylation sites (`N63`, `N82`, `N115`).

---

## 2. Full-Receptor Official Performance & MILP 20-Seat Portfolio

Transferring our 105aa-ECD-optimized VHHs to the **full 384-residue receptor + 7,482-sequence MSA** yielded an extraordinary leap in full-receptor folding confidence: **all 20 selected portfolio seats achieved full-receptor `ipSAE > 0.40`, with a median of `0.5664` (top `0.6777`) and median `ipTM` of `0.8422` (top `0.8870`)**.

| Metric / Constraint | Track 3 Portfolio (`20` Seats, `runs/05_portfolio_drill/audit.json`) | Hard Requirement |
| :--- | :---: | :---: |
| **Full-GPCR (`384 aa` + MSA) Official `ipSAE` (Min / Median / Max)** | `0.4073` / **`0.5664`** / **`0.6777`** | Maximize |
| **Full-GPCR (`384 aa` + MSA) Official `ipTM` (Min / Median / Max)** | `0.7425` / **`0.8422`** / **`0.8870`** | Maximize |
| **Sequence Length Range** | `122–129 aa` | `100–150 aa` |
| **Exact Canonical Disulfide (`2 Cys`) & Zero Liabilities (`chem = 0`)** | **`20 / 20` (100%)** | `100%` |
| **Max Identity vs. 38 Known GLP-1R Binders/Peptides (`>=80%` cov)** | **`47.75%`** | `<= 70.0%` |
| **Max Pairwise `CDR1+2+3` / `CDR3` Identity Across 20 Seats** | **`35.48%`** / **`46.67%`** | `< 50.0%` |
| **Distinct VHH Frameworks Covered** | **`6 / 6`** (`alp2:5, syn4:4, cam1:3, alp6:3, cam5:3, lla3:2`) | $\ge 4$ |
