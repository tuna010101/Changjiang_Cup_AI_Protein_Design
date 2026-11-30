# Track 4 — De Novo TfR1 (`TFRC`) Blood-Brain Barrier Shuttle VHH Nanobody Design

> **Target:** Human Transferrin Receptor Protein 1 (`TfR1 / TFRC`, UniProt `P02786`, full extracellular domain `Cys89–Phe760`, `672 aa`, 3 N-linked glycosylation sequons `N251/N317/N727`; authentic human apo dimer crystal reference **`PDB 11QC`**)  
> **Modality:** VHH Nanobody (`122–129 aa`, exact `2` framework cysteines, `0` chemical liabilities, non-competitive apical-domain BBB transcytosis targeting)

---

## 1. Biological Rationale & The 61-Fold `apical_crown` Transfer Breakthrough

1. **Structural Authenticity Audit (`11QC` vs. `1IQC`):**
   - Automated accession alignment across 29 RCSB entries ([TFR1_STRUCTURAL_LOCK.md](literature/TFR1_STRUCTURAL_LOCK.md)) verified that **`11QC`** (two digit ones) is the authentic human TfR1 ectodomain dimer, whereas `1IQC` is an unrelated bacterial peroxidase.
   - To shuttle therapeutics across the Blood-Brain Barrier (BBB) without interfering with physiological iron uptake, binders must target the **Apical Domain** (`UniProt 189–383`, target residues `101–295`, `195 aa`) and stay completely clear of the canonical Transferrin (`1SUV`) and HFE (`1DE4`) binding interfaces.
2. **From 5-Hotspot `apical_patch` (`0.0059`) to 17-Hotspot `apical_crown` (`0.6141` Median / `0.7772` Top):**
   - Early inner-loop designs anchored only on a 5-residue local patch (`apical_patch`) failed to transfer robustly to the **672-residue full-length receptor (797-aa complex + 7,255-row MSA)**, yielding a baseline median official `ipSAE` of just `0.0059`.
   - Expanding the epitope into a 3D geometric ridge spanning **17 apical crown hotspots (`apical_crown`)** on `11QC` and coupling direct full-trunk MSA hallucination + RFantibody PSSM rescue boosted the **20-seat portfolio median official `ipSAE` 104-fold to `0.6141` (floor `0.5446`), with a top score of `0.7772` (top `ipTM = 0.9334`)**.

---

## 2. Full-Receptor Official Performance & MILP 20-Seat Portfolio

From `752` unique hard-passing full-receptor VHHs, the MILP solver (`runs/05_portfolio_drill/audit.json`) selected **20 diverse VHHs with 0 compliance violations**:

| Metric / Constraint | Track 4 Portfolio (`20` Seats, `runs/05_portfolio_drill/audit.json`) | Hard Requirement |
| :--- | :---: | :---: |
| **Full-Receptor (`672 aa` / `797 aa` Complex) Official `ipSAE` (Min / Median / Max)** | `0.5446` / **`0.6141`** / **`0.7772`** | Maximize |
| **Full-Receptor (`672 aa` / `797 aa` Complex) Official `ipTM` (Min / Median / Max)** | `0.8037` / **`0.8611`** / **`0.9334`** | Maximize |
| **Sequence Length Range** | `121–129 aa` | `100–150 aa` |
| **Exact Canonical Disulfide (`2 Cys`) & Zero Liabilities (`chem = 0`)** | **`20 / 20` (100%)** | `100%` |
| **Max Identity vs. Known TfR1 Ligands/Antibodies (`>=80%` cov)** | **`48.36%`** | `<= 70.0%` |
| **Max Pairwise `CDR1+2+3` / `CDR3` Identity Across 20 Seats** | **`43.75%`** / **`47.06%`** | `< 50.0%` |
| **Distinct VHH Frameworks Covered** | **`10`** (`alp6:5, alp2:3, cam5:3, cam1:2, syn4:1, lla3:1, other_L121..125:5`) | $\ge 4$ |
