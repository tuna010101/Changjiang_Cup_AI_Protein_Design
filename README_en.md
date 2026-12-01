# *De Novo* Design of Orthogonal-Consensus Minibinders Targeting Human IL-7Rα

**[简体中文](README.md) | English**

Computational design, stepwise surface refinement, five-oracle orthogonal structure verification, and explicit-solvent molecular dynamics repository for *de novo* cysteine-free minibinders targeting the human Interleukin-7 Receptor α ectodomain (**IL-7Rα**, UniProt `P16871-1`, residues `Glu21–Asp239`). Additional campaign directories for the remaining six receptor and cytokine targets (`EGFR`, `TNF-α`, `GLP-1R`, `TfR1`, `TL1A`, and `TNFR1`) are archived under [`other_tracks/`](other_tracks/).

---

## Main Figures

### Figure 1 | End-to-end multi-paradigm design, stepwise surface refinement, and explicit-solvent MD validation

![Figure 1: Multi-paradigm design, stepwise refinement, and 10 ns MD stability](docs/figures/main_fig0_pipeline_architecture.png)

**Figure 1.** Overview of the computational design, post-generation refinement, and orthogonal verification workflow. **(A)** Four-stage molecular design pipeline: **1 · Target conformation lock**—restoring crystallographic `Thr46` in `3DI3` Chain B to wild-type `Ile66` across a 9-state crystal plasticity audit, anchoring the 16-residue IL-7 orthosteric epitope and core triad (`Val58 / Leu80 / Tyr139`), and enforcing 4× N-glycan shield clearance (≥ 8.0 Å); **2 · Multi-origin generation**—combining five heterogeneous engines (`PXDesign-d`, `RFdiffusion3 + SolubleMPNN`, `BindCraft`, and `Mosaic Boltz-2 / Protenix` 19-amino-acid cysteine-free `Simplex-APGM` trunk hallucination) to yield 3,513 unique `0-Cys` designs; **3 · Stepwise surface refinement**—freezing the `< 8.0 Å` interface core while executing maximum-entropy PSSM chemical liability scrubbing (`NG/NS/DG/NxST → 0`), single-round outer-shell `SolubleMPNN` redesign (`C2` single-site repair and `C1` 10-site outer shell), and a 4-oracle floor stop-loss rule that rejects single-model greedy rim drift (`C88`); **4 · 5-oracle triage & MILP slate**—integrating `5-seed ESMFold2`, `3-seed Protenix`, `3-seed Boltz-2`, `3-seed Chai-1`, and `True AF2-Initial-Guess` with wet-lab-calibrated Q1 peak–valley triage, `9XEA` dimeric transmembrane NMR placement, 20 × 10 ns OpenMM explicit-solvent MD, and `SciPy MILP` 20-seat portfolio optimization (`< 50%` pairwise identity, `≤ 70%` identity against known binders). **(B)** Paired before-versus-after refinement trajectories from pre-refinement parent (hollow circle) to refined portfolio child (filled circle/star) across six lineages (`C1`, `C2`, `C47`, `C16`, `C44`, `C10`) on the orthogonal directional floor `min(Protenix, Boltz-2) ipSAE` (left, 0.75 gate) and `Chai-1 ipTM` (right, 0.60 gate): surgical 1-site `NG12` repair lifts `C2` across the 0.75 gate from 0.699 to 0.780 (+0.08), conservative surface redesign rescues `C44` across the 0.60 `Chai-1` gate from 0.557 to 0.722 (+0.17), and 10-site shell refinement removes an `NG` motif on lead `C1` while boosting `Chai-1 ipTM` from 0.777 to 0.809 (+0.03). **(C)** Unrestrained 10 ns explicit-solvent OpenMM molecular dynamics (`Amber14/TIP3P`, 310 K, 0.15 M NaCl) binder fold Cα RMSD trajectories (all 20/20 final portfolio seats pass 10 ns stability; `C42` mean 0.76 Å with 87% epitope persistence, `C1` mean 0.99 Å with 91% persistence, `C2` mean 1.22 Å with 90% persistence).

---

### Figure 2 | Conservative shell editing preserves cross-model consensus over multi-round rim saturation

![Figure 2: Conservative shell vs. multi-round rim evolution](docs/figures/main_fig1_evolution_ingenuity.png)

**Figure 2.** Trajectory comparison between conservative outer-shell refinement (**Strategy 1**) and single-oracle multi-round rim saturation (**Strategy 2**). **(A)** Transitions in the `ESMFold2 ipSAE` versus orthogonal `Chai-1 ipTM` plane: hollow circles mark pre-refinement parents and dashed arrows trace single-step transitions to refined portfolio candidates (`C1`, `C2`, `C10`, `C16`, `C24`), eliminating chemical liabilities (`1 → 0`) while staying well above the `Chai-1 ipTM = 0.60` gate. **(B)** Round-by-round divergence under Strategy 2 (`C6` R1–R5 and surface family `C88` Parent–R13): multi-round outer-rim edits guided solely by `ESMFold2` hold `ESMFold2 ipSAE` on a high plateau (0.855–0.894) while `Chai-1 ipTM` collapses below 0.45 (`C6` R2: 0.441; `C88` R11: 0.428). **(C)** Receptor-aligned complex renders showing edited Cα spheres (gold) for `C1` (10/96 outer-shell sites, ≥ 8.1 Å from the epitope), `C2` (1 surgical `NG12` site), and `C88` R11 (14/68 greedy rim sites encroaching to 6.5 Å from the epitope).

---

### Figure 3 | Atomic interface architecture of the predicted `C1`–IL-7Rα complex

![Figure 3: Predicted C1–IL-7Rα complex and atomic binding pockets](docs/figures/main_fig2_hero_atomic_binding.png)

**Figure 3.** Structural analysis of the predicted `C1`–IL-7Rα complex (`boltz2_core_L96_b011_r0__mpnn_surf_6`). **(A)** Global complex topology on the wild-type-restored receptor template (`3DI3_B_WT_I66`). Crystallographic N-acetylglucosamine (NAG) moieties transferred at `Asn29` and `Asn131` maintain a minimum heavy-atom clearance of 11.1 Å (11.09 Å), while the restored `Ile66` site sits 27.6 Å (27.63 Å) away. **(B)** Polar salt-bridge and hydrogen-bond anchor (`Asp102 OD2 – Lys93 NZ` at 2.21 Å; `Thr104 OG1 – Lys93 NZ` at 3.44 Å; `Gly55 O – Gln65 NE2` at 3.43 Å). **(C)** Hydrophobic elbow core packing against `Val58`, `Leu80`, and `Tyr139`, flanked by short backbone-to-sidechain hydrogen bonds (`Leu81 N – Asn16 OD1` at 2.71 Å and `Phe79 O – Asn16 ND2` at 3.06 Å). Across 10 ns explicit-solvent MD, `C1` sustains an average of 9.1 inter-chain hydrogen bonds and 3.6 salt bridges.

---

### Figure 4 | Peak–valley multi-oracle triage calibrated on a dual-vendor wet-lab consensus cohort

![Figure 4: Peak-valley consensus triage on dual-vendor wet-lab cohort](docs/figures/main_fig3_peak_valley_map.png)

**Figure 4.** Empirical calibration of multi-oracle directional `ipSAE` aggregation on an experimental IL-7Rα wet-lab benchmark (n = 74 dual-vendor consensus designs: 35 verified binders, 39 verified non-binders). **(A)** Joint distribution of the 10-directional mean (`mean10`) versus the worst-case directional floor (`min10`). The vertical threshold at the lowest quintile boundary (Q1) removes 15/15 experimental non-binders (0/15 binders on the left) while retaining 35/35 (100%) true positive binders on the right. **(B)** Empirical binder hit rate across `mean10` quintiles (0/15, 8/15, 8/15, 9/15, 10/14) with Wilson 95% confidence intervals. **(C)** Leave-one-out cross-validated discrimination across sub-cohorts (vendor-consensus `AUROC = 0.737`, 95% CI: 0.620–0.850).

---

## Supplementary Figures

### Supplementary Figure S1 | Structural rationale for wild-type `3DI3_B_WT_I66` target selection

![Supplementary Figure S1: Target PDB rationale](docs/figures/supplementary/supp_fig1_target_pdb_rationale.png)

**Supplementary Figure S1.** Comparison of experimental IL-7Rα structures across unbound (`3UP1`), IL-7-bound (`3DI2`, `3DI3`), TSLP-ternary (`5J11`), antibody-bound (`6P50`, `6P67`), and antagonist minibinder-bound (`7OPB`) states. Restoring `Thr46 → Ile66` in `3DI3` Chain B preserves both the native ligand-bound D1–D2 hinge geometry and full coordinates for `Val58 / Leu80 / Tyr139`.

---

### Supplementary Figure S2 | Four-oracle consensus landscape and True AF2-Initial-Guess validation

![Supplementary Figure S2: Four-model landscape and True AF2-IG](docs/figures/supplementary/supp_fig2_four_model_landscape.png)

**Supplementary Figure S2.** Orthogonal validation across the 53-cluster finalist pool. **(A)** 5-seed `ESMFold2 ipSAE` mean versus `min(Protenix, Boltz-2)` directional `ipSAE`, colored by `Chai-1 ipTM`. **(B)** Generative route and sequence-length breakdown (55–97 aa, 0 Cys). **(C)** True AlphaFold2-Initial-Guess (AF2-IG) evaluation: 50/53 (94.3%) cluster representatives satisfy all five structural gates (`ipAE < 7.0 Å`, binder `pLDDT > 0.90`, monomer `Cα RMSD < 1.5 Å`, and receptor-aligned binder `Cα RMSD < 2.5 Å`), with lead `C1` achieving `ipAE = 4.84 Å` and `pLDDT = 0.950`.

---

### Supplementary Figure S3 | Receptor conformational plasticity across nine crystal states

![Supplementary Figure S3: Multi-PDB receptor plasticity](docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png)

**Supplementary Figure S3.** Per-residue backbone Cα deviation across 7 PDB entries (9 experimental chains) relative to `3DI3_B_WT_I66` (A) and global D1–D2 core (193 Cα) versus 16-residue orthosteric epitope Cα RMSD (B).

---

### Supplementary Figure S4 | Literature positive-control benchmarking and selection funnel

![Supplementary Figure S4: Literature benchmark and selection funnel](docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png)

**Supplementary Figure S4.** **(A)** Comparison of the 20 selected IL-7Rα portfolio candidates against 38 published wet-lab-validated binders (`RFdiffusion` top 0.8299, `PXDesign` top 0.8434, `AlphaProteo` top 0.8884) under the identical 5-seed `ESMFold2` protocol (`C1` reaches 0.8984). **(B)** Stage-by-stage filtering counts from the 528-member 4-model master pool to the final 20 seats.

---

### Supplementary Figure S5 | Full-length `9XEA` transmembrane homodimer placement and `C42` interface

![Supplementary Figure S5: 9XEA membrane placement and C42 pocket](docs/figures/supplementary/supp_fig5_9xea_and_c42.png)

**Supplementary Figure S5.** **(A)** Rigid-body placement of the predicted `C1`–IL-7Rα ectodomain complex onto the solution NMR transmembrane homodimer `9XEA` (`P16871` residues `236–266`, 15 models). All 300 placements (20 designs × 15 NMR models) lie on the extracellular side of the outer-leaflet plane (`z = 0`), spanning +18.5 Å to +61.5 Å (`C1` at +55.4 Å on Model 1; wild-type `Val253` vs. `V253G` co-folding `ΔipTM = 0.000`). **(B)** Atomic interaction network of seat #6 (`C42`, `il7ra_wide_L92_rank_1`), exhibiting 0.76 Å internal Cα RMSD and 9.2 cross-chain hydrogen bonds across 10 ns explicit-solvent MD.

---

## Core Mathematical Formulation

For direct folding-trunk hallucination and VHH/minibinder variable-site refinement ([`scripts/`](scripts/) and [`other_tracks/shared_vhh/`](other_tracks/shared_vhh/)), mutable positions are constrained to the 19-dimensional cysteine-free probability simplex:

```math
\Delta^{18} = \left\{ \mathbf{p} \in \mathbb{R}^{19}_{\ge 0} \;\middle|\; \sum_{k=1}^{19} p_k = 1 \right\}
```

optimized via accelerated proximal gradient descent (`batched_simplex_APGM`) under a two-stage soft-to-sharp annealing schedule (100 soft steps followed by 20 sharp projection steps) over the composite structural and evolutionary objective:

```math
\mathcal{L}(\mathbf{P}_{19}) = 0.5\,\mathcal{L}_{\mathrm{within}} + 0.8\,\mathcal{L}_{\mathrm{contact}}(\mathcal{I}_{\mathrm{var}}, \mathcal{I}_{\mathrm{epitope}}) + 0.2\,\mathcal{L}_{R_g} + 0.05\,\mathcal{L}_{\mathrm{inter\text{-}PAE}} + 0.04\,\mathcal{L}_{\mathrm{ipTM}} + \lambda_{\mathrm{PLL}}\,\mathcal{L}_{\mathrm{ESMC\text{-}6B}}
```

Final 20-seat portfolio selection across the hard-passing candidate pool is solved via binary mixed-integer linear programming (`scipy.optimize.milp`):

```math
\max_{\mathbf{x} \in \{0,1\}^{|\mathcal{P}|},\; \mathbf{y} \in \{0,1\}^{|\mathcal{F}|}} \sum_{i \in \mathcal{P}} \left( W_{\mathrm{seat}} + S_{\mathrm{consensus}}(i) \right) x_i \quad \text{s.t.} \quad \sum_{i \in \mathcal{P}} x_i \le 20, \quad x_i + x_j \le 1 \;\;\forall (i,j) \in \mathcal{E}_{\mathrm{sim}}, \quad \sum_{k \in \mathcal{F}} y_k \ge M_{\min}
```

---

## Repository Index

- **Primary IL-7Rα Analyses & Gallery:** [`docs/01_LITERATURE_METHODOLOGY.md`](docs/01_LITERATURE_METHODOLOGY.md) · [`docs/02_RESULTS_AND_SCORING.md`](docs/02_RESULTS_AND_SCORING.md) · [`docs/03_BIOLOGICAL_INTERPRETATION.md`](docs/03_BIOLOGICAL_INTERPRETATION.md) · [`docs/04_VISUALIZATION_GALLERY.md`](docs/04_VISUALIZATION_GALLERY.md) · [`docs/05_PEAK_VALLEY_RETHINK.md`](docs/05_PEAK_VALLEY_RETHINK.md)
- **IL-7Rα Pipeline & 10 ns MD Data:** [`scripts/`](scripts/) · [`runs/portfolio_nov30/`](runs/portfolio_nov30/)
- **Additional Target Campaigns (`EGFR`, `TNF-α`, `GLP-1R`, `TfR1`, `TL1A`, `TNFR1`):** [`other_tracks/`](other_tracks/) · [`docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md`](docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md)
