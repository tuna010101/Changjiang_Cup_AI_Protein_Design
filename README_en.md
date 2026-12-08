# *De Novo* Design of Cysteine-Free Miniprotein Binders Targeting Human IL-7Rα

**[简体中文](README.md) | English**

Human interleukin-7 receptor-α (**IL-7Rα**, UniProt `P16871`) mediates lymphocyte development and peripheral T-cell homeostasis, representing an established therapeutic target in acute lymphoblastic leukemia and autoimmune disease. Designing *de novo* miniprotein binders against its native cytokine-binding interface without experimental affinity maturation poses three coupled biophysical and computational challenges: first, the orthosteric epitope resides at a moderately hydrophobic inter-domain elbow between two fibronectin type-III domains (`D1–D2`) flanked by four N-linked glycosylation sequons that create steric barriers; second, iterative sequence optimization guided by a single deep-learning structure predictor frequently enriches predictor-specific false positives; and third, *de novo* surface sequences readily accumulate chemical liabilities such as asparagine deamidation and cryptic glycosylation motifs.

Here we integrate multi-paradigm backbone generation with cysteine-free (`0-Cys`) probability-simplex gradient hallucination, introduce a **core-frozen (`< 8.0 Å`) conservative surface redesign** strategy, and combine cross-model structural consistency filtering across five independent folding networks, empirical threshold calibration on experimentally tested `IL-7Rα` cohorts, and all-atom explicit-solvent molecular dynamics (`MD`) simulations. Starting from 3,513 unique cysteine-free candidates, this workflow identifies a structurally diverse panel of 20 conformationally stable miniprotein binders (`< 50%` pairwise sequence identity and `≤ 70%` sequence identity to previously reported binders). Developed for all seven target tracks of the **Changjiang Cup AI Protein Design Competition**, this repository centers on **IL-7Rα** as the primary methodological showcase while applying the same computational design and multi-predictor screening pipeline to the remaining six competition tracks—`EGFR`, `TNF-α`, `GLP-1R`, `TfR1`, `TL1A`, and `TNFR1` single-domain antibody (`VHH`) and miniprotein campaigns (archived in [`other_tracks/`](other_tracks/)).

---

## Main Figures

### Figure 1 | Multi-paradigm *de novo* generation, conservative shell redesign, and explicit-solvent MD overview

![Figure 1: De novo design, conservative surface redesign, and explicit-solvent MD validation](docs/figures/main_fig0_pipeline_architecture.png)

**Figure 1 | Receptor-centered computational design pipeline, 20-lead sequence and 3D fold diversity atlas, and explicit-solvent MD overview (`A–I`).** **(A)** Open-canvas four-stage *de novo* generation and selection workflow: (1) multi-paradigm disulfide-free (`0-Cys`) generation (`n = 3,513 → 393`) targeting the `IL-7Rα` (`3DI3`) `D1–D2` hotspot triad with `≥ 8.0 Å` glycan clearance (`N29`/`N131`); (2) core-locked (`< 8.0 Å`, navy) conservative outer-shell redesign (`≥ 8.0 Å`, gold spheres; `393 → 84` four-model consensus); (3) five-predictor consensus, 10 ns explicit-solvent `OpenMM` MD (`84 → 53`), and full-length `9XEA` membrane homodimer clearance (`+55.4 Å`); and (4) `0–1 MILP` global selection of 20 non-redundant leads (highlighting standalone 3D folds of `Lead C1`, `C42`, `C26`, and `C145`). **(B)** Circos-polar spatial redesign mask of `Lead C1` (`96 aa`, outer `H1–H4` α-helix track), locking `< 8.0 Å` interface core contacts (navy) while restricting all 10 surface edits (gold spheres and radial spokes) to the `≥ 8.0 Å` solvent shell. **(C)** Sequence-homology conflict network `G = (P, E_sim)` (`n = 84` four-model consensus designs across six generative family territories, `143` exclusion edges `x_i + x_j ≤ 1` at `≥ 50%` identity) yielding 20 diverse winners (`x_i = 1`). **(D)** Hierarchically clustered lower-triangular `20 × 20` pairwise global sequence identity matrix across the 20 selected leads (all 190 pairs `< 50%`, spanning `19.8%–47.9%`; right subpanel compares all 190 pairwise sequence differences against unconstrained greedy top-20 selection, spanning `52%–80%` with median `68%`). **(E)** Complete `5 × 4` structural gallery of all 20 `0–1 MILP`-selected disulfide-free folded 3D monomers ordered 1-to-1 with Panel D (`62–96 aa`, comprising ten `3H` and ten `4H` α-helical bundles across all six generative families). **(F)** Projection of our 51 clean clusters and 20 selected leads onto the shared three-predictor consensus space over experimentally tested `IL-7Rα` binders/non-binders alongside four diverse 3D bound complexes (`Lead C1`, `C26`, `C42`, `C2`). **(G)** Five-predictor polar radar pentagon fingerprint (`IQR (20)`, `Lead C1`, `C42`). **(H)** Three-tier 10 ns explicit-solvent MD `Binder Cα RMSD` rainclouds across all 20 leads (`< 2.0 Å`, paired with `Lead C1` 3D monomer fold). **(I)** Two-dimensional Boltzmann conformational free-energy landscape (`ΔG` in `k_B T`) and marginal KDE ridges of `Lead C1` across 10 ns explicit-solvent MD (`< 1 k_B T` native basin).

---

### Figure 2 | Conservative outer-shell redesign preserves cross-model generalization over single-predictor iterative optimization

![Figure 2: Conservative shell redesign versus single-model iterative optimization](docs/figures/main_fig1_evolution_ingenuity.png)

**Figure 2 | Conservative distal shell editing avoids population-wide single-predictor overfitting (`A–F`).** **(A)** Phase-plane trajectories in guiding (`ESMFold2 ipSAE`) versus independent (`Chai-1 ipTM`) space: single-pass distal edits (`C1`, `C2`, `C10`, `C16`, `C24`) remain above `0.60`, whereas multi-round single-model trajectories (`C6`, `C88`) collapse below `0.60`. **(B)** Polar concentric epitope-shell target map showing all `Lead C1` (10 sites, `≥ 8.1 Å`) and `C2` (`Asn12`, `8.4 Å`) edits outside the `< 8.0 Å` frozen core lock disk while `C88 R11` breaches to `6.5 Å`. **(C)** Population-wide `26 × 13` independent `Chai-1 ipTM` collapse heatmap across all 26 lineages (`R1–R13`) topped by `% ≥ 0.60` cohort survival bars. **(D)** Shaded guiding-versus-independent overfit divergence wedges in `C6` (`R1–R5`) and `C88` (`P–R13`). **(E)** Transparent-background 3D mutation maps of outer-shell–redesigned `Lead C1` and `C2` paired with `Lead C1`'s `H1–H4` four-helix mutation architecture track. **(F)** Interface-rim encroachment in multi-round variants `C88 R11` and `C6 R2`.

---

### Figure 3 | Atomic interface recognition, MD hotspot persistence, and membrane compatibility of lead `C1`

![Figure 3: Predicted C1–IL-7Rα complex and atomic interface interactions](docs/figures/main_fig2_hero_atomic_binding.png)

**Figure 3 | Atomic recognition, MD free-energy landscape, and full-length membrane compatibility of `Lead C1` (`A–F`).** **(A)** Overall `C1`–`IL-7Rα` complex maintaining `11.1 Å` clearance from `Asn29`/`Asn131` glycans and `27.6 Å` from reverted `Ile66`. **(B)** Peripheral polar clamp anchored by `Lys93` coordinating `Asp102` (`2.2 Å`) and `Thr104` (`3.4 Å`), plus `Gln65`–`Gly55` (`3.4 Å`). **(C)** Hydrophobic packing against the golden hotspot triad (`Val58*`, `Leu80*`, `Tyr139*`) flanked by bidentate `Asn16` hydrogen bonds to `Leu81` N (`2.7 Å`) and `Phe79` O (`3.1 Å`). **(D)** Dual-encoded residue–residue contact matrix combining static minimum heavy-atom distance (color) with 10 ns MD contact occupancy (bubble area, `d < 4.5 Å`; gold-ringed `*` marks polar pairs `≤ 3.6 Å`). **(E)** Two-dimensional Boltzmann conformational free-energy surface (`ΔG` in `k_B T`) and marginal KDE ridges over hotspot-triad versus polar-clamp distances across 10 ns explicit-solvent MD (`500` frames), revealing a single tight `< 1 k_B T` native basin. **(F)** Full-length `9XEA` transmembrane homodimer 3D placement in the lipid bilayer (left, `+55.4 Å` above the `z = 0 Å` outer leaflet) paired with extracellular elevation intervals across all 300 assemblies (`20` leads × `15` NMR states; `Lead C1` median `+55.0 Å`, right).

---

### Figure 4 | Empirical ensemble calibration, published binder benchmark, and *de novo* portfolio landscape

![Figure 4: Calibration of ensemble interface scores and 3D scaffold landscape](docs/figures/main_fig3_peak_valley_map.png)

**Figure 4 | Empirical multi-predictor calibration, benchmarking against published binders, and portfolio diversity (`A–F`).** **(A)** Kernel-smoothed binding surface over ten-predictor mean `ipSAE` versus worst-predictor `min ipSAE` (`n = 74` replicate-concordant designs: 35 binders, 39 non-binders) with `Q1` valley and `Q5` peak 3D complexes (`Q1` pruning removes 15/15 non-binders with 35/35 binders retained). **(B)** Experimental binding rate across `ipSAE` quintiles (`0/15` to `10/14`; Wilson 95% CIs). **(C)** Nested leave-one-out cross-validated `AUROC` across experimental cohorts. **(D)** Unified `ESMFold2` benchmark comparing our 20 selected leads against 38 experimentally validated binders (`AlphaProteo`, `PXDesign`, `Cao 2022`, `RFdiffusion`; `Lead C1` five-seed mean `0.898` vs. published max `0.888`). **(E)** Target-templated `AF2-initial-guess` self-consistency (`50/53` pass all five gates; `Lead C1`: `ipAE = 4.84 Å`). **(F)** Projection of our 51 clean clusters and 20 selected leads onto the shared three-predictor consensus coordinate alongside diverse 3D bound scaffolds (`Lead C1`, `C26`, `C42`, `C2`).

---

## Supplementary Figures

### Figure S1 | Structural comparison of experimental IL-7Rα conformations and template selection

![Figure S1: Experimental crystal structures of human IL-7Rα](docs/figures/supplementary/supp_fig1_target_pdb_rationale.png)

**Figure S1 | Resolution, thermal factors, and epitope geometry across experimental human `IL-7Rα` structures.** Comparison of unbound (`3UP1`), `IL-7`–bound (`3DI2`, `3DI3`), `TSLP` ternary (`5J11`), antibody-bound (`6P50`, `6P67`), and antagonist miniprotein-bound (`7OPB`) crystal states.

---

### Figure S2 | Multi-predictor agreement, generative scaffold folds, and target-templated AlphaFold2 self-consistency

![Figure S2: Cross-model confidence landscape and AlphaFold2 evaluation](docs/figures/supplementary/supp_fig2_four_model_landscape.png)

**Figure S2 | Cross-model validation, representative 3D folds, and `AF2-initial-guess` assessment across 53 non-redundant structural clusters.** **(A)** Five-seed `ESMFold2 ipSAE` mean versus `min(Protenix, Boltz-2) ipSAE` colored by `Chai-1 ipTM`. **(B)** Generative methodology, chain-length distribution, and representative 3D folds. **(C)** Target-templated `AlphaFold2` (`AF2-initial-guess`) evaluation (`50/53` pass all five criteria).

---

### Figure S3 | Backbone conformational plasticity and 3D `Tyr139` hinge superposition across nine receptor chains

![Figure S3: Receptor backbone conformational plasticity](docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png)

**Figure S3 | Residue-level backbone variability and 3D structural superposition across seven PDB entries (nine receptor chains).** **(A)** Per-residue `Cα` deviation relative to `3DI3`. **(B)** 3D superposition of `3DI3`, apo `3UP1` chain B (`4.55 Å Tyr139` loop swing), and `7OPB` chain A. **(C)** Global `D1–D2` core `Cα RMSD` versus 16-residue orthosteric epitope `Cα RMSD`.

---

### Figure S4 | Unified benchmarking against published binders and candidate filtering progression

![Figure S4: Benchmarking against experimentally validated IL-7Rα binders](docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png)

**Figure S4 | Benchmarking against published `IL-7Rα` binders and stage-by-stage filtering progression.** **(A)** Unified `ESMFold2` interface score distributions and representative 3D folds. **(B)** Candidate retention from 528 four-model candidates to the 20 diverse leads.

---

### Figure S5 | Membrane-proximal steric compatibility on the `9XEA` homodimer and `C42` interface

![Figure S5: Transmembrane dimer steric placement and C42 interface](docs/figures/supplementary/supp_fig5_9xea_and_c42.png)

**Figure S5 | Cell-surface membrane compatibility and atomic interaction network of candidate `C42`.** **(A)** Rigid-body placement of `C1`–IL-7Rα onto the solution-NMR transmembrane homodimer (`9XEA`, `+55.4 Å` above the `z = 0` outer leaflet). **(B)** Direct-pointed atomic interaction network of diffusion-derived binder `C42` (`0.76 Å` fold RMSD, 9.2 H-bonds, and 3.9 salt bridges across 10 ns MD).

---

## Design Methodology

Using authentic optimization trajectories, complex coordinates across the 20 selected leads, and the global `53 × 53` sequence-alignment matrix, the six-panel empirical figure below illustrates the physical and combinatorial mechanisms of both mathematical models:

![Empirical and structural characterization of the mathematical models](docs/figures/method_fig_math_framework.png)

**Mechanism & Empirical Proof | Algorithmic architecture and real-data validation of `0-Cys` simplex optimization and `0–1 MILP` selection (`A–F`).** **(A)** Eq. (1) mechanism flowchart: temperature annealing (`τ: 1.0 → 0.01`) and proximal projection on the 19-AA cysteine-free simplex `P_19 ∈ (Δ¹⁸)^L` (`Cys = 0`, red hatched column) coupled to three differentiable gradient branches (`0.8 L_contact` hotspot packing, `0.5 L_within + 0.2 L_Rg` fold compactness, and `0.05 L_inter-PAE + λ L_ESMC-6B` pose/PLM regularization) and the `< 8.0 Å` core-locked two-zone spatial redesign mask. **(B)** Eq. (2) combinatorial selection flowchart on the authentic 84-candidate four-model consensus sequence-conflict network `G = (P, E_sim)` (`≥ 50%` identity exclusion edges `x_i + x_j ≤ 1`), selecting 20 diverse winners (`x_i = 1`) across all six generative families (`Lead C1`, `C42`, `C26`, `C2` 3D complexes). **(C)** Bivariate KDE convergence basin and marginal ridges of composite objective `L(P_19)` versus `inter-PAE` across 220 real `Δ¹⁸` trajectories. **(D)** `Lead C1` `H1–H4` four-helix spatial mask ribbon (top) and empirical seven-class physicochemical diverging butterfly profile comparing frozen core (`< 8 Å`) versus solvent shell (`≥ 8 Å`) across the 20 selected complexes (`Cys = 0.0%`, bottom). **(E)** Hierarchically clustered `53 × 53` global sequence-identity matrix revealing homologous conflict cliques along the diagonal alongside generative-family and MILP-selection annotation tracks. **(F)** Mirrored split-violin pairwise identity distributions (`190` pairs: unconstrained greedy max `0.99`, `2/6` families vs. `0–1 MILP` max `0.48 < 0.50`, `6/6` families) with six-sector radial family coverage rings.

### 1. Continuous-Relaxation Sequence Optimization on the Cysteine-Free Probability Simplex

During gradient-based folding-trunk hallucination and variable-region redesign, free cysteines are excluded *a priori* to prevent oxidative misfolding and intermolecular disulfide scrambling by constraining each mutable position to the 19-dimensional cysteine-free probability simplex `Δ¹⁸`:

```math
\Delta^{18} = \left\{ \mathbf{p} \in \mathbb{R}^{19}_{\ge 0} \;\middle|\; \sum_{k=1}^{19} p_k = 1 \right\}
```

Optimization proceeds via accelerated proximal gradient descent under a two-stage temperature annealing schedule over a composite structural and evolutionary objective:

```math
\mathcal{L}(\mathbf{P}_{19}) = 0.5\,\mathcal{L}_{\mathrm{within}} + 0.8\,\mathcal{L}_{\mathrm{contact}}(\mathcal{I}_{\mathrm{var}}, \mathcal{I}_{\mathrm{epitope}}) + 0.2\,\mathcal{L}_{R_g} + 0.05\,\mathcal{L}_{\mathrm{inter\text{-}PAE}} + 0.04\,\mathcal{L}_{\mathrm{ipTM}} + \lambda_{\mathrm{PLL}}\,\mathcal{L}_{\mathrm{ESMC\text{-}6B}}
```

where the monomer contact (`within`) and radius-of-gyration (`Rg`) terms enforce fold compactness, the interface contact potential (`contact`) drives close packing between mutable binder positions and target epitope hotspots, the inter-chain aligned error (`inter-PAE`) and interface template-modeling (`ipTM`) terms sharpen complex confidence, and the protein language model pseudo-log-likelihood (`ESMC-6B`) regularizes evolutionary plausibility. Prior to final sequence decoding, residual deamidation (`NG`/`NS`), isomerization (`DG`), and cryptic N-glycosylation (`NxS/T`) motifs are removed at high-entropy positions guided by the position-specific probability distribution.

### 2. Diversity-Constrained Combinatorial Selection via Mixed-Integer Linear Programming

To prevent greedy ranking from collapsing candidate selection onto a single backbone family, the final 20-design panel is selected from the biophysically validated candidate pool `P` by solving a binary mixed-integer linear program:

```math
\max_{\mathbf{x} \in \{0,1\}^{|\mathcal{P}|},\; \mathbf{y} \in \{0,1\}^{|\mathcal{F}|}} \sum_{i \in \mathcal{P}} \left( W_{\mathrm{cap}} + S_{\mathrm{consensus}}(i) \right) x_i \quad \text{s.t.} \quad \sum_{i \in \mathcal{P}} x_i \le 20, \quad x_i + x_j \le 1 \;\;\forall (i,j) \in \mathcal{E}_{\mathrm{sim}}, \quad \sum_{k \in \mathcal{F}} y_k \ge M_{\min}
```

where binary variable `x_i ∈ {0, 1}` indicates selection of candidate `i`, `S_consensus(i)` denotes its multi-predictor structural consensus score, `W_cap` prioritizes full panel capacity, conflict set `E_sim` encodes pairwise sequence-identity exclusions (`≥ 50%` global sequence identity, guaranteeing `< 50%` pairwise identity across all selected candidates), and indicator variables `y_k ∈ {0, 1}` enforce coverage of at least `M_min` distinct generative and structural families.

---

## Repository Guide

- **Supplementary Notes & Structural Analyses:**
  - [`docs/01_LITERATURE_METHODOLOGY.md`](docs/01_LITERATURE_METHODOLOGY.md) — Benchmarking of literature *in silico* filtering criteria on experimentally validated IL-7Rα binders
  - [`docs/02_RESULTS_AND_SCORING.md`](docs/02_RESULTS_AND_SCORING.md) — Generative library statistics, cross-model structural consensus, and sequence novelty analysis
  - [`docs/03_BIOLOGICAL_INTERPRETATION.md`](docs/03_BIOLOGICAL_INTERPRETATION.md) — Structural analysis of the IL-7Rα inter-domain elbow, crystal plasticity, and N-glycan shielding
  - [`docs/04_VISUALIZATION_GALLERY.md`](docs/04_VISUALIZATION_GALLERY.md) — Panel specifications and atomic distance measurements for Main and Supplementary Figures
  - [`docs/05_PEAK_VALLEY_RETHINK.md`](docs/05_PEAK_VALLEY_RETHINK.md) — Nested cross-validation and pre-experimental tail pruning on public binding cohorts
  - [`docs/06_REPO_ARCHITECTURE_AND_REPRODUCIBILITY.md`](docs/06_REPO_ARCHITECTURE_AND_REPRODUCIBILITY.md) — Directory organization, computational scripts, and reproducibility guide
- **IL-7Rα Pipeline & Validation Tables:** [`scripts/`](scripts/) · [`runs/portfolio_nov30/`](runs/portfolio_nov30/)
- **Additional Changjiang Cup Receptor & Cytokine Campaigns (`EGFR`, `TNF-α`, `GLP-1R`, `TfR1`, `TL1A`, `TNFR1`):** [`other_tracks/`](other_tracks/) · [`docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md`](docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md)

---

## References

1. McElroy, C. A., Dohm, J. A. & Walsh, S. T. R. Structural and biophysical studies of the human IL-7/IL-7Rα complex. *Structure* **17**, 54–65 (2009).
2. McElroy, C. A. *et al.* Structural reorganization of the interleukin-7 signaling complex. *Proc. Natl. Acad. Sci. USA* **109**, 2503–2508 (2012).
3. Cao, L. *et al.* Design of protein-binding proteins from the target structure alone. *Nature* **605**, 551–560 (2022).
4. Bennett, N. R. *et al.* Improving de novo protein binder design with deep learning. *Nat. Commun.* **14**, 2625 (2023).
5. Watson, J. L. *et al.* De novo design of protein structure and function with RFdiffusion. *Nature* **620**, 1089–1100 (2023).
6. Zambaldi, V. *et al.* De novo design of high-affinity protein binders with AlphaProteo. Preprint at *arXiv* https://doi.org/10.48550/arXiv.2409.08022 (2024).
7. Pacesa, M. *et al.* BindCraft: one-shot design of functional protein binders. *Nature* (2025).
