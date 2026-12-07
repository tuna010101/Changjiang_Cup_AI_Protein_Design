# *De Novo* Design of Cysteine-Free Miniprotein Binders Targeting Human IL-7Rα

**[简体中文](README.md) | English**

Human interleukin-7 receptor-α (**IL-7Rα**, UniProt `P16871`) mediates lymphocyte development and peripheral T-cell homeostasis, representing an established therapeutic target in acute lymphoblastic leukemia and autoimmune disease. Designing *de novo* miniprotein binders against its native cytokine-binding interface without experimental affinity maturation poses three coupled biophysical and computational challenges: first, the orthosteric epitope resides at a moderately hydrophobic inter-domain elbow between two fibronectin type-III domains (`D1–D2`) flanked by four N-linked glycosylation sequons that create steric barriers; second, iterative sequence optimization guided by a single deep-learning structure predictor frequently enriches predictor-specific false positives; and third, *de novo* surface sequences readily accumulate chemical liabilities such as asparagine deamidation and cryptic glycosylation motifs.

Here we integrate multi-paradigm backbone generation with cysteine-free (`0-Cys`) probability-simplex gradient hallucination, introduce a **core-frozen (`< 8.0 Å`) conservative surface redesign** strategy, and combine cross-model structural consistency filtering across five independent folding networks, empirical threshold calibration on experimentally tested `IL-7Rα` cohorts, and all-atom explicit-solvent molecular dynamics (`MD`) simulations. Starting from 3,513 unique cysteine-free candidates, this workflow identifies a structurally diverse panel of 20 conformationally stable miniprotein binders (`< 50%` pairwise sequence identity and `≤ 70%` sequence identity to previously reported binders). Developed for all seven target tracks of the **Changjiang Cup AI Protein Design Competition**, this repository centers on **IL-7Rα** as the primary methodological showcase while applying the same computational design and multi-predictor screening pipeline to the remaining six competition tracks—`EGFR`, `TNF-α`, `GLP-1R`, `TfR1`, `TL1A`, and `TNFR1` single-domain antibody (`VHH`) and miniprotein campaigns (archived in [`other_tracks/`](other_tracks/)).

---

## Main Figures

### Figure 1 | Three-stage *de novo* generation, conservative surface redesign, and molecular dynamics validation

![Figure 1: De novo design, conservative surface redesign, and explicit-solvent MD validation](docs/figures/main_fig0_pipeline_architecture.png)

**Figure 1 | Receptor-centered computational workflow and multiscale validation of `IL-7Rα` miniprotein binders.** **(A)** Three-stage design workflow: (1) generating 3,513 unique disulfide-free (`0-Cys`) scaffolds across diverse generative topologies on wild-type–reverted `IL-7Rα` (`3DI3`) with `≥ 8 Å` N-glycan clearance (`3,513 → 84` four-predictor consensus candidates); (2) freezing the `< 8.0 Å` interface core (navy) while editing distal surface positions (gold spheres) to eliminate chemical liabilities; and (3) combining five-predictor consensus and explicit-solvent MD via integer linear programming to select 20 non-redundant leads (`Lead C1`, `C42`, `C2`, and `C26` complexes shown). **(B)** Paired orthogonal interface confidence before (open circles) and after (filled circles; star, `Lead C1`) conservative surface redesign. **(C)** Binder backbone fold `Cα RMSD` interquartile band (`IQR`; dashed line, median) across all 20 selected leads during 10 ns unrestrained explicit-solvent MD, overlaid with `Lead C1` (`0.99 Å`) and `C42` (`0.76 Å`).

---

### Figure 2 | Conservative outer-shell redesign preserves cross-model generalization over single-predictor iterative optimization

![Figure 2: Conservative shell redesign versus single-model iterative optimization](docs/figures/main_fig1_evolution_ingenuity.png)

**Figure 2 | Conservative distal shell editing avoids predictor-specific overfitting induced by iterative single-model optimization.** **(A)** Optimization trajectories in the plane of the guiding predictor (`ESMFold2 ipSAE`) versus an independent validation network (`Chai-1 ipTM`). Single-pass conservative edits restricted to distal solvent-exposed sites (dashed arrows, `C1`, `C2`, `C10`, `C16`, and `C24`) remove chemical liabilities while remaining well above `Chai-1 ipTM = 0.60`, whereas multi-round surface optimization guided solely by `ESMFold2` (`C6` and `C88`, solid trajectories) suffers severe confidence collapse in `Chai-1`. **(B)** Round-by-round divergence between `ESMFold2 ipSAE` (solid curves, plateauing at 0.85–0.89) and `Chai-1 ipTM` (dashed curves, dropping to 0.44 in `C6` and 0.43 in `C88`). **(C)** Spatial distribution of mutated positions (gold `Cα` spheres) on receptor-superimposed complexes: all 10 edited residues in `C1` reside on the distal solvent-facing shell (`≥ 8.1 Å` from the receptor epitope), whereas the 14 cumulative substitutions in `C88` (round 11) encroach to within `6.5 Å` of the orthosteric interface rim.

---

### Figure 3 | Atomic interface recognition of lead miniprotein `C1` bound to human IL-7Rα

![Figure 3: Predicted C1–IL-7Rα complex and atomic interface interactions](docs/figures/main_fig2_hero_atomic_binding.png)

**Figure 3 | Structural basis of `IL-7Rα` recognition in the predicted `C1` complex.** **(A)** Overall complex topology showing `C1` (navy) engaging the inter-domain `D1–D2` elbow of wild-type–reverted human `IL-7Rα` (light gray), maintaining `11.1 Å` heavy-atom clearance from crystallographic `NAG` glycans (`Asn29` and `Asn131`, purple ball-and-stick) with wild-type `Ile66` situated `27.6 Å` away. **(B)** Peripheral polar salt-bridge and hydrogen-bond clamp anchored by binder `Lys93` (teal sticks) coordinating receptor `Asp102` (`2.2 Å`) and `Thr104` (`3.4 Å`, amber sticks), reinforced by `Gln65`–`Gly55` (`3.4 Å`). **(C)** Central hydrophobic packing (`Ala8`, `Leu17`, `Val20`) against the golden receptor hotspot triad pocket (`Val58*`, `Leu80*`, and `Tyr139*`), flanked by bidentate sidechain-to-backbone hydrogen bonds from binder `Asn16` to receptor `Leu81` N (`2.7 Å`) and `Phe79` O (`3.1 Å`). Across 10 ns explicit-solvent MD, the `C1` interface sustains a mean of 9.1 inter-chain hydrogen bonds and 3.6 salt bridges.

---

### Figure 4 | Empirical ensemble calibration and 3D structural landscape of the *de novo* portfolio

![Figure 4: Calibration of ensemble interface scores and 3D scaffold landscape](docs/figures/main_fig3_peak_valley_map.png)

**Figure 4 | Empirical calibration of multi-predictor confidence and 3D structural diversity of the selected portfolio.** **(A)** Kernel-smoothed empirical binding surface over ten-predictor mean `ipSAE` versus worst-predictor `min ipSAE` across replicate-concordant experimentally tested `IL-7Rα` designs (`n = 74`: 35 binders, 39 non-binders), with 3D bound complex vignettes contrasting a `Q1` valley non-binder against a `Q5` consensus binder; pruning the lowest quintile (`Q1`) removes 15/15 non-binders on the left while retaining 35/35 confirmed binders on the right. **(B)** Experimental binding rate stratified across `ipSAE` quintiles (`0/15` to `10/14`; error bars, Wilson 95% CIs; dashed line, 47% cohort mean). **(C)** Nested leave-one-out cross-validated `AUROC` and 95% CIs across experimental cohorts. **(D)** Projection of our 51 non-redundant clean clusters and 20 selected leads onto the shared three-predictor consensus coordinate (`ESMFold2`, `Protenix`, `Boltz-2`), surrounded by diverse 3D bound complex scaffolds (`Lead C1`, `C42`, `C26`, and `C2`).

---

## Supplementary Figures

### Figure S1 | Structural comparison of experimental IL-7Rα conformations and template selection

![Figure S1: Experimental crystal structures of human IL-7Rα](docs/figures/supplementary/supp_fig1_target_pdb_rationale.png)

**Figure S1 | Resolution, thermal factors, and epitope geometry across experimental human `IL-7Rα` structures.** Comparison of unbound (`3UP1`), `IL-7`–bound (`3DI2`, `3DI3`), `TSLP` ternary (`5J11`), antibody-bound (`6P50`, `6P67`), and antagonist miniprotein-bound (`7OPB`) crystal states, motivating selection of wild-type–reverted `3DI3` chain B (`Ile66`).

---

### Figure S2 | Multi-predictor agreement, generative scaffold folds, and target-templated AlphaFold2 self-consistency

![Figure S2: Cross-model confidence landscape and AlphaFold2 evaluation](docs/figures/supplementary/supp_fig2_four_model_landscape.png)

**Figure S2 | Cross-model validation, representative 3D folds, and `AF2-initial-guess` assessment across 53 non-redundant structural clusters.** **(A)** Five-seed `ESMFold2 ipSAE` mean versus `min(Protenix, Boltz-2) ipSAE` colored by `Chai-1 ipTM` (`Lead C1` complex inset). **(B)** Generative methodology, chain-length distribution (`55–97` residues, `0-Cys`), and representative 3D folds across `PXDesign`, `Boltz-2`, and `BindCraft`. **(C)** Target-templated `AlphaFold2` (`AF2-initial-guess`) evaluation: 50/53 (94.3%) cluster representatives satisfy all five monomer and interface self-consistency criteria (`Lead C1`: `ipAE = 4.84 Å`, `pLDDT = 0.950`).

---

### Figure S3 | Backbone conformational plasticity and 3D `Tyr139` hinge superposition across nine receptor chains

![Figure S3: Receptor backbone conformational plasticity](docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png)

**Figure S3 | Residue-level backbone variability and 3D structural superposition across seven PDB entries (nine receptor chains).** **(A)** Per-residue `Cα` deviation relative to `3DI3`, showing variability localized to distal loops. **(B)** 3D structural superposition of cytokine-bound (`3DI3`), apo (`3UP1` chain B), and minibinder-bound (`7OPB` chain A) conformers illustrating the crystal-packing–induced `4.55 Å Tyr139` loop swing alongside rigid `Val58`/`Leu80` geometry. **(C)** Global `D1–D2` core `Cα RMSD` (193 residues) versus 16-residue orthosteric epitope `Cα RMSD`.

---

### Figure S4 | Unified benchmarking against published binders and candidate filtering progression

![Figure S4: Benchmarking against experimentally validated IL-7Rα binders](docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png)

**Figure S4 | Benchmarking against published `IL-7Rα` binders, 3D structural comparisons, and filtering funnel.** **(A)** Unified `ESMFold2` interface scores comparing our 20 selected leads against 38 experimentally validated binders (`AlphaProteo`, `PXDesign`, `Cao 2022`, and `RFdiffusion`, with representative 3D folds above each group; `Lead C1` five-seed mean: `0.898` vs. published max `0.888`). **(B)** Stage-by-stage retention from 528 four-model candidates to the 20 diverse leads (`Lead C1`, `C42`, `C2` complex insets).

---

### Figure S5 | Membrane-proximal steric compatibility on the `9XEA` homodimer and `C42` interface

![Figure S5: Transmembrane dimer steric placement and C42 interface](docs/figures/supplementary/supp_fig5_9xea_and_c42.png)

**Figure S5 | Cell-surface membrane compatibility and atomic interaction network of candidate `C42`.** **(A)** Rigid-body superposition of `C1`–IL-7Rα onto the solution-NMR transmembrane homodimer (`9XEA`, 15 models): all 300 assemblies reside `+18.5 Å` to `+61.5 Å` above the `z = 0` outer leaflet (`+55.4 Å` for `C1`). **(B)** Direct-pointed atomic interaction network of diffusion-derived binder `C42` against the receptor hotspot triad (`Val58*`, `Leu80*`, `Tyr139*`) and flanking polar residues (`0.76 Å` fold RMSD, 9.2 H-bonds, and 3.9 salt bridges across 10 ns MD).

---

## Design Methodology

To provide a direct physical and geometric guide to the mathematical formulations below, the schematic diagram illustrates how cysteine-free simplex gradient optimization and integer-programming selection map onto 3D protein structures:

![Visual schematic of the mathematical design and selection models](docs/figures/method_fig_math_framework.png)

**Schematic Overview | Physical interpretation of the two mathematical models.** **(A) Continuous-relaxation design & spatial masking (Equation 1):** Each mutable residue position is parameterized on the 19-letter cysteine-free probability simplex $\Delta^{18}$ (`Cys ≡ 0` masked column) and annealed ($\tau \downarrow 0$) under structural gradients that drive hotspot packing ($-w_{\mathrm{ipSAE}}\cdot\mathrm{ipSAE}$), fold/pose rigidity ($+\mathrm{iPAE}+\mathcal{L}_{\mathrm{self}}$), and N-glycan clearance ($+\mathcal{L}_{\mathrm{clash}}$); during conservative surface redesign, a two-zone spatial mask freezes the `< 8.0 Å` interface core (navy) while scrubbing chemical liabilities on the `≥ 8.0 Å` solvent shell (gold spheres). **(B) Diversity-constrained 0–1 MILP selection (Equation 2):** Over the sequence-similarity conflict graph $G=(\mathcal{P}, \mathcal{E}_{\mathrm{sim}})$ of 53 validated candidates, pairwise exclusion constraints ($x_i + x_j \le 1$) prevent homologous clones while maximizing multi-predictor and MD utility ($\sum u_i x_i$) across multiple generative families ($\sum y_k \ge M_{\min}$) to select 20 non-redundant 3D scaffolds (`Lead C1`, `C42`, `C26`).

### 1. Continuous-Relaxation Sequence Optimization on the Cysteine-Free Probability Simplex

During gradient-based folding-trunk hallucination and variable-region redesign, free cysteines are excluded *a priori* to prevent oxidative misfolding and intermolecular disulfide scrambling by constraining each mutable position to the 19-dimensional cysteine-free probability simplex:

```math
\Delta^{18} = \left\{ \mathbf{p} \in \mathbb{R}^{19}_{\ge 0} \;\middle|\; \sum_{k=1}^{19} p_k = 1 \right\}
```

Optimization proceeds via accelerated proximal gradient descent under a two-stage temperature annealing schedule (100 soft exploration steps followed by 20 sharp projection steps) over a composite structural and evolutionary objective:

```math
\mathcal{L}(\mathbf{P}_{19}) = 0.5\,\mathcal{L}_{\mathrm{within}} + 0.8\,\mathcal{L}_{\mathrm{contact}}(\mathcal{I}_{\mathrm{var}}, \mathcal{I}_{\mathrm{epitope}}) + 0.2\,\mathcal{L}_{R_g} + 0.05\,\mathcal{L}_{\mathrm{inter\text{-}PAE}} + 0.04\,\mathcal{L}_{\mathrm{ipTM}} + \lambda_{\mathrm{PLL}}\,\mathcal{L}_{\mathrm{ESMC\text{-}6B}}
```

where the monomer contact (`within`) and radius-of-gyration (`Rg`) terms enforce fold compactness, the interface contact potential (`contact`) drives close packing between mutable binder positions and target epitope hotspots, the inter-chain aligned error (`inter-PAE`) and interface template-modeling (`ipTM`) terms sharpen complex confidence, and the protein language model pseudo-log-likelihood (`ESMC-6B`) regularizes evolutionary plausibility. Prior to final sequence decoding, residual deamidation (`NG`/`NS`), isomerization (`DG`), and cryptic N-glycosylation (`NxS/T`) motifs are removed at high-entropy positions guided by the position-specific probability distribution.

### 2. Diversity-Constrained Combinatorial Selection via Mixed-Integer Linear Programming

To prevent greedy ranking from collapsing candidate selection onto a single backbone family, the final 20-design panel is selected from the biophysically validated candidate pool by solving a binary mixed-integer linear program:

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
