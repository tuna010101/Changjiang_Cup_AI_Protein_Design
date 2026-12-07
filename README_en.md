# *De Novo* Design of Cysteine-Free Miniprotein Binders Targeting Human Interleukin-7 Receptor-α

**[简体中文](README.md) | English** · [Main Figures](#main-figures) · [Supplementary Figures](#supplementary-figures) · [Design Methodology](#design-methodology) · [Multi-Target Campaigns (6 Tracks)](other_tracks/) · [Repository Guide](#repository-guide)

Human interleukin-7 receptor-α (**IL-7Rα**, UniProt `P16871`) mediates lymphocyte development and peripheral T-cell homeostasis, representing an established therapeutic target in acute lymphoblastic leukemia and autoimmune disease. Designing *de novo* miniprotein binders against its native cytokine-binding interface without experimental affinity maturation poses three coupled biophysical and computational challenges: first, the orthosteric epitope resides at a moderately hydrophobic inter-domain elbow between two fibronectin type-III domains (D1–D2) flanked by four N-linked glycosylation sequons that create steric barriers; second, iterative sequence optimization guided by a single deep-learning structure predictor frequently enriches predictor-specific false positives; and third, *de novo* surface sequences readily accumulate chemical liabilities such as asparagine deamidation and cryptic glycosylation motifs.

Here we integrate multi-paradigm backbone generation with cysteine-free probability-simplex gradient hallucination, introduce a **core-frozen conservative surface redesign** strategy, and combine cross-model structural consistency filtering across five independent folding networks, empirical threshold calibration on experimentally tested IL-7Rα cohorts, and all-atom explicit-solvent molecular dynamics (MD) simulations. Starting from 3,513 unique cysteine-free candidates, this workflow identifies a structurally diverse panel of 20 conformationally stable miniprotein binders (< 50% pairwise sequence identity and ≤ 70% sequence identity to previously reported binders). The same design and selection framework is further extended to single-domain antibody (VHH) and miniprotein campaigns across six additional receptor and cytokine targets (`EGFR`, `TNF-α`, `GLP-1R`, `TfR1`, `TL1A`, and `TNFR1`; archived in [`other_tracks/`](other_tracks/)).

| Dimension | Key Design Metrics & Validation Evidence |
| :--- | :--- |
| **Funnel & Compliance** | `3,513` unique disulfide-free (`0-Cys`) designs → `84` four-predictor consensus candidates (`51` clusters) → **final `20` diverse representatives** (`< 50%` pairwise sequence identity; `≤ 70%` identity to all published binders) |
| **Method & Overfitting Control** | **Cysteine-free simplex gradient optimization + core-locked (`< 8.0 Å`) conservative surface redesign**: removes deamidation and N-glycan liabilities without inducing single-predictor adversarial drift (Fig. 2), followed by global `0–1` MILP portfolio selection |
| **Lead Candidate `C1`** | 5-seed `ESMFold2 ipSAE = 0.898` (exceeding the highest published experimentally validated binder `AlphaProteo 0.888` under identical scoring, Fig. S4A), `Protenix / Boltz-2 ipSAE` floor `0.85`, `Chai-1 ipTM = 0.81`, target-templated `AlphaFold2 ipAE = 4.84 Å`, crystallographic glycan clearance `11.1 Å` |
| **Calibration & MD Validation** | Ensemble cutoff calibrated on **independent published wet-lab cohorts** (`n = 74 / 90`, `0/15` binders in bottom quintile Q1, Fig. 4); `20/20` selected designs retain fold stability across `10 ns` explicit-solvent MD (`Cα RMSD ≤ 2.0 Å`; `C1` mean `0.99 Å`, `91%` epitope contact persistence) and `+55.4 Å` membrane clearance on `9XEA` (Fig. S5) |
| **Multi-Target & Reproducibility** | Generalized across six additional receptor and cytokine targets ([`EGFR`, `TNF-α`, `GLP-1R`, `TfR1`, `TL1A`, `TNFR1`](other_tracks/); `7` tracks total); scoring tables, structural metrics, and pipelines are provided in [`scripts/`](scripts/) and [`docs/06_REPO_ARCHITECTURE_AND_REPRODUCIBILITY.md`](docs/06_REPO_ARCHITECTURE_AND_REPRODUCIBILITY.md) (raw candidate amino-acid sequences are withheld in the public repository for compliance) |

---

## Main Figures

### Figure 1 | End-to-end *de novo* generation, conservative surface redesign, and molecular dynamics validation

![Figure 1: De novo design, conservative surface redesign, and explicit-solvent MD validation](docs/figures/main_fig0_pipeline_architecture.png)

**Figure 1 | Computational design, surface refinement, and multiscale structural validation of IL-7Rα miniprotein binders.** **(A)** Four-stage design and filtering workflow: **(1) Target structure and epitope definition**—informed by a conformational comparison across nine crystal states, the IL-7–bound receptor ectodomain (PDB: `3DI3`, chain B) was reverted to wild-type human isoleucine at its crystallization-engineered surface substitution (`Ile66`), anchoring the 16-residue orthosteric IL-7 footprint and core hydrophobic triad (`Val58`, `Leu80`, `Tyr139`) while enforcing ≥ 8.0 Å heavy-atom clearance from four surrounding N-linked glycans; **(2) *De novo* sequence and structure generation**—combining backbone diffusion, inverse folding, and cysteine-free probability-simplex gradient hallucination (`PXDesign`, `RFdiffusion3`, `BindCraft`, and direct trunk optimization on `Boltz-2` / `Protenix`) to generate 3,513 unique disulfide-free candidates; **(3) Conservative surface redesign**—freezing interface core positions within 8.0 Å of the receptor epitope while selectively editing distal solvent-exposed residues to eliminate deamidation and N-glycan motifs without eroding cross-model agreement; **(4) Cross-model filtering and MD validation**—integrating five independent structure predictors (`ESMFold2`, `Protenix`, `Boltz-2`, `Chai-1`, and target-templated `AlphaFold2`), steric placement onto the solution-NMR transmembrane homodimer (PDB: `9XEA`), and unrestrained explicit-solvent MD simulations prior to global combinatorial selection of 20 low-homology candidates. **(B)** Paired comparison of independent interface confidence before (open circles) and after (filled circles; star denotes lead design `C1`) conservative surface redesign across six representative lineages (`C1`, `C2`, `C47`, `C16`, `C44`, `C10`). Left, directional lower bound of `Protenix` and `Boltz-2` interface predicted aligned error score (`ipSAE`; cutoff 0.75); right, `Chai-1` interface predicted template modeling score (`ipTM`; cutoff 0.60). Single-site deamidation removal lifts `C2` across the 0.75 `ipSAE` cutoff from 0.70 to 0.78 (+0.08), distal surface redesign rescues `C44` across the 0.60 `Chai-1` cutoff from 0.56 to 0.72 (+0.17), and outer-shell redesign eliminates a deamidation motif in lead `C1` while increasing `Chai-1 ipTM` to 0.81 (+0.03). **(C)** Binder backbone fold Cα root-mean-square deviation (RMSD) trajectories during 10 ns unrestrained explicit-solvent MD simulations (`Amber14/TIP3P`, 310 K, 0.15 M NaCl). All 20 selected candidates retain their designed fold (`Cα RMSD ≤ 2.0 Å`), with `C42` and `C1` maintaining mean backbone deviations of 0.76 Å and 0.99 Å and native epitope contact persistence of 87% and 91%, respectively.

---

### Figure 2 | Conservative outer-shell redesign preserves cross-model generalization over single-predictor iterative optimization

![Figure 2: Conservative shell redesign versus single-model iterative optimization](docs/figures/main_fig1_evolution_ingenuity.png)

**Figure 2 | Conservative distal shell editing avoids predictor-specific overfitting induced by iterative single-model optimization.** **(A)** Optimization trajectories in the plane of the guiding predictor (`ESMFold2 ipSAE`) versus an independent validation network (`Chai-1 ipTM`). Single-pass conservative edits restricted to distal solvent-exposed sites (dashed arrows from open unrefined parents to filled redesigned candidates `C1`, `C2`, `C10`, `C16`, and `C24`) remove chemical liabilities while remaining well above the `Chai-1 ipTM = 0.60` threshold. By contrast, multi-round surface optimization guided solely by `ESMFold2` (`C6` rounds 1–5 and `C88` parent through round 13, solid trajectories) sustains high `ESMFold2` scores while suffering severe confidence degradation in `Chai-1`. **(B)** Round-by-round divergence between the optimized objective (`ipSAE`, solid curves) and orthogonal interface confidence (`Chai-1 ipTM`, dashed curves) during single-model iterative optimization: while `ESMFold2 ipSAE` plateaus at 0.85–0.89, `Chai-1 ipTM` drops to 0.44 in `C6` (round 2) and 0.43 in `C88` (round 11), illustrating adversarial drift toward single-network false positives. **(C)** Spatial distribution of mutated positions (gold Cα spheres) on receptor-superimposed complex models: all 10 edited residues in `C1` reside on the distal solvent-facing shell (≥ 8.1 Å from the receptor epitope) and `C2` modifies a single surface deamidation site, whereas the 14 cumulative substitutions in `C88` (round 11) encroach to within 6.5 Å of the orthosteric interface rim.

---

### Figure 3 | Predicted interface architecture of lead miniprotein `C1` bound to human IL-7Rα

![Figure 3: Predicted C1–IL-7Rα complex and atomic interface interactions](docs/figures/main_fig2_hero_atomic_binding.png)

**Figure 3 | Structural basis of IL-7Rα recognition in the predicted `C1` complex.** **(A)** Overall complex topology showing `C1` (navy) engaging the inter-domain D1–D2 elbow of wild-type–reverted human IL-7Rα (light gray). Crystallographic N-acetylglucosamine (NAG) glycans (purple ball-and-stick) superimposed at `Asn29` and `Asn131` maintain a minimum heavy-atom clearance of 11.1 Å (11.09 Å unrounded) from the binder, and the reverted wild-type `Ile66` position lies 27.6 Å from the binding interface. **(B)** Peripheral polar salt-bridge and hydrogen-bond network anchored by binder `Lys93` coordinating receptor `Asp102` (2.2 Å) and `Thr104` (3.4 Å), reinforced by `Gln65` hydrogen-bonding to the `Gly55` backbone carbonyl (3.4 Å). **(C)** Central hydrophobic packing against the receptor hotspot triad (`Val58`, `Leu80`, and `Tyr139`), flanked by bidentate sidechain-to-backbone hydrogen bonds from binder `Asn16` to receptor `Leu81` N (2.7 Å) and `Phe79` O (3.1 Å). Across 10 ns explicit-solvent MD, the `C1` interface sustains a mean of 9.1 inter-chain hydrogen bonds and 3.6 salt bridges.

---

### Figure 4 | Empirical calibration of multi-model ensemble interface confidence on experimental binding data

![Figure 4: Calibration of ensemble interface scores on experimental IL-7Rα binding cohorts](docs/figures/main_fig3_peak_valley_map.png)

**Figure 4 | Calibration of ensemble interface confidence for pre-experimental pruning of non-binders.** **(A)** Joint distribution of the ten-predictor ensemble mean `ipSAE` (horizontal axis) and worst-case single-predictor directional `ipSAE` (vertical axis) across experimentally characterized IL-7Rα designs with replicate-concordant binding outcomes (n = 74: 35 experimentally confirmed binders, 39 non-binders; blue shading indicates kernel-smoothed local binding probability). Pruning the bottom quintile (Q1) of the ensemble mean (vertical dashed line) eliminates 15/15 experimental non-binders on the left (0/15 true binders lost) while retaining 35/35 (100%) confirmed binders on the right. **(B)** Experimental binding rate stratified by quintiles of the ensemble `ipSAE` score (0/15, 8/15, 8/15, 9/15, and 10/14 from Q1 to Q5; error bars denote Wilson 95% confidence intervals; horizontal dashed line marks the 47% cohort baseline). **(C)** Nested leave-one-out cross-validated area under the receiver operating characteristic curve (AUROC) across all tested designs (n = 90), replicate-concordant designs (n = 74; `AUROC = 0.74`, 95% CI: 0.62–0.85), generative method subsets, and an external holdout benchmark (n = 27).

---

## Supplementary Figures

### Figure S1 | Structural comparison of experimental IL-7Rα conformations and template selection

![Figure S1: Experimental crystal structures of human IL-7Rα](docs/figures/supplementary/supp_fig1_target_pdb_rationale.png)

**Figure S1 | Resolution, thermal factors, and epitope geometry across experimental human IL-7Rα structures.** Comparison of unbound (`3UP1`), IL-7–bound (`3DI2`, `3DI3`), TSLP ternary (`5J11`), antibody-bound (`6P50`, `6P67`), and antagonist miniprotein-bound (`7OPB`) crystal states. Selecting `3DI3` chain B with sequence reversion to wild-type `Ile66` preserves the native cytokine-bound D1–D2 hinge angle, crystallographic N-glycan coordinates, and complete side-chain density across `Val58`, `Leu80`, and `Tyr139`.

---

### Figure S2 | Multi-predictor agreement and target-templated AlphaFold2 self-consistency

![Figure S2: Cross-model confidence landscape and AlphaFold2 evaluation](docs/figures/supplementary/supp_fig2_four_model_landscape.png)

**Figure S2 | Cross-model validation and `AF2-initial-guess` assessment across 53 non-redundant structural clusters.** **(A)** Five-seed `ESMFold2 ipSAE` mean versus directional lower-bound `min(Protenix, Boltz-2) ipSAE`, colored by `Chai-1 ipTM` (lead `C1` marked with a star). **(B)** Generative methodology and chain-length distribution (55–97 residues, cysteine-free). **(C)** Independent evaluation with target-templated `AlphaFold2` (`AF2-initial-guess`): 50/53 (94.3%) cluster representatives satisfy all five monomer and interface self-consistency criteria (`ipAE < 7.0 Å`, binder `pLDDT > 0.90`, monomer fold `Cα RMSD < 1.5 Å`, and receptor-aligned binder `Cα RMSD < 2.5 Å`), with `C1` achieving `ipAE = 4.84 Å` and `pLDDT = 0.950`.

---

### Figure S3 | Backbone conformational plasticity across nine experimental receptor chains

![Figure S3: Receptor backbone conformational plasticity](docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png)

**Figure S3 | Residue-level backbone variability across seven PDB entries (nine receptor chains).** **(A)** Per-residue Cα deviation relative to the cytokine-bound reference state, showing that structural variability concentrates in distal solvent-exposed loops (residues 45–47 and 153) while the `Val58`/`Leu80`/`Tyr139` triad remains rigid (the `Tyr139` shift in `3UP1` chain B reflects crystal lattice packing). **(B)** Global D1–D2 core Cα RMSD (193 residues) plotted against 16-residue orthosteric epitope Cα RMSD.

---

### Figure S4 | Unified benchmarking against published binders and candidate filtering progression

![Figure S4: Benchmarking against experimentally validated IL-7Rα binders](docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png)

**Figure S4 | Benchmarking against published IL-7Rα binders and stage-by-stage filtering progression.** **(A)** Interface confidence comparison between the 20 selected candidates and 38 experimentally validated IL-7Rα binders from prior studies (Cao *et al.* 2022, Watson *et al.* `RFdiffusion` 2023, Zambaldi *et al.* `AlphaProteo` 2024, and `PXDesign` 2025) evaluated under an identical `ESMFold2` protocol (highest published reference: 0.888; `C1` five-seed mean: 0.898). **(B)** Candidate retention across chemical stability, N-glycan clearance, four-predictor consensus, sequence novelty against 15,243 public binders, `AlphaFold2` self-consistency, and diversity-constrained selection of 20 final designs.

---

### Figure S5 | Membrane-proximal steric compatibility on the `9XEA` homodimer and `C42` interface

![Figure S5: Transmembrane dimer steric placement and C42 interface](docs/figures/supplementary/supp_fig5_9xea_and_c42.png)

**Figure S5 | Cell-surface membrane compatibility and atomic interaction network of candidate `C42`.** **(A)** Rigid-body superposition of the predicted `C1`–IL-7Rα ectodomain complex onto the solution-NMR transmembrane homodimer (PDB: `9XEA`, residues `236–266`, 15 conformational models): all 300 assemblies (20 candidates × 15 NMR states) reside entirely on the extracellular side of the outer-leaflet plane (`z = 0`, minimum heavy-atom elevation +18.5 Å to +61.5 Å; +55.4 Å for `C1` on model 1). **(B)** Predicted polar and hydrophobic contacts of diffusion-derived binder `C42`, which maintains 0.76 Å internal backbone Cα RMSD, 9.2 inter-chain hydrogen bonds, and 3.9 salt bridges across 10 ns explicit-solvent MD.

---

## Design Methodology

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

where binary variable `x_i ∈ {0, 1}` indicates selection of candidate `i`, `S_consensus(i)` denotes its multi-predictor structural consensus score, `W_cap` prioritizes full panel capacity, conflict set `E_sim` encodes pairwise sequence-identity exclusions (≥ 50% global sequence identity, guaranteeing < 50% pairwise identity across all selected candidates), and indicator variables `y_k ∈ {0, 1}` enforce coverage of at least `M_min` distinct generative and structural families.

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
- **Additional Receptor & Cytokine Campaigns (`EGFR`, `TNF-α`, `GLP-1R`, `TfR1`, `TL1A`, `TNFR1`):** [`other_tracks/`](other_tracks/) · [`docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md`](docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md)

---

## References

1. McElroy, C. A., Dohm, J. A. & Walsh, S. T. R. Structural and biophysical studies of the human IL-7/IL-7Rα complex. *Structure* **17**, 54–65 (2009).
2. McElroy, C. A. *et al.* Structural reorganization of the interleukin-7 signaling complex. *Proc. Natl. Acad. Sci. USA* **109**, 2503–2508 (2012).
3. Cao, L. *et al.* Design of protein-binding proteins from the target structure alone. *Nature* **605**, 551–560 (2022).
4. Bennett, N. R. *et al.* Improving de novo protein binder design with deep learning. *Nat. Commun.* **14**, 2625 (2023).
5. Watson, J. L. *et al.* De novo design of protein structure and function with RFdiffusion. *Nature* **620**, 1089–1100 (2023).
6. Zambaldi, V. *et al.* De novo design of high-affinity protein binders with AlphaProteo. Preprint at *arXiv* https://doi.org/10.48550/arXiv.2409.08022 (2024).
7. Pacesa, M. *et al.* BindCraft: one-shot design of functional protein binders. *Nature* (2025).
