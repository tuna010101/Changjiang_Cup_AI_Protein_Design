# *De Novo* Design of Cysteine-Free Miniprotein Binders Targeting Human IL-7Rα

**[简体中文](README.md) | English**

Human interleukin-7 receptor-α (**IL-7Rα**, UniProt `P16871`) mediates lymphocyte development and peripheral T-cell homeostasis, representing an established therapeutic target in acute lymphoblastic leukemia and autoimmune disease. Designing *de novo* miniprotein binders against its native cytokine-binding interface without experimental affinity maturation poses three coupled biophysical and computational challenges: first, the orthosteric epitope resides at a moderately hydrophobic inter-domain elbow between two fibronectin type-III domains (`D1–D2`) flanked by four N-linked glycosylation sequons that create steric barriers; second, iterative sequence optimization guided by a single deep-learning structure predictor frequently enriches predictor-specific false positives; and third, *de novo* surface sequences readily accumulate chemical liabilities such as asparagine deamidation and cryptic glycosylation motifs.

Here we integrate multi-paradigm backbone generation with cysteine-free (`0-Cys`) probability-simplex gradient hallucination, introduce a **core-frozen (`< 8.0 Å`) conservative surface redesign** strategy, and combine cross-model structural consistency filtering across five independent folding networks, empirical threshold calibration on experimentally tested `IL-7Rα` cohorts, and all-atom explicit-solvent molecular dynamics (`MD`) simulations. Starting from 3,513 unique cysteine-free candidates, this workflow identifies a structurally diverse panel of 20 conformationally stable miniprotein binders (`< 50%` pairwise sequence identity and `≤ 70%` sequence identity to previously reported binders). Developed for all seven target tracks of the **Changjiang Cup AI Protein Design Competition**, this repository centers on **IL-7Rα** as the primary methodological showcase while applying the same computational design and multi-predictor screening pipeline to the remaining six competition tracks—`EGFR`, `TNF-α`, `GLP-1R`, `TfR1`, `TL1A`, and `TNFR1` single-domain antibody (`VHH`) and miniprotein campaigns (archived in [`other_tracks/`](other_tracks/)).

---

## Main Figures

### Figure 1 | Multi-paradigm *de novo* design, sequence and topological diversity, and explicit-solvent MD evaluation

![Figure 1: De novo design, sequence and topological diversity, and explicit-solvent MD evaluation](docs/figures/main_fig0_pipeline_architecture.png)

**Figure 1 | *De novo* design workflow, sequence and structural diversity, and explicit-solvent MD characterization of cysteine-free `IL-7Rα` miniprotein binders (`A–I`).** **(A)** Four-stage computational design and multi-tier filtering pipeline: (1) multi-paradigm cysteine-free (`0-Cys`) generation (`3,513` unique sequences) screened into a `528`-design core evaluation library targeting the wild-type–reverted `IL-7Rα` (PDB `3DI3`) `D1–D2` hotspot triad with `≥ 8.0 Å` glycan clearance (`N29`/`N131`); (2) core-frozen (`< 8.0 Å`, navy) outer-shell sequence refinement (`≥ 8.0 Å`, gold) and four-predictor consensus filtering (`528 → 84`), clustered into `53` non-redundant structural representatives; (3) multi-seed five-predictor verification (`50/53` passing `AF2-initial-guess`), 10 ns explicit-solvent MD, and steric placement on the full-length transmembrane homodimer (PDB `9XEA`, `+55.4 Å` above the outer leaflet); and (4) `0–1` mixed-integer linear programming (`MILP`) selection of `20` non-redundant leads (`53 → 20`, exemplified by `Lead C1`, `C42`, `C26`, and `C145`). **(B)** Radial spatial distribution of interface contacts and redesigned positions in `Lead C1` (`96 aa`, outer segments denote α-helices `H1–H4`): all residues within `< 8.0 Å` of `IL-7Rα` are held fixed (navy), confining all 10 surface substitutions (gold circles and radial callouts) to the `≥ 8.0 Å` solvent-exposed shell. **(C)** Pairwise sequence-homology exclusion network `G = (P, E_sim)` across the 84 four-predictor–validated candidates (`143` exclusion edges `x_i + x_j ≤ 1` enforcing `< 50%` pairwise global sequence identity), from which global optimization selects 20 non-redundant designs (`x_i = 1`, filled nodes) spanning all six generative routes. **(D)** Complete-linkage hierarchically clustered `20 × 20` lower-triangular pairwise global sequence identity matrix for the selected panel (left; all 190 pairs `< 50%`, range `19.8%–47.9%`) and pairwise sequence divergence across all 190 pairs for unconstrained greedy top-20 ranking versus `0–1 MILP` selection (right; points, individual pairs; vertical bars and open circles, interquartile range and median; shaded envelopes, kernel density estimates; `0–1 MILP` range `52%–80%`, median `68%`). **(E)** Predicted monomer backbone structures of all 20 selected cysteine-free miniproteins displayed at a uniform physical scale and stratified into four-helix bundles (`4H`, `n = 10`, `70–96 aa`, left) and three-helix bundles (`3H`, `n = 10`, `62–92 aa`, right), colored by generative origin. **(F)** Distribution of our 51 non-redundant clusters and 20 selected leads across the three-predictor (`ESMFold2`, `Protenix`, `Boltz-2`) mean-versus-minimum `ipSAE` plane overlaid on experimentally tested `IL-7Rα` binders and non-binders, alongside predicted complex structures of `Lead C1`, `C26`, `C42`, and `C2`. **(G)** Cross-predictor structural concordance across five independent folding networks (`ESMFold2`, `Protenix`, `Boltz-2`, `Chai-1`, and `AF2-initial-guess`) for the selected panel (`n = 20`); dashed line and shaded band indicate the median and interquartile range (`IQR`), and solid traces denote `Lead C1` and `C42`. **(H)** Backbone `Cα RMSD` distributions across 10 ns explicit-solvent MD simulations (`310 K`, `0.15 M NaCl`, `Amber14/TIP3P`, `n = 20`) for the helical core, full-trajectory mean, and final 2 ns window (points, individual designs; horizontal bars and open circles, `IQR` and median; shaded curves, kernel density estimates; all designs `< 2.0 Å`; inset, `Lead C1` monomer). **(I)** Two-dimensional conformational free-energy projection (`ΔG = -k_B T ln(P / P_max)`) of `Lead C1` over hotspot-triad and polar-clamp distances across 10 ns explicit-solvent MD (`500` production frames), with univariate marginal kernel density distributions shown along the top and right axes (`< 1 k_B T` native basin minimum marked by the gold diamond).

---

### Figure 2 | Conservative outer-shell redesign preserves cross-predictor generalization over single-model iterative optimization

![Figure 2: Conservative shell redesign versus single-model iterative optimization](docs/figures/main_fig1_evolution_ingenuity.png)

**Figure 2 | Conservative distal shell refinement prevents cross-predictor degradation induced by multi-round single-model optimization (`A–F`).** **(A)** Optimization trajectories in guiding (`ESMFold2 ipSAE`) versus independent validation (`Chai-1 ipTM`) score space: single-pass distal shell edits (`C1`, `C2`, `C10`, `C16`, `C24`) retain `Chai-1 ipTM ≥ 0.60` (horizontal dashed line), whereas multi-round single-predictor lineages (`C6` rounds 1–5; `C88` parent to round 13) degrade below `0.60`. **(B)** Spatial minimum distance and angular distribution of substituted residues relative to the `IL-7Rα` orthosteric hotspot center (red dashed circle marks the `8.0 Å` core-lock boundary): all `Lead C1` (10 sites, minimum `8.1 Å`) and `C2` (`Asn12`, `8.4 Å`) substitutions lie outside the frozen core, whereas `C88` round-11 substitutions encroach to `6.5 Å`. **(C)** Per-round independent `Chai-1 ipTM` trajectories across 26 lineages subjected to `R1–R13` single-predictor iterative surface optimization (bottom) and corresponding fraction of lineages retaining `Chai-1 ipTM ≥ 0.60` at each round (top). **(D)** Divergence between the guiding score (`ESMFold2 ipSAE`, solid lines) and independent score (`Chai-1 ipTM`, dashed lines) across optimization rounds in representative lineages `C6` (`R1–R5`) and `C88` (`P–R13`). **(E)** Receptor-aligned complex structures of conservative outer-shell designs `Lead C1` (arrows marking all 10 distal shell substitutions `Ser1`, `Lys3`, `Glu30`, `Lys31`, `Glu34`, `Lys38`, `Lys46`, `Glu56`, `Glu57`, `Glu75`, all `≥ 8.1 Å` from the epitope) and `C2` (`Asn12`), with the 10 residue indices mapped onto the four α-helices (`H1–H4`, `1–96 aa`) of `Lead C1` below. **(F)** Predicted complex structures of multi-round variants `C88 R11` (`6.5 Å` minimum epitope distance) and `C6 R2` illustrating cumulative mutation encroachment along the interface rim.

---

### Figure 3 | Atomic interface recognition, MD conformational stability, and membrane compatibility of `Lead C1`

![Figure 3: Predicted C1–IL-7Rα complex and atomic interface interactions](docs/figures/main_fig2_hero_atomic_binding.png)

**Figure 3 | Atomic-level recognition, local conformational free-energy surface, and full-length membrane receptor compatibility of `Lead C1` (`A–F`).** **(A)** Overall predicted `Lead C1`–`IL-7Rα` complex at the `D1–D2` inter-domain elbow, maintaining `11.1 Å` minimum heavy-atom clearance from crystal N-glycans (`Asn29`/`Asn131`) and `27.6 Å` separation from wild-type–reverted `Ile66` (scale bar, `10 Å`). **(B)** Peripheral polar interaction network in which `C1` `Lys93` coordinates receptor `Asp102` (`2.2 Å`) and `Thr104` (`3.4 Å`), complemented by a `Gln65`–`Gly55` hydrogen bond (`3.4 Å`). **(C)** Hydrophobic packing against the `IL-7Rα` hotspot triad (`Val58*`, `Leu80*`, `Tyr139*`) reinforced by bidentate hydrogen bonding from `C1` `Asn16` to receptor backbone atoms `Leu81` N (`2.7 Å`) and `Phe79` O (`3.1 Å`). **(D)** Inter-chain residue–residue contact matrix encoding static minimum heavy-atom distance (color scale) and 10 ns explicit-solvent MD contact persistence (circle area proportional to fraction of frames at `< 4.5 Å`; `*` denotes polar hydrogen-bond or salt-bridge pairs at `≤ 3.6 Å`). **(E)** Two-dimensional conformational free-energy projection (`ΔG`, in `k_B T`, with univariate marginal kernel density curves along the top and right axes) over mean hotspot-triad and polar-clamp distances across 10 ns explicit-solvent MD (`500` production frames), resolving a single `< 1 k_B T` bound-state basin. **(F)** Rigid-body superposition of the `Lead C1`–`IL-7Rα` ectodomain complex onto the full-length solution-NMR transmembrane homodimer (PDB `9XEA`, left; `+55.4 Å` clearance above the `z = 0 Å` outer membrane leaflet) and vertical membrane-clearance intervals across all 300 assemblies (`20` selected designs × `15` NMR conformers, right; points and horizontal bars denote median and minimum–maximum range across the 15 conformers; `Lead C1` median `+55.0 Å`).

---

### Figure 4 | Empirical calibration on wet-lab cohorts, benchmarking against published binders, and cross-model consistency

![Figure 4: Calibration of ensemble interface scores and benchmarking against published binders](docs/figures/main_fig3_peak_valley_map.png)

**Figure 4 | Multi-predictor calibration on experimental `IL-7Rα` cohorts, unified benchmarking against published binders, and `AlphaFold2` self-consistency (`A–F`).** **(A)** Nadaraya–Watson kernel-estimated binding probability contours over ten-predictor mean `ipSAE` versus minimum single-predictor `ipSAE` on replicate-concordant experimentally tested `IL-7Rα` designs (`n = 74`: 35 binders, 39 non-binders; shaded only within the local sixth-nearest-neighbor data-support domain), shown with representative `Q1` and `Q5` complex poses; excluding the lowest ensemble quintile (`Q1`, left of vertical dashed line) eliminates 15/15 non-binders while retaining 35/35 true binders. **(B)** Observed experimental binding rates across ensemble `ipSAE` quintiles (`Q1 = 0/15` to `Q5 = 10/14`; error bars denote binomial Wilson 95% confidence intervals; dashed line marks `47%` cohort prevalence). **(C)** Zero-leakage nested leave-one-out cross-validated `AUROC` across experimental cohorts and the independent holdout set (points and diamond, point estimates; error bars, 2,000-replicate stratified bootstrap 95% confidence intervals; vertical dashed line, `0.50` random baseline). **(D)** Unified `ESMFold2 ipSAE` comparison between our 20 selected designs and 38 experimentally validated `IL-7Rα` binders from prior studies (`AlphaProteo` `n = 3`, `PXDesign` `n = 1`, `Cao 2022` `n = 2`, `RFdiffusion` `n = 32`; kernel density envelopes and interquartile boxes are shown for groups with `n ≥ 8`, and individual points with median bars for `n < 8`; published maximum `0.888`, `Lead C1` five-seed mean `0.898`). **(E)** Target-templated `AF2-initial-guess` self-consistency across the 53 non-redundant cluster representatives (`ipAE` versus binder `pLDDT`, colored by monomer-to-complex fold `RMSD`; `50/53` pass all five thresholds, with `Lead C1` at `ipAE = 4.84 Å`). **(F)** Distribution of our 51 clean clusters and 20 selected designs in three-predictor (`ESMFold2`, `Protenix`, `Boltz-2`) mean-versus-minimum `ipSAE` space alongside four representative bound complexes (`Lead C1`, `C26`, `C42`, `C2`).

---

## Why High-Scoring Candidates Were Excluded from the Final 20

In *de novo* protein design, high scores on any single structure predictor (such as `ESMFold2 ipSAE`) do not guarantee cross-model structural consistency, chemical developability, or portfolio diversity. Auditing all **271 high-scoring candidates** (`ESMFold2 ipSAE ≥ 0.80`) in the `528`-design core evaluation library reveals that **258 high-scoring designs were excluded** from the final 20-member panel for four quantitative reasons:

![Figure 5: Exclusion breakdown and multi-gate audit of high-scoring non-selected candidates](docs/figures/main_fig4_exclusion_analysis.png)

**Figure 5 | Quantitative breakdown of why high-`ESMFold2` candidates were excluded from the final 20-design panel (`A–D`).** **(A)** Primary exclusion gates across the 258 excluded candidates with `ESMFold2 ipSAE ≥ 0.80`: `Protenix`/`Boltz-2 < 0.75` (`100`, `38.8%`), multiple orthogonal predictors below threshold (`85`, `32.9%`), passed all four predictors but displaced by `0–1 MILP` `< 50%` homology or family/topology quota constraints (`42`, `16.3%`), `Chai-1 < 0.60` only (`21`, `8.1%`), and chemical liability or glycan-clearance failure (`10`, `3.9%`). **(B)** Joint distribution of `min(Protenix, Boltz-2) ipSAE` versus `Chai-1 ipTM` across all 271 high-`ESMFold2` designs (dashed lines denote `0.75` and `0.60` thresholds; callouts highlight `Lead C1`, its unrefined `NG`-bearing parent `C1 parent`, its `≥ 50%`-identical sibling `C1 sibling`, and `L80_combo_3` failing `Chai-1`). **(C)** Distribution of the 53 non-redundant deep-validation cluster representatives across five-seed `ESMFold2 ipSAE` mean versus three-seed orthogonal floor `min(Protenix, Boltz-2, Chai-1)`, separating selected leads (`20`), quota-capped eligible clusters, backup alternates (`C45`), multi-seed `< 2/3` failures (`C36`), and `AF2-initial-guess` failures. **(D)** Multi-gate pass/fail profile of seven representative high-scoring excluded designs relative to `Lead C1`.

---

## Supplementary Figures

### Figure S1 | Structural comparison of experimental IL-7Rα conformations and template selection

![Figure S1: Experimental crystal structures of human IL-7Rα](docs/figures/supplementary/supp_fig1_target_pdb_rationale.png)

**Figure S1 | Crystallographic resolution, thermal mobility, epitope displacement, and steric state compatibility across experimental human `IL-7Rα` structures (`A–D`).** **(A)** Diffraction resolution versus mean 16-residue orthosteric epitope `Cα` B-factor across unbound (`3UP1`), `IL-7`–bound (`3DI2`, `3DI3`), `TSLP` ternary (`5J11`), antibody-bound (`6P50`, `6P67`), and antagonist miniprotein-bound (`7OPB`) crystal chains (`*` marks the selected wild-type–reverted `3DI3` chain B template). **(B)** `D2`-superposed backbone ensemble illustrating inter-domain hinge geometry and hotspot triad positioning across functional states. **(C)** `Cα` displacement matrix relative to unbound `3UP1` chain A across the full epitope and hotspot residues `Val58`, `Leu80`, and `Tyr139`. **(D)** Fraction of the 20 selected designs remaining clash-free upon rigid-body transplantation onto each experimental receptor conformation and mapped crystal glycan state.

---

### Figure S2 | Cross-predictor confidence landscape, generative composition, and AlphaFold2 self-consistency

![Figure S2: Cross-model confidence landscape and AlphaFold2 evaluation](docs/figures/supplementary/supp_fig2_four_model_landscape.png)

**Figure S2 | Multi-predictor evaluation, chain-length and route composition, and `AF2-initial-guess` verification across 53 non-redundant structural clusters (`A–C`).** **(A)** Five-seed mean `ESMFold2 ipSAE` versus worst orthogonal score `min(Protenix, Boltz-2) ipSAE`, colored by `Chai-1 ipTM` (dashed lines indicate `0.75` thresholds). **(B)** Candidate counts, sequence length distributions, and representative predicted folds across generative and refinement routes. **(C)** Target-templated `AlphaFold2` (`AF2-initial-guess`) assessment (`50/53` clusters pass all five monomer and interface self-consistency thresholds).

---

### Figure S3 | Backbone conformational variability and `Tyr139` loop displacement across nine receptor chains

![Figure S3: Receptor backbone conformational variability](docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png)

**Figure S3 | Residue-level backbone displacement and `Tyr139` loop flexibility across seven PDB entries (nine experimental receptor chains) (`A–C`).** **(A)** Per-residue `Cα` deviation relative to the wild-type–reverted `3DI3` chain B template (shaded intervals mark orthosteric epitope segments). **(B)** Local structural superposition of `3DI3` chain B, unbound `3UP1` chain B (exhibiting a `4.55 Å Tyr139` loop shift associated with crystal packing), and miniprotein-bound `7OPB` chain A, highlighting the positional rigidity of `Val58` and `Leu80`. **(C)** Comparison of global `D1–D2` core `Cα RMSD` and 16-residue orthosteric epitope `Cα RMSD` across receptor chains.

---

### Figure S4 | Unified benchmarking against published binders and stage-by-stage filtering retention

![Figure S4: Benchmarking against experimentally validated IL-7Rα binders](docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png)

**Figure S4 | Standardized `ESMFold2` comparison against published `IL-7Rα` binders and candidate retention across selection gates (`A–B`).** **(A)** `ESMFold2 ipSAE` distributions across 38 experimentally confirmed `IL-7Rα` binders from prior studies and our 20 selected designs (kernel density envelopes and interquartile boxes for `n ≥ 8`; individual points and medians for `n < 8`), paired with top-scoring predicted complex structures from each source. **(B)** Sequential candidate retention from 528 four-predictor–evaluated designs through orthogonal confidence, chemical liability, sequence novelty, explicit-solvent MD, and `0–1 MILP` diversity constraints to the final 20-design panel.

---

### Figure S5 | Membrane-proximal steric compatibility on the `9XEA` homodimer and `C42` binding interface

![Figure S5: Transmembrane dimer steric placement and C42 interface](docs/figures/supplementary/supp_fig5_9xea_and_c42.png)

**Figure S5 | Cell-surface membrane clearance on the full-length `9XEA` homodimer and atomic interface architecture of candidate `C42` (`A–B`).** **(A)** Symmetric rigid-body placement of `Lead C1`–`IL-7Rα` ectodomain complexes onto the solution-NMR transmembrane homodimer (PDB `9XEA`, maintaining `+55.4 Å` minimum clearance above the `z = 0 Å` outer membrane leaflet). **(B)** Atomic hydrogen-bond, salt-bridge, and hydrophobic packing network of diffusion-derived candidate `C42` against the `IL-7Rα` hotspot triad (`Val58*`, `Leu80*`, `Tyr139*`) and flanking polar residues (`0.76 Å` binder backbone `RMSD`, mean `9.2` inter-chain H-bonds, and `3.9` salt bridges across 10 ns explicit-solvent MD).

---

## Design Methodology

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

![Figure M1: Cysteine-free probability simplex optimization mechanism and convergence](docs/figures/method_fig1_simplex_optimization.png)

**Figure M1 | Mechanism and empirical characterization of cysteine-free (`Δ¹⁸`) probability-simplex sequence optimization (`A–C`).** **(A)** Schematic of Eq. (1): 19-amino-acid probability vectors `P_19 ∈ (Δ¹⁸)^L` (`Cys = 0`) undergo two-stage temperature annealing (`τ: 1.0 → 0.01`) and Euclidean proximal projection under coupled differentiable objectives for epitope contact (`0.8 L_contact`), fold compactness (`0.5 L_within + 0.2 L_Rg`), and inter-chain alignment/language-model regularization (`0.05 L_inter-PAE + λ L_ESMC-6B`), paired with `< 8.0 Å` core-locked outer-shell refinement. **(B)** Bivariate kernel density distribution of terminal composite loss `L(P_19)` versus `inter-PAE` across 220 `Δ¹⁸` trajectories with univariate marginal distributions (converging to `< 5.0 Å`). **(C)** Secondary-structure segmentation (`H1–H4`, `1–96 aa`) and 10 distal edit positions of `Lead C1` (top) paired with seven-class amino-acid composition comparing frozen core (`< 8.0 Å`) and solvent-exposed shell (`≥ 8.0 Å`) positions across the 20 selected complexes (`Cys = 0.0%`, bottom).

### 2. Diversity-Constrained Combinatorial Selection via Mixed-Integer Linear Programming

To prevent greedy ranking from collapsing candidate selection onto a single backbone family, the final 20-design panel is selected from the biophysically validated candidate pool `P` by solving a binary mixed-integer linear program:

```math
\max_{\mathbf{x} \in \{0,1\}^{|\mathcal{P}|},\; \mathbf{y} \in \{0,1\}^{|\mathcal{F}|}} \sum_{i \in \mathcal{P}} \left( W_{\mathrm{cap}} + S_{\mathrm{consensus}}(i) \right) x_i \quad \text{s.t.} \quad \sum_{i \in \mathcal{P}} x_i \le 20, \quad x_i + x_j \le 1 \;\;\forall (i,j) \in \mathcal{E}_{\mathrm{sim}}, \quad \sum_{k \in \mathcal{F}} y_k \ge M_{\min}
```

where binary variable `x_i ∈ {0, 1}` indicates selection of candidate `i`, `S_consensus(i)` denotes its multi-predictor structural consensus score, `W_cap` prioritizes full panel capacity, conflict set `E_sim` encodes pairwise sequence-identity exclusions (`≥ 50%` global sequence identity, guaranteeing `< 50%` pairwise identity across all selected candidates), and indicator variables `y_k ∈ {0, 1}` enforce coverage of at least `M_min` distinct generative and structural families.

![Figure M2: 0-1 MILP combinatorial selection mechanism and homology exclusion](docs/figures/method_fig2_milp_selection.png)

**Figure M2 | Mechanism and empirical diversity guarantees of `0–1 MILP` combinatorial portfolio selection (`A–C`).** **(A)** Schematic of Eq. (2) on the 84-candidate sequence-homology conflict graph `G = (P, E_sim)` (`≥ 50%` global sequence identity exclusion edges `x_i + x_j ≤ 1`), selecting 20 non-redundant leads (`x_i = 1`, filled nodes) spanning all six generative routes (exemplified by `Lead C1`, `C42`, `C26`, and `C2`). **(B)** Hierarchically clustered `53 × 53` pairwise global sequence identity matrix annotated by generative origin and `0–1 MILP` selection status. **(C)** Pairwise global sequence identity distributions across all 190 pairs and route coverage comparing unconstrained greedy top-20 ranking (max `0.99`, `2/6` routes) against `0–1 MILP` selection (all 190 pairs `< 0.50`, max `0.48`, `6/6` routes).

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
