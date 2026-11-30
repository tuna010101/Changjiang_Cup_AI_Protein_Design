# *De Novo* Design of Orthogonal-Consensus Minibinders Targeting Human IL-7Rα

Calculation and structural validation repository for *de novo* cysteine-free minibinders targeting the human Interleukin-7 Receptor $\alpha$ ectodomain (**IL-7Rα**, UniProt `P16871-1`, residues `Glu21–Asp239`). Additional campaign directories for the remaining six receptor and cytokine targets (`EGFR`, `TNF-α`, `GLP-1R`, `TfR1`, `TL1A`, and `TNFR1`) are archived under [`other_tracks/`](other_tracks/).

---

## Main Figures

### Figure 1 | Conservative shell editing preserves cross-model consensus over multi-round rim saturation

![Figure 1: Conservative shell vs. multi-round rim evolution](docs/figures/main_fig1_evolution_ingenuity.png)

**Figure 1.** Comparison of two surface-optimization regimes on IL-7Rα minibinders. **Strategy 1 (Conservative shell & single-point liability rescue):** `C1` modifies only 10/96 surface positions relative to its un-evolved parent ($\ge 8.1\text{ \AA}$ from the IL-7 orthosteric epitope), and `C2`, `C10`, `C16`, `C24` apply targeted single-point deamidation/isomerization rescues. These trajectories maintain high orthogonal structure-prediction agreement (`C1` 5-seed ESMFold2 $\text{ipSAE} = 0.898$, Chai-1 $\text{ipTM} = 0.809$). **Strategy 2 (Single-oracle rim saturation):** Multi-round outer-rim evolution guided solely by ESMFold2 (`C6` R1–R5; surface family `C88` Parent–R13, $6.5\text{ \AA}$ from the epitope) inflates single-model ESMFold2 $\text{ipSAE}$ while causing severe degradation on the orthogonal Chai-1 oracle (`C6` R2 Chai-1 $\text{ipTM} = 0.441$; `C88` R11 Chai-1 $\text{ipTM} = 0.428$).

---

### Figure 2 | Atomic interface architecture of the predicted `C1`–IL-7Rα complex

![Figure 2: Predicted C1–IL-7Rα complex and atomic binding pockets](docs/figures/main_fig2_hero_atomic_binding.png)

**Figure 2.** Structural analysis of the predicted `C1`–IL-7Rα complex (`boltz2_core_L96_b011_r0__mpnn_surf_6`). **(A)** Global complex topology on the wild-type-restored receptor template (`3DI3_B_WT_I66`). Superposition of crystallographic N-acetylglucosamine (NAG) moieties at `Asn29` and `Asn131` confirms a minimum heavy-atom glycan clearance of $11.1\text{ \AA}$ ($11.09\text{ \AA}$), while the restored `Ile66` polymorph site lies $27.6\text{ \AA}$ ($27.63\text{ \AA}$) from the binder interface. **(B)** Polar salt-bridge and hydrogen-bond anchor (`Asp102 OD2 – Lys93 NZ` at $2.21\text{ \AA}$; `Thr104 OG1 – Lys93 NZ` at $3.44\text{ \AA}$; `Gly55 O – Gln65 NE2` at $3.43\text{ \AA}$). **(C)** Hydrophobic elbow core packing against the receptor hotspot triad `Val58`, `Leu80`, and `Tyr139`, flanked by backbone-to-sidechain hydrogen bonds (`Leu81 N – Asn16 OD1` at $2.71\text{ \AA}$ and `Phe79 O – Asn16 ND2` at $3.06\text{ \AA}$). In explicit-solvent 10 ns OpenMM molecular dynamics (`amber14/tip3p`, 310 K, 0.15 M NaCl), `C1` maintains an internal backbone $\text{C}\alpha\text{ RMSD} = 0.99\text{ \AA}$, $90.9\%$ native epitope contact retention, and an average of $9.1$ cross-chain hydrogen bonds and $3.6$ salt bridges.

---

### Figure 3 | Peak–valley multi-oracle triage calibrated on a dual-vendor wet-lab consensus cohort

![Figure 3: Peak-valley consensus triage on dual-vendor wet-lab cohort](docs/figures/main_fig3_peak_valley_map.png)

**Figure 3.** Empirical calibration of multi-oracle directional $\text{ipSAE}$ aggregation on an experimental IL-7Rα wet-lab benchmark ($n = 74$ dual-vendor consensus designs: $35$ verified binders, $39$ verified non-binders). **(A)** Joint distribution of the 10-directional mean score ($\text{mean}_{10}$) versus the worst-case directional floor ($\text{min}_{10}$). The vertical threshold at the first-quintile boundary ($Q_1$) eliminates $15/15$ experimental non-binders ($0/15$ binders on the left) while retaining $35/35$ ($100\%$) true positive binders on the right. **(B)** Empirical binder hit rate across $\text{mean}_{10}$ quintiles ($0/15, 8/15, 8/15, 9/15, 10/14$) with Wilson $95\%$ confidence intervals. **(C)** Leave-one-out cross-validated AUROC across sub-cohorts (consensus cohort $\text{AUROC} = 0.737$, $95\%$ CI: $0.620$–$0.850$).

---

## Supplementary Figures

### Supplementary Figure S1 | Structural rationale for wild-type `3DI3_B_WT_I66` target selection

![Supplementary Figure S1: Target PDB rationale](docs/figures/supplementary/supp_fig1_target_pdb_rationale.png)

**Supplementary Figure S1.** Comparative analysis of experimental IL-7Rα structures across unbound (`3UP1`), IL-7-bound (`3DI2`, `3DI3`), TSLP-ternary (`5C0U`), Fab-bound (`6P50`), and antagonist minibinder-bound (`8B58`) states. Restoring the crystallographic `Thr46` engineering artifact in `3DI3` Chain B to wild-type `Ile66` (`P16871-1`) provides an intact D1–D2 hinge and full coordinates for the `Val58 / Leu80 / Tyr139` hotspot triad.

---

### Supplementary Figure S2 | Four-oracle consensus landscape and True AF2-Initial-Guess validation

![Supplementary Figure S2: Four-model landscape and True AF2-IG](docs/figures/supplementary/supp_fig2_four_model_landscape.png)

**Supplementary Figure S2.** Orthogonal validation across the 53-cluster finalist pool. **(A)** 5-seed ESMFold2 $\text{ipSAE}$ versus the conservative floor of 3-seed Protenix and 3-seed Boltz-2 directional $\text{ipSAE}$, colored by 3-seed Chai-1 $\text{ipTM}$. **(B)** Generative origin and sequence-length distribution (`55–97 aa`, $0\text{ Cys}$). **(C)** True AlphaFold2-Initial-Guess (AF2-IG) evaluation: $50/53$ ($94.3\%$) cluster representatives simultaneously satisfy all five structural gates ($\text{ipAE} < 7.0\text{ \AA}$, binder $\text{pLDDT} > 0.90$, monomer $\text{C}\alpha\text{ RMSD} < 1.5\text{ \AA}$, and receptor-aligned binder $\text{C}\alpha\text{ RMSD} < 2.5\text{ \AA}$), with lead candidate `C1` achieving $\text{ipAE} = 4.84\text{ \AA}$ and binder $\text{pLDDT} = 0.950$.

---

### Supplementary Figure S3 | Receptor conformational plasticity across nine crystal states

![Supplementary Figure S3: Multi-PDB receptor plasticity](docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png)

**Supplementary Figure S3.** Backbone $\text{C}\alpha\text{ RMSD}$ decomposition across 7 PDB entries (9 experimental chains) relative to `3DI3_B_WT_I66` for the global D1–D2 core, the 16-residue IL-7 orthosteric epitope, and individual hotspot residues `Val58`, `Leu80`, and `Tyr139`.

---

### Supplementary Figure S4 | Literature positive-control benchmarking and selection funnel

![Supplementary Figure S4: Literature benchmark and selection funnel](docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png)

**Supplementary Figure S4.** **(A)** Head-to-head comparison of the 20 selected IL-7Rα portfolio candidates against $N = 38$ published wet-lab-validated binders (`RFdiffusion` top $0.8299$, `PXDesign` top $0.8434$, `AlphaProteo` top $0.8884$) under the identical 5-seed ESMFold2 protocol (`C1` reaches $0.8984$). **(B)** Stage-by-stage filtering counts from the 3,513 unique design pool to the 20-seat portfolio (`< 50%` pairwise sequence identity and $\le 66.20\%$ maximum identity against 15,243 known reference sequences).

---

### Supplementary Figure S5 | Full-length `9XEA` transmembrane homodimer placement and `C42` interface

![Supplementary Figure S5: 9XEA membrane placement and C42 pocket](docs/figures/supplementary/supp_fig5_9xea_and_c42.png)

**Supplementary Figure S5.** **(A)** Rigid-body assembly of the predicted `C1`–IL-7Rα ectodomain complex onto the solution NMR transmembrane homodimer `9XEA` (`P16871` residues `236–266`, 15 conformational models). All $300$ placements ($20\text{ designs} \times 15\text{ NMR states}$) sit cleanly on the extracellular side of the outer-leaflet membrane plane ($z = 0$), with minimum heavy-atom heights spanning $+18.5\text{ \AA}$ to $+61.5\text{ \AA}$ (`C1` at $+55.4\text{ \AA}$ on Model 1; wild-type `Val253` vs. `V253G` co-folding perturbation $|\Delta\text{ipTM}| \le 0.001$). **(B)** Atomic interaction network of portfolio seat #6 (`C42`, `il7ra_wide_L92_rank_1`), which exhibits $0.76\text{ \AA}$ internal $\text{C}\alpha\text{ RMSD}$ and $9.2$ cross-chain hydrogen bonds across 10 ns explicit-solvent MD.

---

## Core Mathematical Formulation

For direct folding-trunk optimization and VHH/minibinder refinement (`scripts/` and `other_tracks/shared_vhh/`), variable positions $\mathcal{I}_{\text{var}}$ are optimized over the 19-dimensional cysteine-free probability simplex:

$$\Delta^{18} = \left\{ \mathbf{p} \in \mathbb{R}^{19}_{\ge 0} \;\middle|\; \sum_{k=1}^{19} p_k = 1 \right\}$$

via accelerated proximal gradient descent (`batched_simplex_APGM`) with a two-stage soft-to-sharp temperature schedule ($N_{\text{soft}} = 100$, $N_{\text{sharp}} = 20$) minimizing the composite folding and evolutionary likelihood objective:

$$\mathcal{L}(\mathbf{P}_{19}) = 0.5\,\mathcal{L}_{\text{within}} + 0.8\,\mathcal{L}_{\text{contact}}(\mathcal{I}_{\text{var}}, \mathcal{I}_{\text{epitope}}) + 0.2\,\mathcal{L}_{R_g} + 0.05\,\mathcal{L}_{\text{inter-PAE}} + 0.04\,\mathcal{L}_{\text{ipTM}} + \lambda_{\text{PLL}}\,\mathcal{L}_{\text{ESMC-6B}}$$

Final 20-seat portfolio selection across candidate pool $\mathcal{P}$ is solved via binary mixed-integer linear programming (`scipy.optimize.milp`):

$$\max_{\mathbf{x} \in \{0,1\}^{|\mathcal{P}|},\; \mathbf{y} \in \{0,1\}^{|\mathcal{F}|}} \sum_{i \in \mathcal{P}} \left( W_{\text{seat}} + S_{\text{consensus}}(i) \right) x_i \quad \text{s.t.} \quad \sum_{i \in \mathcal{P}} x_i \le 20, \quad x_i + x_j \le 1 \;\;\forall (i,j) \in \mathcal{E}_{\text{sim}}, \quad \sum_{k \in \mathcal{F}} y_k \ge M_{\min}$$

---

## Repository Index

- **Primary IL-7Rα Analyses & Figures:** [`docs/01_LITERATURE_METHODOLOGY.md`](docs/01_LITERATURE_METHODOLOGY.md) · [`docs/02_RESULTS_AND_SCORING.md`](docs/02_RESULTS_AND_SCORING.md) · [`docs/03_BIOLOGICAL_INTERPRETATION.md`](docs/03_BIOLOGICAL_INTERPRETATION.md) · [`docs/04_VISUALIZATION_GALLERY.md`](docs/04_VISUALIZATION_GALLERY.md) · [`docs/05_PEAK_VALLEY_RETHINK.md`](docs/05_PEAK_VALLEY_RETHINK.md)
- **IL-7Rα Pipeline & 10 ns MD Data:** [`scripts/`](scripts/) · [`runs/portfolio_nov30/`](runs/portfolio_nov30/)
- **Additional Target Campaigns (`EGFR`, `TNF-α`, `GLP-1R`, `TfR1`, `TL1A`, `TNFR1`):** [`other_tracks/`](other_tracks/) · [`docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md`](docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md)
