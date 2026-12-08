# *De Novo* Miniprotein Binder Design Targeting the Human TL1A Homotrimer

> **Target:** Human TL1A (`TNFSF15`, UniProt `O95150`, TNF-homology ectodomain `Leu72–Leu251`, 180 aa × 3 = 540 aa homotrimer; crystal reference `PDB 2RE9` chains A/B/C)  
> **Modality:** *De novo* minibinder (40–100 aa, 0 Cys, 0 chemical liabilities, trimer-compatible & glycan-clear)

---

## 1. Biological Rationale & Trimer-Invariant Constraints

Tumor necrosis factor-like cytokine 1A (TL1A) signals as a constitutive **C3 homotrimer** that engages three copies of Death Receptor 3 (DR3) at the **inter-protomer cleft** formed between adjacent subunits (`Chain A` and `Chain B`), while `Chain C` encloses the back of the trimer assembly. Designing minibinders solely against a dimeric interface frequently produces poses that clash sterically with the third protomer (`Chain C`) or collide with N-linked glycosylation sites at `Asn133` and `Asn229` across the three protomers.

We formulated a strict **full-trimer, C3-invariant validation and selection funnel**:
1. **Receptor-Blocking Cleft Targeting:** Anchored *de novo* backbones on 14 key inter-protomer hotspots spanning the **DR3 DE-loop**, **Floor**, **Rim**, and **C03V** cleft sub-pockets (`Chain A`: `Arg103, Pro156, Glu158, Asn207, Trp208, Phe209, Gly239, Glu241`; `Chain B`: `Asp175, Thr176, Ser187, Tyr188, Glu190, Thr192`).
2. **C3 Symmetry-Invariant Steric & N-Glycan Clearance:** Every folded complex (`A+B+C+D`) was superimposed across all three cyclic permutations of the `2RE9` crystal trimer (`rmsd < 4.5 Å`) to identify the uncontacted `Chain C` unequivocally and enforce `0` heavy-atom clashes (`< 2.5 Å`) against crystal `Chain C` plus `>= 3.0 Å` minimum clearance from all six `Asn133`/`Asn229` sequon `ND2` atoms.
3. **Developability & Sequence Novelty:** Enforced `0` cysteines, `0` deamidation/isomerization/glycosylation motifs (`NG`, `DG`, `DS`, `NS`, `NxS/T`), `<= 70%` global identity (`>= 80%` coverage) against known TL1A binders and wild-type TL1A, and `< 50%` pairwise identity across any 20-member portfolio.

![TL1A homotrimer cleft targeting, steric clearance, and multi-engine screening](figures/fig1_tl1a_trimer_strategy.png)

**Figure 1 | C3-invariant homotrimer cleft targeting, third-protomer and N-glycan steric clearance, and multi-engine screening across human TL1A.** Structural definition of the 14-residue inter-protomer `DR3`-blocking epitope (`Chain A`/`Chain B` cleft, PDB `2RE9`), cyclic-permutation steric verification against `Chain C` (`≥ 2.5 Å`) and six `Asn133`/`Asn229` glycosylation sites (`≥ 3.0 Å`), and full-trimer `ESMFold2` score distributions across generative engines.

---

## 2. Multi-Engine Generation, R1 Liability Rescue & Cross-Model Structural Validation

- **Multi-Engine Campaign (`n = 291` unique `0`-Cys candidates evaluated in full-trimer ESMFold2):**
  - **PXDesign (`n = 108`):** `32 / 108` achieved full-trimer `ipSAE >= 0.50` (peak `0.81`), and `32 / 32` passed both the `Chain C >= 2.5 Å` and `6× N-glycan >= 3.0 Å` clearance gates.
  - **Mosaic-Boltz2 (`n = 44`, peak `0.48`), RFdiffusion3 (`n = 128`, peak `0.45`), BindCraft (`n = 11`, peak `0.37`):** Contributed structurally orthogonal non-PXDesign scaffolds (`< 50%` cluster representatives carried into orthogonal scoring and portfolio diversification).
- **Round-1 Surface Evolution & Liability Rescue:**
  - Parent designs carrying surface `NG/DG/DS/NS/NxS/T` motifs underwent isosteric chemical-liability repair combined with subset-masked `SolubleMPNN` surface optimization (`84` clean `0`-Cys, `0`-liability children generated; `24` compact rescue variants scored in full-trimer ESMFold2 with `17 / 24 >= 0.50`).
  - `6 / 6` liability-bearing parent lineages were rescued cleanly (`0` `Chain C` clashes, `6× N-glycan >= 6.87 Å`), including `tl1a_tri_px1_floor_L80_rank4__r1_3` (`0.753`), `tl1a_tri_px4_c03v_L78_rank6__r1_3` (`0.693`), `tl1a_tri_px2_dr3de_L90_rank2__r1_1` (`0.673`), and `tl1a_px_acc2_floor_L_rank4__r1_3` (`0.672`).
- **Cross-Model Structure Consensus + Sequence Solubility + 5-Seed ESMFold2:**
  - Locked `22` finalist lineages across `5` independent ESMFold2 Trimer seeds (`seeds 0–4`) alongside **Boltz-2 Trimer**, **Chai-1 MSA Trimer**, **AF2-IG (`ipTM` / `ipAE`)**, and sequence solubility (`0.893–0.960`, median `0.942`).

![Predicted atomic interface interactions of lead TL1A minibinders](figures/fig2_tl1a_hero_atomic_binding.png)

**Figure 2 | Predicted complex geometry and inter-protomer hydrogen-bond and hydrophobic packing networks of representative cysteine-free TL1A miniprotein leads.**

---

## 3. Explicit-Solvent OpenMM 5 ns Trimer MD & Diversity-Constrained 20-Design Candidate Panel

Three representative lead complexes covering distinct epitope orientations were simulated for **5.0 ns** in explicit **TIP3P water + 150 mM NaCl** (`Amber14ff`, `300 K`, NPT):

| Lead Candidate | Target-Aligned Binder CA RMSD (Mean / Last 2 ns) | Internal Binder RMSD | Hotspot-14 Persistence | Mean Chain-C Clearance | Persistent Inter-Chain H-Bonds |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tl1a_tri_px2_dr3de_L76_rank10` | `1.585 Å / 1.776 Å` | `0.881 Å` | `1.000` (100%) | `13.26 Å` | `54.0` |
| `tl1a_px_acc1_floor_S_rank6` | `1.894 Å / 1.944 Å` | `0.838 Å` | `1.000` (100%) | `15.14 Å` | `60.0` |
| `tl1a_tri_px1_floor_L92_rank4` | `1.899 Å / 1.733 Å` | `0.842 Å` | `1.000` (100%) | `15.29 Å` | `56.0` |

### Representative Candidates in the 20-Design Panel

Mixed-integer linear programming selected a diverse `20`-design candidate panel from `116` biophysically validated unique sequences (`length 72–94 aa`, `0` Cys, `0` chemical liabilities, `0` Chain-C clashes, minimum N-glycan clearance `3.51 Å`, max known-binder identity `42.05% <= 70%`, max intra-20 pairwise identity `45.95% < 50%`; families: `17` PXDesign + `2` Mosaic-Boltz2 + `1` RFdiffusion3):

| Rank | Design ID | Len | Epitope | ESM 5-Seed Mean ± SD | Boltz-2 ipSAE | Chai-1 ipSAE | AF2-IG ipTM | Solubility | Chain-C Min (Å) | Glycan Min (Å) | Known ID (%) |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `tl1a_tri_px2_dr3de_L76_rank2` | 76 | `dr3de+rim` | `0.801 ± 0.010` | `0.808` | `0.000` | `0.810` | `0.954` | `12.12` | `11.47` | `33.87` |
| 2 | `tl1a_tri_px2_dr3de_L76_rank10` | 76 | `rim+dr3de` | `0.691 ± 0.014` | `0.868` | `0.671` | `0.851` | `0.951` | `11.64` | `11.45` | `28.95` |
| 3 | `tl1a_tri_px4_c03v_L78_rank6__r1_3` | 78 | `dr3de+rim` | `0.720 ± 0.026` | `0.654` | `0.586` | `0.842` | `0.944` | `12.18` | `10.67` | `32.05` |
| 4 | `tl1a_tri_px2_dr3de_L76_rank11` | 76 | `dr3de+rim` | `0.688 ± 0.031` | `0.830` | `0.676` | `0.849` | `0.955` | `13.07` | `10.89` | `30.67` |
| 5 | `tl1a_px_acc2_floor_L_rank4__r1_3` | 88 | `rim` | `0.725 ± 0.027` | `0.804` | `0.651` | `0.501` | `0.938` | `13.03` | `6.88` | `42.05` |
| 6 | `tl1a_tri_px1_floor_L80_rank4__r1_3` | 80 | `rim+floor` | `0.726 ± 0.019` | `0.733` | `0.810` | `0.482` | `0.958` | `12.62` | `6.87` | `36.49` |
| 7 | `tl1a_tri_px1_floor_L92_rank4` | 92 | `floor+dr3de` | `0.739 ± 0.021` | `0.762` | `0.581` | `0.470` | `0.923` | `16.28` | `7.74` | `29.87` |
| 8 | `tl1a_tri_px2_dr3de_L90_rank2__r1_1` | 90 | `dr3de+rim` | `0.692 ± 0.033` | `0.889` | `0.524` | `0.138` | `0.923` | `17.67` | `7.87` | `31.71` |
| 9 | `tl1a_tri_px1_floor_L92_rank2` | 92 | `rim` | `0.723 ± 0.014` | `0.483` | `0.495` | `0.456` | `0.954` | `16.19` | `8.66` | `30.00` |
| 10 | `tl1a_tri_px3_rim10_L86_rank1` | 86 | `rim+dr3de` | `0.673 ± 0.023` | `0.815` | `0.601` | `0.459` | `0.954` | `13.87` | `5.61` | `32.56` |
| 11 | `tl1a_px_acc1_floor_S_rank6` | 72 | `rim+c03v` | `0.574 ± 0.031` | `0.847` | `0.648` | `0.818` | `0.949` | `14.08` | `9.14` | `39.34` |
| 12 | `tl1a_tri_px3_rim10_L74_rank5` | 74 | `rim+c03v` | `0.553 ± 0.046` | `0.777` | `0.693` | `0.801` | `0.924` | `14.69` | `12.49` | `34.85` |

![Cross-predictor trimer evaluation, sequence diversity, and explicit-solvent MD trajectories](figures/fig3_tl1a_orthogonal_portfolio.png)

**Figure 3 | Cross-predictor homotrimer concordance, five-seed `ESMFold2` reproducibility, pairwise sequence divergence (`< 50%` identity), and 5 ns explicit-solvent MD stability of the 20-design TL1A candidate panel.**
