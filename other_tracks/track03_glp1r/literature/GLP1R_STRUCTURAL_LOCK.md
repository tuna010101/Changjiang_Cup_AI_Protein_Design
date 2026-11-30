# Track 3 structural lock · human GLP-1R

## Receptor and numbering

Both model inputs use the **384 residues with Cα coordinates in 6X18 author chain R**, in deposited order. P43220 positions **29–129, 136–338 and 344–423** correspond to model positions **1–101, 102–304 and 305–384**. Omitting the two unresolved loops joins their flanking residues in the FASTA. The 491-residue deposited entity includes tags. Its label positions 33–472 map to P43220 positions 24–463. The sole resolved sequence discrepancy is **L260F**, explicitly marked as a conflict in the mmCIF. The coordinate-matched target carries Phe at model position 226. [6X18 deposition](https://www.rcsb.org/structure/6X18) · [P43220](https://www.uniprot.org/uniprotkb/P43220/entry)

The requested Ala21–Glu139 interval spans 119 canonical residues and overlaps the annotated signal peptide (1–23). UniProt places the extracellular domain at 24–139. Both intervals yield the same **105 coordinate-resolved ECD residues**, at 29–129 and 136–139. The ECD-only reference is available separately. The official target includes the ECD and all seven helices. [Resolved ECD FASTA](../data/pdbs/glp1r_resolved_ecd.fasta) · [Official FASTA](../data/pdbs/glp1r_official_wt.fasta)

The target spec uses the same full sequence for inner-loop chain A and official chain A. Array element zero of `model_index_to_uniprot` gives the UniProt position of model residue 1. The epitope uses one-based model indices. The footprint, region bounds, disulfides, sequons and geometry outputs use UniProt positions. [Target spec](../data/glp1r_target_spec.json)

## Reference structures

| Entry | Role |
| --- | --- |
| [6X18](https://www.rcsb.org/structure/6X18) | Active GLP-1R–Gs complex, receptor R and native 30-residue GLP-1 chain P |
| [6LN2](https://www.rcsb.org/structure/6LN2) | Inactive, engineered receptor A, Fab7F38 chains B and C, intracellular rubredoxin fusion |
| [5NX2](https://www.rcsb.org/structure/5NX2) | Thermostabilized receptor and truncated 10-residue peptide agonist |
| [7LCI](https://www.rcsb.org/structure/7LCI) | Gs complex with small-molecule agonist PF-06882961 |
| [8JIS](https://www.rcsb.org/structure/8JIS) | Gs complex with dual agonist peptide 15 |
| [6X19](https://www.rcsb.org/structure/6X19) | CHU-128 small-molecule agonist complex |

## Contact footprint and geometry

The native peptide contacts **55** receptor residues at a heavy-atom distance below 5 Å in the deposited biological assembly. The 20 ECD contacts and 35 loop or helix contacts together define `glp1_orthosteric_pocket`. ECL1, ECL2 and ECL3 contribute 7, 4 and 2 residues. Counts for TM1 through TM7 are 5, 4, 5, 0, 4, 0 and 4. Helices with zero contacts remain present in the target. [Per-residue contacts](structural_contacts.json) · [Native geometry](native_glp1_geometry.json)

For each pose the geometry script reports the fraction of the 20 native ECD contacts recovered and lists contacted residues by region. Penetration is the maximum inward projection of a binder heavy atom within 5 Å of the native TMD/loop footprint. The measurement starts at the centroid of the seven extracellular helix endpoints and points toward the intracellular endpoint centroid. A pose without a pocket-adjacent atom gets a null depth. Native GLP-1 reaches **9.40 Å**. [Geometry implementation](../scripts/glp1r_geometry.py)

The rigid-state check fits the predicted receptor to each reference independently using the same **144 Cα atoms** in TM1–5 and TM7, then transforms the binder with that fit. It counts binder heavy atoms within 2 Å of a matched receptor heavy atom. At substitutions the comparison uses common backbone atoms. Native GLP-1 gives **0 active and 71 inactive clashing atoms**. After the common-core fit, the state-to-state RMSDs are 1.99 Å for the fit core, 23.32 Å for the ECD and 6.98 Å for TM6. These numbers describe steric compatibility with two static structures. Affinity, activation and biological selectivity require independent evidence. [Native control](native_glp1_geometry.json)

P43220 N-linked sequons **N63, N82 and N115** all occur in the resolved ECD. Clearance is measured from each Asn ND2 to the closest binder heavy atom, with Cα distances reported separately. Native GLP-1 gives ND2 distances of 18.27 Å and 19.07 Å for N63 and N82. N115 lacks a modeled ND2 and has a Cα distance of 15.06 Å. This proxy measures attachment-site clearance without modeling glycan conformations. Deposited receptor disulfides connect **46–71, 62–104, 85–126 and 226–296**. [Target spec](../data/glp1r_target_spec.json) · [Native control](native_glp1_geometry.json)

## Novelty database and MSA

The cached RCSB query returned 80 entries. The screen inspected the biological assemblies of all 80 entries and found qualifying polymer contacts in 48 entries. After exact sequence deduplication and the 40-residue cutoff, the FASTA contains four Fab chains (5E94 and 6LN2), exendin-P5 (40 residues) and g1:Ox (49 residues). No receptor-directed VHH qualified in this snapshot. Nb35 and scFv16 are G-protein complex stabilizers. The provenance records retain 32 distinct short peptide sequences by source and length, including native GLP-1. [Search manifest](../data/pdbs/rcsb/search.json) · [Novelty FASTA](known_binders_novelty_db.fasta) · [Chain provenance](novelty_sources.json)

The ColabFold MMseqs2 environmental search returned **7,482 rows × 384 columns** after removing insertions. These comprise one query, 5,893 UniRef hits and 1,588 environmental hits. The A3M and Chai Parquet first rows match the official FASTA and full target. [A3M](../data/pdbs/target.a3m) · [Chai alignment](../data/pdbs/chai1_msa/) · [Ticket and row counts](../data/pdbs/msa_meta.json)

## CPU verification

From the workspace root, use the Chai environment for Parquet export and the ESMFold2 environment for official input preparation. Supply a 100–150-residue binder FASTA with unique scorer-compatible IDs.

```bash
export CUDA_VISIBLE_DEVICES=''
track=other_tracks/track03_glp1r
envs/esmfold2_uv/bin/python -m py_compile "$track"/scripts/*.py
envs/esmfold2_uv/bin/python "$track/scripts/01_screen_glp1r_pdbs.py"
envs/chai1/bin/python "$track/scripts/02_fetch_glp1r_msa.py"
envs/esmfold2_uv/bin/python "$track/scripts/glp1r_geometry.py"
envs/esmfold2_uv/bin/python "$track/scripts/02_score_glp1r_esmfold2.py" --prepare-only --fasta "$binder_fasta"
```

CPU preparation passed with a 121-residue input control. The geometry also reproduced the native contact set, state clash counts and pocket depth after renumbering the deposited chains to model indices and applying a rigid rotation and translation.
