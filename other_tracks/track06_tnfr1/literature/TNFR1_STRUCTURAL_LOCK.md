# TNFR1 structural lock

The full scoring chain uses P19438-1 residues 30–211 (182 residues). The signal peptide occupies precursor positions 1–29. Add 29 to a mature position to obtain its UniProt position. [UniProt](https://www.uniprot.org/uniprotkb/P19438/entry)

9S3I author chain A has 164 deposited residues. The aligned sequence covers mature positions 11–172. Coordinates cover 13–139. Unmapped entity positions are 1–2. The alignment contains 0 substitutions. Scoring restores the canonical sequence through the ectodomain C terminus. [Reference structure](https://www.rcsb.org/structure/9S3I)

## Sequence annotations

| Mature sequon Asn | UniProt Asn | UniProt glycosylation annotation |
|---:|---:|---|
| 25 | 54 | yes |
| 116 | 145 | yes |
| 122 | 151 | yes |

Additional glycosylation annotations outside canonical sequons, in mature numbering: none. Sequence motifs alone do not establish occupancy.

24 cysteines and 12 UniProt disulfide annotations. Mature cysteine pairs are 15–29, 30–43, 33–52, 55–70, 73–88, 76–96, 98–114, 117–129, 120–137, 139–150, 153–166, 156–162.

## Structural contacts

Each row gives the union of mature receptor residues within 5 Å of partner heavy atoms across deposited biological assemblies. The companion JSON preserves assembly, chain, symmetry operator and individual footprints.

The four UniProt CRDs occupy mature positions 14–53, 54–96, 97–137, 138–167. The human TNF-alpha footprint uses 8ZUI and 7KPB. 7KP7 and 7KP8 contain mouse TNF-alpha. 1TNR contributes a separate lymphotoxin-alpha footprint. Fab1974 in 7KPB recognizes TNF. 4YH7 contains PTPδ and IL1RAPL1. Neither supplies an anti-TNFR1 chain. A companion cryo-EM map supplies the deposited DOM1h sequence (entity 3) for novelty checking. Its map has no deposited atomic footprint. [EMD-60549](https://www.ebi.ac.uk/emdb/EMD-60549) · [7KPB](https://www.rcsb.org/structure/7KPB) · [4YH7](https://www.rcsb.org/structure/4YH7)

| PDB | Partner | Mature receptor positions |
|---|---|---|
| [1EXT](https://www.rcsb.org/structure/1EXT) | — | none |
| [1TNR](https://www.rcsb.org/structure/1TNR) | TUMOR NECROSIS FACTOR BETA | 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 75, 77, 78, 79, 80, 81, 107, 108, 109, 111, 113 |
| [4YH7](https://www.rcsb.org/structure/4YH7) | — | none |
| [7KP7](https://www.rcsb.org/structure/7KP7) | Tumor necrosis factor | 23, 32, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 107, 108, 109, 110, 111, 113, 115, 147 |
| [7KP8](https://www.rcsb.org/structure/7KP8) | Tumor necrosis factor | 32, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 69, 70, 71, 72, 73, 74, 75, 77, 78, 79, 80, 81, 107, 108, 110, 111, 113 |
| [7KPB](https://www.rcsb.org/structure/7KPB) | Tumor necrosis factor | 32, 38, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 107, 108, 109, 110, 111, 113, 115 |
| [8ZUI](https://www.rcsb.org/structure/8ZUI) | Tumor necrosis factor | 32, 38, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 69, 70, 71, 72, 73, 74, 75, 77, 78, 79, 80, 107, 108, 109, 110, 111, 113, 115 |
| [9S3I](https://www.rcsb.org/structure/9S3I) | — | none |

## Files and CPU validation

Run `scripts/01_screen_tnfr1_pdbs.py` before `scripts/02_fetch_tnfr1_msa.py`. The latter writes the single-chain ColabFold alignment and Chai parquet. The design driver reads `chains` and crop-local (or full-chain TNFR1) `epitopes` from `data/tnfr1_target_spec.json`. The scorer reads `target_chains_full`. Invoke `scripts/02_score_tnfr1_esmfold2.py --prepare-only --fasta PANEL` with the repository ESMFold2 interpreter for CPU feature preparation.

## Novelty database

14 deposited entries screened and 8 distinct sequences retained. The FASTA combines curated human ligand chains and contacting deposited partner sequences. The source index retains aliases for identical sequences. Search terms and returned identifiers are in [search.json](../data/pdbs/rcsb/search.json). See [source index](novelty_sources.json) and [chain contacts](structural_contacts.json).
