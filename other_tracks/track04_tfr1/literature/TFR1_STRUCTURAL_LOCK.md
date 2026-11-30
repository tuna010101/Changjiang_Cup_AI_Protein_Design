# Human TfR1 structural reference

The canonical target is P02786 residues 89–760 inclusive (672 aa). Subtract 88 from a UniProt position to obtain the 1-based target position. The native apical domain spans 189–383 (target 101–295, 195 aa). The target spec stores this interval under `chains` and the complete extracellular sequence under `target_chains_full`. [UniProt P02786](https://www.uniprot.org/uniprotkb/P02786/entry) · [Domain assignment](https://doi.org/10.1371/journal.pbio.0000051)

| Feature | UniProt | Target |
| --- | --- | --- |
| N-linked sequons, also annotated as glycosylated | 251, 317, 727 | 163, 229, 639 |
| Interchain disulfides between equivalent cysteines | 89, 98 | 1, 10 |
| Intrachain disulfides | 353–363, 556–558 | 265–275, 468–470 |

## Reference identity and observed coordinates

The 29-entry inventory includes 24 entries with a P02786 alignment. The RCSB full-text search returned 24 candidate entries. A search hit alone does not establish that an antibody binds TfR1. The query and hit list are in `data/pdbs/rcsb/search.json`. The titles and accession-mapped chains are in `literature/structure_inventory.json`.

The apo dimer is **11QC** (two ones). Its receptor construct aligns to UniProt 122–760, excluding the two interchain stalk cysteines. **1IQC** is a bacterial peroxidase. Entries 6XXN, 7Z12, 8P0O and 9F50 also lack the target accession. 3KAS contains human TfR1 in a viral glycoprotein complex. [11QC](https://www.rcsb.org/structure/11QC) · [1IQC](https://www.rcsb.org/structure/1IQC)

The deposited 11QC A–B interface has 67 chain-A and 68 chain-B residues within 5 Å of a protein heavy atom on the opposite chain. In 1SUV, counting proximity to either transferrin molecule (lobe chains C–F) gives 33 residues on each receptor chain. Both counts use the first coordinate model and primary alternate locations. Per-chain residue lists in both numbering systems are in `literature/structural_contacts.json`. The 1SUV distances describe a fitted model at 7.5 Å map resolution and cannot establish individual side-chain interactions or biochemical competition. [1SUV deposition](https://www.rcsb.org/structure/1SUV)

## Alignment and model input

ColabFold returned 4,148 UniRef and 3,106 environmental alignment records. Including the query, the A3M and Chai table each contain 7,255 rows. The canonical target SHA-256 is `5c886e4b99b913ccaa6f0a308db942448bb853da6bd340302350d6918d053d47`.

The reference FASTA panel contains human transferrin, HFE ectodomain and ferritin heavy chain. These are canonical wild-type ligand sequences. The CPU input check uses the 284-residue HFE ectodomain and the full TfR1 MSA. This reference set covers host ligands only. Antibody novelty, candidate scoring, BBB hotspots, clash analysis and competition classification are outside this lock.
