from collections import defaultdict

from sources import CONFIG, save


def write_report(track, spec, entries, db):
    name = track.name.split("_")[-1]
    acc, start, end, refs = CONFIG[name]
    ref = spec["reference"]

    def spans(pairs):
        return ", ".join(f"{a}–{b}" if a != b else str(a) for a, b in pairs) or "none"

    def positions(items):
        return ", ".join(map(str, items)) or "none"

    seq = spec["target_chains_full"][0]["sequence"]
    pdb = ref["pdb"]
    lines = [
        f"# {name.upper()} structural lock",
        "",
        (
            f"The full scoring chain uses {acc}-1 residues {start}–{end} ({len(seq)} residues). "
            f"The signal peptide occupies precursor positions 1–{start - 1}. Add {start - 1} to a mature position to obtain its UniProt position. "
            f"[UniProt](https://www.uniprot.org/uniprotkb/{acc}/entry)"
        ),
        "",
        (
            f"{pdb} author chain A has {ref['entity_length']} deposited residues. The aligned sequence covers mature positions "
            f"{spans(ref['aligned_mature_ranges'])}. Coordinates cover {spans(ref['resolved_mature_ranges'])}. "
            f"Unmapped entity positions are {spans(ref['unmapped_entity_positions'])}. The alignment contains "
            f"{len(ref['substitutions'])} substitutions. Scoring restores the canonical sequence through the ectodomain C terminus. "
            f"[Reference structure](https://www.rcsb.org/structure/{pdb})"
        ),
        "",
        "## Sequence annotations",
        "",
        "| Mature sequon Asn | UniProt Asn | UniProt glycosylation annotation |",
        "|---:|---:|---|",
    ]
    gly = spec["annotated_glycosylation"]
    for pos in spec["sequons"]:
        lines.append(f"| {pos} | {pos + start - 1} | {'yes' if pos in gly else 'no'} |")
    lines += [
        "",
        (
            f"Additional glycosylation annotations outside canonical sequons, in mature numbering: {positions(sorted(set(gly) - set(spec['sequons'])))}. "
            "Sequence motifs alone do not establish occupancy."
        ),
        "",
        (
            f"{spec['cysteines']} cysteines and {len(spec['disulfides'])} UniProt disulfide annotations. "
            f"Mature cysteine pairs are {spans(spec['disulfides'])}."
        ),
        "",
        "## Structural contacts",
        "",
        (
            "Each row gives the union of mature receptor residues within 5 Å of partner heavy atoms across deposited biological assemblies. "
            "The companion JSON preserves assembly, chain, symmetry operator and individual footprints."
        ),
        "",
    ]
    if name == "egfr":
        lines += [
            (
                "The design crop spans mature 310–512 (203 residues), including flanking residues around Domain III. "
                "Full scoring uses all 621 residues. EgA1 and 9G8 bind near the II/III junction. "
                "The pH calculation counts binder imidazole nitrogens within 6 Å of Domain III Asp/Glu carboxylates (mature 311–480). Fixed-pKa Henderson–Hasselbalch estimates include the termini and use His pKa 6.0. Acid pairs within 6 Å are flagged for burial when a residue loses at least 10 Å² of solvent-accessible area on binding and lacks a cross-interface His/Lys/Arg partner within 6 Å. These metrics describe a static pose. "
                "[Nanobody complexes](https://www.rcsb.org/structure/4KRO)"
            ),
            "",
        ]
    else:
        lines += [
            (
                f"The four UniProt CRDs occupy mature positions {spans(spec['crd_mature_ranges'])}. "
                "The human TNF-alpha footprint uses 8ZUI and 7KPB. 7KP7 and 7KP8 contain mouse TNF-alpha. 1TNR contributes a separate lymphotoxin-alpha footprint. "
                "Fab1974 in 7KPB recognizes TNF. 4YH7 contains PTPδ and IL1RAPL1. Neither supplies an anti-TNFR1 chain. "
                "A companion cryo-EM map supplies the deposited DOM1h sequence (entity 3) for novelty checking. Its map has no deposited atomic footprint. "
                "[EMD-60549](https://www.ebi.ac.uk/emdb/EMD-60549) · [7KPB](https://www.rcsb.org/structure/7KPB) · [4YH7](https://www.rcsb.org/structure/4YH7)"
            ),
            "",
        ]
    lines += ["| PDB | Partner | Mature receptor positions |", "|---|---|---|"]
    for code in sorted(
        set(refs.split()) | ({"4KRP"} if name == "egfr" else {"7KP7", "7KP8"})
    ):
        by_partner = defaultdict(set)
        for c in entries[code]["contacts"].values():
            by_partner[c["partner"]].update(c["mature_positions"])
        if not by_partner:
            by_partner["—"] = set()
        for partner, hit in by_partner.items():
            lines.append(
                f"| [{code}](https://www.rcsb.org/structure/{code}) | {partner} | {positions(sorted(hit))} |"
            )
    lines += [
        "",
        "## Files and CPU validation",
        "",
        (
            f"Run `scripts/01_screen_{name}_pdbs.py` before `scripts/02_fetch_{name}_msa.py`. The latter writes the single-chain ColabFold alignment and Chai parquet. "
            f"The design driver reads `chains` and crop-local (or full-chain TNFR1) `epitopes` from `data/{name}_target_spec.json`. "
            f"The scorer reads `target_chains_full`. Invoke `scripts/02_score_{name}_esmfold2.py --prepare-only --fasta PANEL` with the repository ESMFold2 interpreter for CPU feature preparation."
        ),
        "",
        "## Novelty database",
        "",
        (
            f"{len(entries)} deposited entries screened and {len(db)} distinct sequences retained. "
            "The FASTA combines curated human ligand chains and contacting deposited partner sequences. "
            "The source index retains aliases for identical sequences. Search terms and returned identifiers are in "
            "[search.json](../data/pdbs/rcsb/search.json). See [source index](novelty_sources.json) and "
            "[chain contacts](structural_contacts.json)."
        ),
        "",
    ]
    save(
        track / "literature" / (name.upper() + "_STRUCTURAL_LOCK.md"),
        "\n".join(lines).encode(),
    )
