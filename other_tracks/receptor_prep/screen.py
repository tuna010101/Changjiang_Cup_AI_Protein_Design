"""Lock mature receptor numbering and measure biological-assembly interfaces."""

import gzip
import json
import re
from collections import defaultdict
from itertools import groupby
from xml.etree import ElementTree

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree
from sources import CONFIG, discover, dump, fetch, save

WT = {
    "tnfr1": {
        "P01375": "Tumor necrosis factor, soluble form",
        "P01374": "Lymphotoxin-alpha",
    },
    "egfr": {
        "P01133": "Epidermal growth factor",
        "P01135": "Transforming growth factor alpha",
        "P15514": "Amphiregulin",
        "Q99075": "Heparin-binding EGF-like growth factor",
        "P35070": "Betacellulin",
        "O14944": "Epiregulin",
        "Q6UW88": "Epigen",
    },
}


def columns(d, category, fields):
    return zip(*(d.get(category + "." + k, []) for k in fields.split()))


def ranges(numbers):
    groups = groupby(enumerate(sorted(set(numbers))), lambda item: item[1] - item[0])
    return [[g[0], g[-1]] for _, items in groups if (g := [v for _, v in items])]


def align(query, target):
    a = PairwiseAligner(
        mode="local",
        match_score=3,
        mismatch_score=-2,
        open_gap_score=-9,
        extend_gap_score=-1,
    )
    result = a.align(query, target)
    if not result:
        return {}
    return {int(i) + 1: int(j) + 1 for i, j in result[0].indices.T if min(i, j) >= 0}


def atom_chains(d):
    chains = defaultdict(list)
    fields = "label_asym_id label_entity_id label_seq_id type_symbol Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num label_alt_id"
    for chain, entity, pos, element, x, y, z, model, alt in columns(
        d, "_atom_site", fields
    ):
        if (
            pos.isdigit()
            and model == "1"
            and element not in ("H", "D")
            and alt in (".", "A", "1")
        ):
            chains[chain].append((int(pos), float(x), float(y), float(z)))
    return {k: np.asarray(v) for k, v in chains.items()}


def assemblies(d, atoms):
    ops = {}
    fields = (
        ["id"]
        + [f"matrix[{i}][{j}]" for i in (1, 2, 3) for j in (1, 2, 3)]
        + [f"vector[{i}]" for i in (1, 2, 3)]
    )
    for key, *vals in columns(d, "_pdbx_struct_oper_list", " ".join(fields)):
        nums = np.asarray(vals, float)
        ops[key] = (nums[:9].reshape(3, 3), nums[9:])
    groups = defaultdict(dict)
    for aid, expression, labels in columns(
        d, "_pdbx_struct_assembly_gen", "assembly_id oper_expression asym_id_list"
    ):
        for token in expression.split(","):
            bounds = token.split("-")
            ids = (
                [token]
                if len(bounds) == 1
                else map(str, range(int(bounds[0]), int(bounds[1]) + 1))
            )
            for op in ids:
                rot, trans = ops[op]
                for label in labels.split(","):
                    if label in atoms:
                        groups[aid][label, op] = atoms[label][:, 1:] @ rot.T + trans
    return groups


def inspect(path, accession, precursor, start, end, reference, classify=None):
    with gzip.open(path, "rt") as file:
        d = MMCIF2Dict(file)
    code = d["_entry.id"][0].upper()
    desc = dict(columns(d, "_entity", "id pdbx_description"))
    entity = dict(columns(d, "_struct_asym", "id entity_id"))
    seq = {
        e: "".join(s.split())
        for e, s in columns(d, "_entity_poly", "entity_id pdbx_seq_one_letter_code_can")
    }
    author = dict(columns(d, "_atom_site", "label_asym_id auth_asym_id"))
    maps = {}
    for e, strands in columns(d, "_entity_poly", "entity_id pdbx_strand_id"):
        for auth in strands.split(","):
            mapping = {}
            for strand, acc, l, r, a, b in columns(
                d,
                "_struct_ref_seq",
                "pdbx_strand_id pdbx_db_accession seq_align_beg seq_align_end db_align_beg db_align_end",
            ):
                if strand != auth or acc.split("-")[0] != accession:
                    continue
                l, r, a, b = map(int, (l, r, a, b))
                if r - l == b - a:
                    mapping.update({i: a + i - l for i in range(l, r + 1)})
                else:
                    mapping.update(
                        {
                            l + i - 1: a + j - 1
                            for i, j in align(
                                seq[e][l - 1 : r], precursor[a - 1 : b]
                            ).items()
                        }
                    )
            if (
                not mapping
                and re.search(
                    r"epidermal growth factor receptor|egfr peptide", desc[e].lower()
                )
                and accession == "P00533"
            ):
                mapping = align(seq[e], precursor)
            if mapping:
                maps[auth] = {
                    i: j - start + 1 for i, j in mapping.items() if start <= j <= end
                }
    atoms = atom_chains(d)
    lock = {}
    if reference:
        label = next(k for k in atoms if author[k] == "A" and maps.get("A"))
        mapping = maps["A"]
        sequence = seq[entity[label]]
        lock = {
            "pdb": code,
            "auth_chain": "A",
            "label_chain": label,
            "entity_length": len(sequence),
            "aligned_mature_ranges": ranges(mapping.values()),
            "resolved_mature_ranges": ranges(
                mapping[i] for i in atoms[label][:, 0] if i in mapping
            ),
            "unmapped_entity_positions": ranges(
                set(range(1, len(sequence) + 1)) - mapping.keys()
            ),
            "substitutions": [
                {
                    "target": j,
                    "canonical": precursor[start + j - 2],
                    "deposited": sequence[i - 1],
                }
                for i, j in mapping.items()
                if sequence[i - 1] != precursor[start + j - 2]
            ],
        }
    contacts = {}
    deposited = {}
    for label in atoms:
        e = entity[label]
        if (
            e not in seq
            or author[label] in maps
            or (code == "7KPB" and "fab" in desc[e].lower())
        ):
            continue
        text = desc[e].lower()
        if classify is not None:
            kind = classify(text)
            if not kind:
                continue
        elif re.search(
            r"fab|vhh|nanobody|heavy chain|light chain|diabody|\bfv\b|\bv[hl] chain|gc1118a|immunoglobulin",
            text,
        ):
            kind = "antibody"
        elif (
            re.search(r"growth factor|epiregulin|epigen|tumor necrosis factor", text)
            and "receptor" not in text
        ):
            kind = "ligand"
        else:
            continue
        deposited[label] = (e, kind)
    if deposited and any(maps.values()):
        for aid, chains in assemblies(d, atoms).items():
            for (t, top), coords in chains.items():
                mapping = maps.get(author[t], {})
                if not mapping:
                    continue
                positions = np.asarray([mapping.get(i, 0) for i in atoms[t][:, 0]])
                for (p, pop), xyz in chains.items():
                    if p not in deposited:
                        continue
                    near = (
                        cKDTree(xyz).query(coords, k=1, distance_upper_bound=5.0)[0]
                        < 5.0
                    )
                    hit = sorted(set(positions[near]) - {0})
                    if hit:
                        key = f"{aid}/{author[t]}@{top}/{author[p]}@{pop}"
                        contacts[key] = {
                            "partner_entity": entity[p],
                            "partner": desc[entity[p]],
                            "kind": deposited[p][1],
                            "mature_positions": list(map(int, hit)),
                        }
    binders = {}
    for label, (e, kind) in deposited.items():
        if any(c["partner_entity"] == e for c in contacts.values()):
            binders[e] = (seq[e], desc[e], kind)
    return (
        {
            "title": d["_struct.title"][0],
            "contacts": contacts,
            "entities": {e: desc[e] for e in seq},
            "auth_chains": {
                e: s for e, s in columns(d, "_entity_poly", "entity_id pdbx_strand_id")
            },
        },
        lock,
        binders,
    )


def main(track):
    name = track.name.split("_")[-1]
    acc, start, end, refs = CONFIG[name]
    uniprot, ids = discover(track)
    data = track / "data"
    pdbs = data / "pdbs"
    lit = track / "literature"
    lit.mkdir(exist_ok=True)
    full = uniprot["sequence"]["value"]
    seq = full[start - 1 : end]
    db = defaultdict(list)
    ligand_dir = pdbs / "ligands"
    ligand_dir.mkdir(exist_ok=True)
    for ligand, description in WT[name].items():
        p = ligand_dir / (ligand + ".json")
        if not p.exists():
            save(p, fetch(f"https://rest.uniprot.org/uniprotkb/{ligand}.json"))
        j = json.loads(p.read_text())
        f = next(
            f
            for f in j["features"]
            if f.get("description") == description and f["type"] in ("Chain", "Peptide")
        )
        a, b = (f["location"][k]["value"] for k in ("start", "end"))
        db[j["sequence"]["value"][a - 1 : b]].append(
            f"{ligand}_{a}-{b}|WT|{description}"
        )
    if name == "tnfr1":
        # The companion EM map to 8ZUI deposits the DOM1h sequence separately.
        header = ligand_dir / "emd-60549.xml"
        if not header.exists():
            save(
                header,
                fetch(
                    "https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-60549/header/emd-60549.xml"
                ),
            )
        molecules = ElementTree.parse(header).findall(".//protein_or_peptide")
        antibody = next(m for m in molecules if m.attrib["macromolecule_id"] == "3")
        if "TNFR1 antagonist" not in " ".join(antibody.itertext()):
            raise ValueError("Unexpected EMD-60549 entity annotation")
        sequence = "".join(antibody.findtext(".//sequence/string").split())
        if not re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", sequence):
            raise ValueError("Invalid DOM1h sequence")
        db[sequence].append("EMD-60549_3|antibody|DOM1h")
    entries = {}
    anchors = set()
    for code in ids:
        primary = code == refs.split()[0]
        entry, lock, partners = inspect(
            pdbs / "rcsb" / (code + ".cif.gz"), acc, full, start, end, primary
        )
        if primary:
            ref = lock
        entries[code] = entry
        for e, (s, description, kind) in partners.items():
            db[s].append(f"{code}_{e}|{kind}|{description}")
        for h in entry["contacts"].values():
            if (name == "tnfr1" and code in ("8ZUI", "7KPB")) or (
                name == "egfr" and code in ("1IVO", "1YY9", "4KRL", "4KRO", "4KRP")
            ):
                anchors.update(h["mature_positions"])
    if not anchors or not ref["resolved_mature_ranges"]:
        raise ValueError("Missing reference coordinates or footprint")

    def annotations(kind):
        return [
            [f["location"][k]["value"] - start + 1 for k in ("start", "end")]
            for f in uniprot["features"]
            if f["type"] == kind
            and start
            <= f["location"]["start"]["value"]
            <= f["location"]["end"]["value"]
            <= end
        ]

    sequons = [m.start() + 1 for m in re.finditer(r"(?=N[^P][ST])", seq)]
    spec = {
        "uniprot": acc + "-1",
        "uniprot_range": [start, end],
        "numbering": "1-based inclusive, mature ectodomain",
        "target_chains_full": [{"chain_id": "A", "sequence": seq}],
        "reference": ref,
        "sequons": sequons,
        "annotated_glycosylation": [a for a, b in annotations("Glycosylation")],
        "disulfides": annotations("Disulfide bond"),
        "cysteines": seq.count("C"),
        "footprint_positions": sorted(anchors),
        "contact_cutoff_angstrom": 5,
        "footprint_file": "literature/structural_contacts.json",
    }
    if name == "egfr":
        spec.update(
            target_chains_crop=[{"chain_id": "A", "sequence": seq[309:512]}],
            crop_mature_range=[310, 512],
            domain_iii_core_mature_range=[311, 480],
            assay_pH=6.0,
        )
    else:
        spec["crd_mature_ranges"] = annotations("Repeat")
    spec["target_name"] = name
    spec["chains"] = spec.get("target_chains_crop", spec["target_chains_full"])
    if name == "egfr":
        spec["epitopes"] = {
            "domain_iii": {"A": [i - 309 for i in sorted(anchors) if 311 <= i <= 480]}
        }
    else:
        spec["epitopes"] = {"tnf_footprint": {"A": sorted(anchors)}}
    dump(data / (name + "_target_spec.json"), spec)
    dump(lit / "structural_contacts.json", entries)
    save(
        pdbs / (name + "_official_wt.fasta"),
        f">{acc}-1_{start}-{end}\n{seq}\n".encode(),
    )
    save(
        lit / "known_binders_novelty_db.fasta",
        "".join(
            ">" + v[0].replace(" ", "_") + "\n" + s + "\n" for s, v in db.items()
        ).encode(),
    )
    dump(lit / "novelty_sources.json", {v[0].replace(" ", "_"): v for v in db.values()})
    from report import write_report

    write_report(track, spec, entries, db)
    print(
        name,
        "entries",
        len(entries),
        "unique novelty sequences",
        len(db),
        "target",
        len(seq),
        "sequons",
        len(sequons),
        "disulfides",
        len(spec["disulfides"]),
    )
