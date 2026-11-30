"""Cache UniProt records and discover candidate ectodomain complexes in RCSB."""

import gzip
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode

CONFIG = {
    "glp1r": ("P43220", 24, 423, "6X18 6LN2 5NX2 7LCI 8JIS 6X19"),
    "tfr1": ("P02786", 89, 760, "11QC 1CX8 1IQC 1SUV 3KAS 6XXN 7Z12 8P0O 9F50"),
    "egfr": ("P00533", 25, 645, "6ARU 1NQL 1YY9 4KRO 4KRL 4KRM 5SX4 7OM4 3B2V 1IVO"),
    "tnfr1": ("P19438", 30, 211, "9S3I 8ZUI 7KPB 1EXT 1TNR 4YH7"),
}


def fetch(url, **kwargs):
    if kwargs.get("params"):
        url += "?" + urlencode(kwargs["params"])
    return subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "--retry-all-errors",
            "--max-time",
            "120",
            url,
        ]
    )


def save(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
    Path(f.name).replace(path)


def dump(path, value):
    save(path, (json.dumps(value, indent=2) + "\n").encode())


def discover(track):
    name = track.name.split("_")[-1]
    accession, start, end, reference = CONFIG[name]
    data = track / "data/pdbs"
    archive = data / "rcsb"
    archive.mkdir(parents=True, exist_ok=True)
    record = data / (accession + ".json")
    if not record.exists():
        save(record, fetch(f"https://rest.uniprot.org/uniprotkb/{accession}.json"))
    uniprot = json.loads(record.read_text())
    manifest = archive / "search.json"
    if not manifest.exists():
        accession_term = {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                "operator": "exact_match",
                "value": accession,
            },
        }
        terms = [
            "antibody",
            "nanobody",
            "Fab",
            "VHH",
            "immunoglobulin",
            "single-chain variable fragment",
            "Fv",
            "single domain",
        ]
        if name == "glp1r":
            terms.extend(["peptide", "agonist", "exendin", "glucagon"])
        query = {
            "query": {
                "type": "group",
                "logical_operator": "and",
                "nodes": [
                    accession_term,
                    {
                        "type": "group",
                        "logical_operator": "or",
                        "nodes": [
                            {
                                "type": "terminal",
                                "service": "full_text",
                                "parameters": {"value": word},
                            }
                            for word in terms
                        ],
                    },
                ],
            },
            "return_type": "entry",
            "request_options": {"return_all_hits": True},
        }
        raw = fetch(
            "https://search.rcsb.org/rcsbsearch/v2/query",
            params={"json": json.dumps(query)},
        )
        hits = (
            sorted(item["identifier"] for item in json.loads(raw)["result_set"])
            if raw
            else []
        )
        # Include every UniProt PDB cross-reference overlapping the ectodomain.
        ecto = []
        for ref in uniprot["uniProtKBCrossReferences"]:
            if ref["database"] != "PDB":
                continue
            chains = next(
                (p["value"] for p in ref["properties"] if p["key"] == "Chains"), ""
            )
            if any(
                int(a) <= end and int(b) >= start
                for a, b in re.findall(r"=(\d+)-(\d+)", chains)
            ):
                ecto.append(ref["id"])
        dump(
            manifest,
            {
                "query": query,
                "search_hits": hits,
                "uniprot_ectodomain": ecto,
                "entries": sorted(set(reference.split() + hits + ecto)),
            },
        )
    ids = json.loads(manifest.read_text())["entries"]

    def download(code):
        path = archive / (code + ".cif.gz")
        if not path.exists():
            content = fetch(f"https://files.rcsb.org/download/{code}.cif.gz")
            if (
                not gzip.decompress(content)
                .lower()
                .startswith(("data_" + code.lower()).encode())
            ):
                raise ValueError(f"Invalid mmCIF for {code}")
            save(path, content)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(download, ids))
    return uniprot, ids
