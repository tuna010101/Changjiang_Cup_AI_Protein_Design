"""Materialize a single-chain ColabFold environmental MSA and its Chai representation."""

import hashlib
import io
import json
import re
import subprocess
import tarfile
import time

import pandas as pd
from Bio import SeqIO
from sources import CONFIG, dump, fetch, save

HOST = "https://api.colabfold.com"
SOURCES = {
    "uniref.a3m": "uniref90",
    "bfd.mgnify30.metaeuk30.smag30.a3m": "bfd_uniclust",
}


def download(seq, digest, data):
    response = subprocess.check_output(
        [
            "curl",
            "-fsS",
            "--max-time",
            "90",
            "-A",
            "changjiang-structural-lock",
            "--data-urlencode",
            "q@-",
            "--data-urlencode",
            "mode=env",
            HOST + "/ticket/msa",
        ],
        input=(">101\n" + seq + "\n").encode(),
    )
    ticket = json.loads(response)
    job = ticket.get("id")
    if not job:
        raise RuntimeError("ColabFold did not issue a ticket")
    for _ in range(180):
        status = json.loads(fetch(f"{HOST}/ticket/{job}"))["status"]
        if status == "COMPLETE":
            break
        if status in ("ERROR", "UNKNOWN", "MAINTENANCE"):
            raise RuntimeError(f"ColabFold status {status}")
        time.sleep(5)
    else:
        raise TimeoutError("ColabFold MSA timed out")
    save(data / "msa_raw/result.tar.gz", fetch(f"{HOST}/result/download/{job}"))
    dump(data / "msa_ticket.json", {"id": job, "query_sha256": digest})


def main(track, target_fasta=None):
    name = track.name.split("_")[-1]
    accession, start, end, _ = CONFIG[name]
    data = track / "data/pdbs"
    if target_fasta is None:
        seq = json.loads((data / (accession + ".json")).read_text())["sequence"]["value"][
            start - 1 : end
        ]
    else:
        seq = str(SeqIO.read(target_fasta, "fasta").seq)
    digest = hashlib.sha256(seq.encode()).hexdigest()
    archive = data / "msa_raw/result.tar.gz"
    archive.parent.mkdir(exist_ok=True)
    ticket = data / "msa_ticket.json"
    if (
        not archive.exists()
        or not ticket.exists()
        or json.loads(ticket.read_text())["query_sha256"] != digest
    ):
        download(seq, digest, data)
    rows = []
    with tarfile.open(archive) as tf:
        for filename, source in SOURCES.items():
            raw = tf.extractfile(filename).read().decode().replace("\x00", "")
            records = SeqIO.parse(io.StringIO(raw), "fasta")
            if str(next(records).seq) != seq:
                raise ValueError("Alignment query differs from the locked ectodomain")
            if not rows:
                rows.append((seq, "query", "", accession + "-1"))
            for record in records:
                aligned = str(record.seq)
                if len(re.sub("[a-z.]", "", aligned)) != len(seq):
                    raise ValueError("Alignment width mismatch in " + filename)
                rows.append((aligned, source, "", record.description))
    if len(rows) < 2:
        raise ValueError("Empty homolog alignment")
    save(
        data / "target.a3m",
        "".join(f">{header}\n{s}\n" for s, _, _, header in rows).encode(),
    )
    folder = data / "chai1_msa"
    folder.mkdir(exist_ok=True)
    frame = pd.DataFrame(
        rows, columns=["sequence", "source_database", "pairing_key", "comment"]
    )
    save(folder / (digest + ".aligned.pqt"), frame.to_parquet(index=False))
    meta = {
        "query_length": len(seq),
        "query_sha256": digest,
        "job_id": json.loads(ticket.read_text())["id"],
        "mode": "env",
        "source_rows": frame.source_database.value_counts().to_dict(),
        "rows": len(rows),
    }
    dump(data / "msa_meta.json", meta)
    print(name, "alignment rows", len(rows), "width", len(seq))
