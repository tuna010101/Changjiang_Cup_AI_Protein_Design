#!/usr/bin/env python3
import sys
from pathlib import Path

TRACK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRACK.parent / "receptor_prep"))
from Bio import SeqIO
import pandas as pd
import hashlib
from msa import main

if __name__ == "__main__":
    main(TRACK)

    data = TRACK / "data/pdbs"
    wt = str(SeqIO.read(data / "tfr1_official_wt.fasta", "fasta").seq)
    with (data / "target.a3m").open() as handle:
        query = str(next(SeqIO.parse(handle, "fasta")).seq)
    digest = hashlib.sha256(wt.encode()).hexdigest()
    chai = pd.read_parquet(data / "chai1_msa" / (digest + ".aligned.pqt"))
    if len(wt) != 672 or query != wt or chai.sequence.iloc[0] != wt:
        raise ValueError("Target MSA query verification failed")
    print("A3M and Chai query identity verified")
