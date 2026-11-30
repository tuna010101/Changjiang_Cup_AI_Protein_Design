#!/usr/bin/env python3
import sys
from pathlib import Path

TRACK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRACK.parent / "receptor_prep"))
from msa import main

if __name__ == "__main__":
    main(TRACK, target_fasta=TRACK / "data/pdbs/glp1r_official_wt.fasta")
