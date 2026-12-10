"""AMBER-exact offline ground-truth evaluator for CAMI III Human Gut Toy (gsa_short / gsa_long).

Strictly isolated from nclb.harness — never imported during refinement.
Excludes human host contigs/bins (TAXID == 9606 / hASV*) from microbial MAG recovery counts
while counting human host DNA inside a microbial bin as contamination.
"""

from __future__ import annotations

import gzip
from pathlib import Path

from .cami2 import CAMI2GroundTruth, NON_GENOME_CATS

CAMI3_SHORT_TRUTH = Path("/data/scratch/nclb_cami3_short/truth/gsa_pooled_mapping.tsv.gz")


class CAMI3GroundTruth(CAMI2GroundTruth):
    """Loaded CAMI III Human Gut Toy ground truth for AMBER-exact offline evaluation."""

    def __init__(self, mapping_path: Path = CAMI3_SHORT_TRUTH):
        self.mapping_path = Path(mapping_path)
        self.contig_genome: dict[str, str] = {}
        self.contig_len: dict[str, int] = {}
        self.genome_len: dict[str, int] = {}
        self.genome_cat: dict[str, str] = {}

        opener = gzip.open if str(self.mapping_path).endswith(".gz") else open
        with opener(self.mapping_path, "rt") as f:
            for line in f:
                if not line or line.startswith("@"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                cid, gid, taxid, length = parts[0], parts[1], parts[2], int(parts[3])
                self.contig_genome[cid] = gid
                self.contig_len[cid] = length
                self.genome_len[gid] = self.genome_len.get(gid, 0) + length
                if gid not in self.genome_cat:
                    # Human host (TAXID 9606 / hASV*) treated as non-microbial contamination source
                    if taxid == "9606" or gid.startswith("hASV"):
                        self.genome_cat[gid] = "unknown"
                    else:
                        self.genome_cat[gid] = "microbial"

        self.total_genome_bp = int(
            sum(bp for g, bp in self.genome_len.items() if self.genome_cat.get(g) not in NON_GENOME_CATS)
        )
        self.total_gsa_bp = int(sum(self.contig_len.values()))
