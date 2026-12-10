#!/usr/bin/env python3
"""Build stratified CAMI II Marine dev subsets for fast iterative harness development.

Writes bin ID lists (for --target-bins-file) covering all key failure modes:
  - clean HQ controls (to verify DO-NO-HARM / zero regressions!)
  - high-contamination chimeras (contam > 15%, compl >= 80%)
  - near-HQ contaminated bins (5% < contam <= 15%, compl >= 85%)
  - stealth/moderate chimeras (contam > 5%, multi-genome)
  - incomplete fragments (50% <= compl < 90%, contam <= 5%) + split genome pairs
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

from nclb.benchmark.cami2 import CAMI2GroundTruth

BINNER_DIR = Path(
    "/data/scratch/metapanclust_data/cami2_marine/eval_repo/binning/genome_binning/"
    "marine_dataset/data/short_read_pooled_gold_standard_assembly"
)

BINNERS = {
    "concoct": BINNER_DIR / "concoct1.1.0_marine.binning",
    "maxbin2": BINNER_DIR / "elated_bardeen_0.binning",
    "metabat2": BINNER_DIR / "sleepy_ptolemy_4x.binning",
    "ultrabinner": BINNER_DIR / "pensive_sinoussi_0.binning",
    "vamb": BINNER_DIR / "vamb_fa045c0_marine_l2000.binning",
}


def build_dev_subset(gt: CAMI2GroundTruth, binner: str, outdir: Path) -> dict:
    c2b = gt.load_cami_binning(BINNERS[binner])
    ev = gt.evaluate_mapping(c2b, binner, min_bp=200000)

    by_genome = defaultdict(list)
    for b in ev.per_bin:
        by_genome[b.genome].append(b)

    clean_hq = [b for b in ev.per_bin if b.is_hq and b.contamination <= 0.02]
    near_hq_contam = [b for b in ev.per_bin if b.completeness >= 0.85 and 0.05 < b.contamination <= 0.25]
    heavy_chimera = [b for b in ev.per_bin if b.completeness >= 0.70 and b.contamination > 0.25]
    incomplete_clean = [b for b in ev.per_bin if 0.55 <= b.completeness < 0.88 and b.contamination <= 0.04]
    split_pairs = [bs for bs in by_genome.values() if len(bs) >= 2]

    # Deterministic selection
    selected: list[str] = []
    strata: dict[str, list[str]] = {}

    def _add(tag: str, items, n: int):
        picked = []
        for b in sorted(items, key=lambda x: (-x.completeness, -x.bp)):
            if b.bin_id not in selected:
                selected.append(b.bin_id)
                picked.append(b.bin_id)
                if len(picked) >= n:
                    break
        strata[tag] = picked

    _add("clean_hq_control", clean_hq, 8)
    _add("near_hq_contam", near_hq_contam, 12)
    _add("heavy_chimera", heavy_chimera, 12)
    _add("incomplete_clean", incomplete_clean, 8)

    # Add up to 5 split genome pairs (both fragments!)
    split_picked = []
    for bs in sorted(split_pairs, key=lambda grp: -sum(x.completeness for x in grp))[:5]:
        for b in bs[:2]:
            if b.bin_id not in selected:
                selected.append(b.bin_id)
                split_picked.append(b.bin_id)
    strata["split_pairs"] = split_picked

    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"dev_{binner}.txt").write_text("\n".join(selected) + "\n")
    meta = {"binner": binner, "n_bins": len(selected), "strata": strata}
    (outdir / f"dev_{binner}.json").write_text(json.dumps(meta, indent=2))
    print(f"dev_{binner}: {len(selected)} bins -> " + ", ".join(f"{k}={len(v)}" for k, v in strata.items()))
    return meta


def main():
    gt = CAMI2GroundTruth()
    outdir = Path("/data/scratch/nclb_cami2_cache/dev_sets")
    for b in BINNERS:
        build_dev_subset(gt, b, outdir)


if __name__ == "__main__":
    main()
