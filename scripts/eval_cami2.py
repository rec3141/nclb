#!/usr/bin/env python3
"""Evaluate one or more binnings against CAMI II Marine ground truth (AMBER-exact)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

from nclb.benchmark.cami2 import CAMI2GroundTruth

BINNER_DIR = Path(
    "/data/scratch/metapanclust_data/cami2_marine/eval_repo/binning/genome_binning/"
    "marine_dataset/data/short_read_pooled_gold_standard_assembly"
)

DEFAULT_BINNERS = {
    "vamb": BINNER_DIR / "vamb_fa045c0_marine_l2000.binning",
    "ultrabinner": BINNER_DIR / "pensive_sinoussi_0.binning",
    "metawrap": BINNER_DIR / "furious_pare_0.binning",
    "metabinner": BINNER_DIR / "furious_ardinghelli_12.binning",
    "binny_modern": Path("/data/scratch/metapanclust_data/cami2_marine/binny_contig2bin.tsv"),
    "autometa": BINNER_DIR / "sharp_bardeen_0.binning",
    "maxbin2": BINNER_DIR / "elated_bardeen_0.binning",
    "metabat2": BINNER_DIR / "sleepy_ptolemy_4x.binning",
    "concoct": BINNER_DIR / "concoct1.1.0_marine.binning",
}


def main():
    p = argparse.ArgumentParser(description="Evaluate binnings on CAMI II Marine ground truth")
    p.add_argument("--leaderboard", action="store_true", help="Print baseline leaderboard for all CAMI II binners")
    p.add_argument("--before", type=str, default=None, help="Before binning (shorthand or path)")
    p.add_argument("--after", type=str, default=None, help="After binning (path)")
    p.add_argument("--min-bp", type=int, default=200000)
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    gt = CAMI2GroundTruth()

    if args.leaderboard:
        print(f"=== CAMI II MARINE BASELINE LEADERBOARD (min_bp={args.min_bp:,}) ===")
        rows = []
        for name, path in DEFAULT_BINNERS.items():
            if not path.exists():
                continue
            c2b = gt.load_cami_binning(path)
            ev = gt.evaluate_mapping(c2b, name=name, min_bp=args.min_bp)
            rows.append(ev)
        rows.sort(key=lambda r: (-r.unique_genomes_hq, -r.unique_genomes_mq))
        for r in rows:
            print(r.format_row())
        if args.json_out:
            args.json_out.write_text(json.dumps([r.to_dict() for r in rows], indent=2))
        return

    if args.before and args.after:
        bp = DEFAULT_BINNERS.get(args.before, Path(args.before))
        ap = Path(args.after)
        bm = gt.load_cami_binning(bp)
        am = gt.load_cami_binning(ap)
        cmp = gt.compare_before_after(bm, am, label_before=args.before, label_after=ap.stem, min_bp=args.min_bp)
        eb = gt.evaluate_mapping(bm, args.before, min_bp=args.min_bp)
        ea = gt.evaluate_mapping(am, ap.stem, min_bp=args.min_bp)
        print(eb.format_row())
        print(ea.format_row())
        print("Delta:", json.dumps(cmp["delta"], indent=2))
        print(f"Gained HQ ({len(cmp['gained_hq'])}):", [x["genome"] for x in cmp["gained_hq"][:20]])
        print(f"Lost HQ ({len(cmp['lost_hq'])}):", [x["genome"] for x in cmp["lost_hq"][:20]])
        if args.json_out:
            args.json_out.write_text(json.dumps(cmp, indent=2))


if __name__ == "__main__":
    main()
