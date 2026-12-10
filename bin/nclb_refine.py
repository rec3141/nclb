#!/usr/bin/env python3
"""Universal CLI for NCLB v2 LLM-only MAG refinement.

Supports CAMI II Marine benchmark cache AND arbitrary metagenome assemblies.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

from nclb.harness.engine import RefinementConfig, RefinementEngine
from nclb.harness.workspace import MetagenomeWorkspace

CAMI2_BINNER_DIR = Path(
    "/data/scratch/metapanclust_data/cami2_marine/eval_repo/binning/genome_binning/"
    "marine_dataset/data/short_read_pooled_gold_standard_assembly"
)

CAMI2_BINNERS = {
    "vamb": CAMI2_BINNER_DIR / "vamb_fa045c0_marine_l2000.binning",
    "ultrabinner": CAMI2_BINNER_DIR / "pensive_sinoussi_0.binning",
    "metawrap": CAMI2_BINNER_DIR / "furious_pare_0.binning",
    "metabinner": CAMI2_BINNER_DIR / "furious_ardinghelli_12.binning",
    "maxbin2": CAMI2_BINNER_DIR / "elated_bardeen_0.binning",
    "metabat2": CAMI2_BINNER_DIR / "sleepy_ptolemy_4x.binning",
    "concoct": CAMI2_BINNER_DIR / "concoct1.1.0_marine.binning",
    "autometa": CAMI2_BINNER_DIR / "sharp_bardeen_0.binning",
    "binny": Path("/data/scratch/metapanclust_data/cami2_marine/binny_contig2bin.tsv"),
}


def main():
    p = argparse.ArgumentParser(description="NCLB v3: LLM-only MAG refinement harness")
    # Input source: either generic metagenome files (--fasta) OR CAMI II cache (--cami2-cache)
    p.add_argument("--fasta", type=Path, default=None, help="Assembly contigs FASTA (.fa/.fna/.gz) for arbitrary metagenomes")
    p.add_argument("--depths", type=Path, default=None, help="Contig depth table (JGI/MetaBAT2/CoverM or contig\\tdepth TSV)")
    p.add_argument("--markers", type=Path, default=None, help="Per-contig marker genes (.json or contig\\tmarker TSV)")
    p.add_argument("--marker-sets", type=Path, default=None, help="Domain collocated marker sets JSON (CheckM format)")
    p.add_argument("--taxonomy", type=Path, default=None, help="Per-contig taxonomy TSV (Kraken2 7-rank or GTDB lineage)")
    p.add_argument("--min-len", type=int, default=1000, help="Minimum contig length (bp) to include in workspace")
    p.add_argument("--cami2-cache", type=Path, default=Path("/data/scratch/nclb_cami2_cache"))
    p.add_argument("--binner", type=str, required=True, help="CAMI2 binner shorthand or path to contig2bin TSV/.binning")
    p.add_argument("--extra-binners", type=str, default="", help="Comma-separated binner names/paths for ensemble mode (empty = single-binner mode)")
    p.add_argument("--outdir", "-o", type=Path, required=True)
    p.add_argument("--model", type=str, default="claude-sonnet-5-5")
    p.add_argument("--model-hard", type=str, default=None)
    p.add_argument("--model-fast", type=str, default=None)
    p.add_argument("--budget", type=float, default=15.0, help="Hard USD budget cap")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-p1", type=int, default=None)
    p.add_argument("--max-p2", type=int, default=None)
    p.add_argument("--max-p3", type=int, default=None)
    p.add_argument("--no-p1", action="store_true")
    p.add_argument("--no-p2", action="store_true")
    p.add_argument("--no-p3", action="store_true")
    p.add_argument("--p1-rounds", type=int, default=2, help="Max recursive Phase 1 rounds for split daughters")
    p.add_argument("--run-rescue", action="store_true", help="Enable Phase 4 LLM unbinned-bin rescue (ensemble mode)")
    p.add_argument("--max-p4", type=int, default=None)
    p.add_argument("--all-bins-p1", action="store_true", help="Inspect ALL bins >= min-bin-bp in P1, not just flagged ones")
    p.add_argument("--no-taxonomy", action="store_true", help="Ablation mode: hide all contig taxonomy from the harness")
    p.add_argument("--target-bins-file", type=Path, default=None, help="Optional file with one bin_id per line (for dev subset)")
    p.add_argument("--eval-cami2", action="store_true", help="Run AMBER-exact CAMI II Marine ground-truth evaluation after refinement")
    p.add_argument("--eval-cami3", action="store_true", help="Run AMBER-exact CAMI III Human Gut Toy ground-truth evaluation after refinement")
    p.add_argument("--cami3-truth", type=Path, default=Path("/data/scratch/nclb_cami3_short/truth/gsa_pooled_mapping.tsv.gz"))
    args = p.parse_args()

    binning_path = CAMI2_BINNERS.get(args.binner, Path(args.binner))
    if not binning_path.exists():
        print(f"[ERROR] Binning file not found: {binning_path}", file=sys.stderr)
        sys.exit(1)

    extra_paths = {}
    if args.extra_binners:
        for item in args.extra_binners.split(","):
            item = item.strip()
            if not item:
                continue
            ep = CAMI2_BINNERS.get(item, Path(item))
            if ep.exists():
                extra_paths[item] = ep

    target_bins = None
    if args.target_bins_file and args.target_bins_file.exists():
        target_bins = [l.strip() for l in args.target_bins_file.read_text().splitlines() if l.strip()]

    if args.fasta is not None:
        print(f"[INFO] Loading metagenome workspace from FASTA {args.fasta} (binner={args.binner}, extra={list(extra_paths.keys())})", file=sys.stderr, flush=True)
        ws = MetagenomeWorkspace.from_files(
            fasta_path=args.fasta,
            binning_path=binning_path,
            depths_path=args.depths,
            markers_path=args.markers,
            marker_sets_path=args.marker_sets,
            taxonomy_path=args.taxonomy,
            extra_binner_paths=extra_paths or None,
            min_len=args.min_len,
        )
    else:
        print(f"[INFO] Loading CAMI II workspace from {args.cami2_cache} (binner={args.binner}, extra={list(extra_paths.keys())})", file=sys.stderr, flush=True)
        ws = MetagenomeWorkspace.from_cami2_cache(
            cache_dir=args.cami2_cache,
            binning_path=binning_path,
            extra_binner_paths=extra_paths or None,
            min_len=args.min_len,
        )
    if args.no_taxonomy:
        ws.taxonomy = [None] * ws.n_contigs
        print("[INFO] --no-taxonomy ablation enabled: all contig taxonomy cleared.", file=sys.stderr, flush=True)
    before_map = ws.to_contig_bin_map()

    cfg = RefinementConfig(
        model_default=args.model,
        model_hard=args.model_hard,
        model_fast=args.model_fast,
        max_budget_usd=args.budget,
        max_workers=args.workers,
        run_phase1=not args.no_p1,
        run_phase2=not args.no_p2,
        run_phase3=not args.no_p3,
        max_p1_rounds=args.p1_rounds,
        run_phase4_rescue=args.run_rescue,
        only_flagged_phase1=not args.all_bins_p1,
        max_bins_p1=args.max_p1,
        max_bins_p2=args.max_p2,
        max_bins_p3=args.max_p3,
        max_bins_p4=args.max_p4,
        target_bin_ids=target_bins,
        outdir=args.outdir,
    )
    engine = RefinementEngine(ws, cfg)
    summary = engine.run_all()
    print(json.dumps(summary, indent=2), file=sys.stderr)

    if args.eval_cami2:
        from nclb.benchmark.cami2 import CAMI2GroundTruth
        gt = CAMI2GroundTruth()
        after_map = ws.to_contig_bin_map()
        cmp_full = gt.compare_before_after(before_map, after_map, label_before=args.binner, label_after=f"{args.binner}+nclb")
        (args.outdir / "cami2_eval.json").write_text(json.dumps(cmp_full, indent=2))
        eb = gt.evaluate_mapping(before_map, args.binner, min_bp=200000)
        ea = gt.evaluate_mapping(after_map, f"{args.binner}+nclb", min_bp=200000)
        print("\n=== CAMI II MARINE GROUND-TRUTH EVALUATION (>=200kb) ===", flush=True)
        print(eb.format_row(), flush=True)
        print(ea.format_row(), flush=True)
        print("Delta:", json.dumps(cmp_full["delta"]), flush=True)
        print(f"Gained HQ: {len(cmp_full['gained_hq'])} | Lost HQ: {len(cmp_full['lost_hq'])} | "
              f"Improved Q5: {cmp_full['n_improved_q5']} | Regressed Q5: {cmp_full['n_regressed_q5']}", flush=True)


    if args.eval_cami3:
        from nclb.benchmark.cami3 import CAMI3GroundTruth
        gt = CAMI3GroundTruth(args.cami3_truth)
        after_map = ws.to_contig_bin_map()
        b_label = Path(args.binner).stem
        cmp_full = gt.compare_before_after(before_map, after_map, label_before=b_label, label_after=f"{b_label}+nclb")
        (args.outdir / "cami3_eval.json").write_text(json.dumps(cmp_full, indent=2))
        eb = gt.evaluate_mapping(before_map, b_label, min_bp=200000)
        ea = gt.evaluate_mapping(after_map, f"{b_label}+nclb", min_bp=200000)
        print("\n=== CAMI III HUMAN GUT GROUND-TRUTH EVALUATION (>=200kb) ===", flush=True)
        print(eb.format_row(), flush=True)
        print(ea.format_row(), flush=True)
        print("Delta:", json.dumps(cmp_full["delta"]), flush=True)
        print(f"Gained HQ: {len(cmp_full['gained_hq'])} | Lost HQ: {len(cmp_full['lost_hq'])} | "
              f"Improved Q5: {cmp_full['n_improved_q5']} | Regressed Q5: {cmp_full['n_regressed_q5']}", flush=True)


if __name__ == "__main__":
    main()
