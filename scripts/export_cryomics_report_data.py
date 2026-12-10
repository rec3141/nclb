#!/usr/bin/env python3
"""Export derived CSV datasets and 1200x800 thumbnail for cryomics.org/reports/llm-mag-refinement."""

from __future__ import annotations

import csv
import json
from pathlib import Path

SUMMARY_JSON = Path("/data/scratch/nclb_runs/benchmark_summary.json")
REPORT_DIR = Path("/data/dev/cryomics.org/site/reports/llm-mag-refinement")
DATA_DIR = REPORT_DIR / "data"
IMG_DIR = REPORT_DIR / "img"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    d = json.loads(SUMMARY_JSON.read_text())
    runs = d["runs"]
    raw_concoct = runs["full_concoct_sonnet"]["eval"]["before"]

    # 1. binners.csv (primary headline comparison: 7 single binners + LLM ensemble)
    binner_specs = [
        ("full_concoct_sonnet", "CONCOCT", "single", "Sonnet 5.5", False, None),
        ("full_concoct_haiku", "CONCOCT (Haiku)", "single", "Haiku 5.5", False, None),
        ("full_metabat2_sonnet", "MetaBAT2", "single", "Sonnet 5.5", False, None),
        ("full_maxbin2_sonnet", "MaxBin2", "single", "Sonnet 5.5", False, None),
        ("full_binny_haiku", "Binny", "single", "Haiku 5.5", False, None),
        ("full_metabinner_haiku", "MetaBinner", "single", "Haiku 5.5", False, None),
        ("full_vamb_opus", "VAMB (Opus)", "single", "Opus 5.5", False, None),
        ("full_vamb_sonnet", "VAMB (Sonnet)", "single", "Sonnet 5.5", False, None),
        ("full_vamb_haiku", "VAMB (Haiku)", "single", "Haiku 5.5", False, None),
        ("full_ultrabinner_sonnet", "UltraBinner", "single", "Sonnet 5.5", False, None),
        ("full_ensemble_concoct_tiered", "Ensemble Cycle 1", "ensemble", "Sonnet + Haiku", False, None),
        (
            "full_ensemble_concoct_final",
            "LLM Ensemble (6+1)",
            "ensemble",
            "Tiered + Opus",
            True,
            round(
                runs["full_ensemble_concoct_tiered"]["cost_usd"]
                + runs["full_ensemble_concoct_cycle2_opus"]["cost_usd"]
                + runs["full_ensemble_concoct_final"]["cost_usd"],
                2,
            ),
        ),
    ]
    binner_rows = []
    for rkey, label, mode, model, use_raw_concoct, custom_cost in binner_specs:
        r = runs[rkey]
        ev = r["eval"]
        b = raw_concoct if use_raw_concoct else ev["before"]
        a = ev["after"]
        spend = custom_cost if custom_cost is not None else round(r["cost_usd"], 2)
        if use_raw_concoct:
            # Derive exact unique HQ genome-ID transitions directly from stored genome sets
            c_before_hq = (
                set(runs["full_concoct_sonnet"]["hq_genomes"])
                - {x["genome"] for x in runs["full_concoct_sonnet"]["eval"]["gained_hq"]}
                | {x["genome"] for x in runs["full_concoct_sonnet"]["eval"]["lost_hq"]}
            )
            e_after_hq = set(r["hq_genomes"])
            gained_hq = len(e_after_hq - c_before_hq)
            lost_hq = len(c_before_hq - e_after_hq)
        else:
            gained_hq = len(ev["gained_hq"])
            lost_hq = len(ev["lost_hq"])
        binner_rows.append({
            "run": rkey,
            "binner": label,
            "mode": mode,
            "model": model,
            "spend_usd": f"{spend:.2f}",
            "bins_before": b["n_bins"],
            "bins_after": a["n_bins"],
            "hq_before": b["unique_genomes_hq"],
            "hq_after": a["unique_genomes_hq"],
            "q70_before": b["unique_genomes_q70"],
            "q70_after": a["unique_genomes_q70"],
            "mq_before": b["unique_genomes_mq"],
            "mq_after": a["unique_genomes_mq"],
            "purity_before": f"{b['bp_weighted_purity']:.6f}",
            "purity_after": f"{a['bp_weighted_purity']:.6f}",
            "comp_before": f"{b['bp_weighted_completeness']:.6f}",
            "comp_after": f"{a['bp_weighted_completeness']:.6f}",
            "f1_before": f"{b['bp_f1']:.6f}",
            "f1_after": f"{a['bp_f1']:.6f}",
            "med_x_before": f"{b['median_contamination']:.6f}",
            "med_x_after": f"{a['median_contamination']:.6f}",
            "contam_gt5_before": b["n_contam_gt5"],
            "contam_gt5_after": a["n_contam_gt5"],
            "split_before": b["n_split_genomes"],
            "split_after": a["n_split_genomes"],
            "correct_bp_before": f"{b['correct_bp_frac']:.6f}",
            "correct_bp_after": f"{a['correct_bp_frac']:.6f}",
            "gained_hq": gained_hq,
            "lost_hq": lost_hq,
        })
    write_csv(DATA_DIR / "binners.csv", list(binner_rows[0].keys()), binner_rows)

    # 2. scaling.csv (Claude 5.5 scaling law on VAMB and CONCOCT)
    scaling_specs = [
        ("VAMB", "Raw", None),
        ("VAMB", "Haiku 5.5", "full_vamb_haiku"),
        ("VAMB", "Sonnet 5.5", "full_vamb_sonnet"),
        ("VAMB", "Opus 5.5", "full_vamb_opus"),
        ("CONCOCT", "Raw", None),
        ("CONCOCT", "Haiku 5.5", "full_concoct_haiku"),
        ("CONCOCT", "Sonnet 5.5", "full_concoct_sonnet"),
    ]
    scaling_rows = []
    for bname, mlbl, rkey in scaling_specs:
        if rkey is None:
            ref = runs["full_vamb_sonnet" if bname == "VAMB" else "full_concoct_sonnet"]["eval"]["before"]
            scaling_rows.append({
                "binner": bname,
                "model": mlbl,
                "spend_usd": "0.00",
                "hq": ref["unique_genomes_hq"],
                "q70": ref["unique_genomes_q70"],
                "mq": ref["unique_genomes_mq"],
                "purity": f"{ref['bp_weighted_purity']:.6f}",
                "f1": f"{ref['bp_f1']:.6f}",
                "split_verdicts": 0,
                "merge_verdicts": 0,
                "improved_q5": 0,
                "regressed_q5": 0,
            })
        else:
            r = runs[rkey]
            a = r["eval"]["after"]
            vc = r["summary"].get("verdict_counts", {})
            scaling_rows.append({
                "binner": bname,
                "model": mlbl,
                "spend_usd": f"{r['cost_usd']:.2f}",
                "hq": a["unique_genomes_hq"],
                "q70": a["unique_genomes_q70"],
                "mq": a["unique_genomes_mq"],
                "purity": f"{a['bp_weighted_purity']:.6f}",
                "f1": f"{a['bp_f1']:.6f}",
                "split_verdicts": vc.get("phase1_purify_split:split", 0),
                "merge_verdicts": vc.get("phase2_merge:merged", 0),
                "improved_q5": r["eval"]["n_improved_q5"],
                "regressed_q5": r["eval"]["n_regressed_q5"],
            })
    write_csv(DATA_DIR / "scaling.csv", list(scaling_rows[0].keys()), scaling_rows)

    # 3. novelty.csv (taxonomic novelty categories before vs after)
    nov_specs = [
        ("full_concoct_sonnet", "CONCOCT (Sonnet 5.5)", False),
        ("full_vamb_opus", "VAMB (Opus 5.5)", False),
        ("full_ultrabinner_sonnet", "UltraBinner (Sonnet 5.5)", False),
        ("full_ensemble_concoct_final", "LLM Ensemble (CONCOCT + 6)", True),
    ]
    cats = ["known_strain", "new_strain", "new_species", "new_genus", "new_family", "new_order"]
    nov_rows = []
    for rkey, label, use_raw_concoct in nov_specs:
        ev = runs[rkey]["eval"]
        bc = raw_concoct["by_category"] if use_raw_concoct else ev["before"]["by_category"]
        ac = ev["after"]["by_category"]
        for cat in cats:
            nov_rows.append({
                "run": rkey,
                "run_label": label,
                "category": cat,
                "hq_before": bc.get(cat, {}).get("hq", 0),
                "hq_after": ac.get(cat, {}).get("hq", 0),
                "mq_before": bc.get(cat, {}).get("mq", 0),
                "mq_after": ac.get(cat, {}).get("mq", 0),
            })
    write_csv(DATA_DIR / "novelty.csv", list(nov_rows[0].keys()), nov_rows)

    # 4. ablations.csv (50-bin dev-set progression v1 -> v2 -> v3)
    abl_specs = [
        ("v1_dev_concoct_sonnet", "CONCOCT (50 bins)", "v1", "Initial GMM + taxonomy + E=1e-10 markers"),
        ("v2_dev_concoct_sonnet", "CONCOCT (50 bins)", "v2", "CheckM GA/TC cutoffs + recursive P1 + centroids"),
        ("v1_dev_ultrabinner_sonnet", "UltraBinner (50 bins)", "v1", "Initial harness"),
        ("v2_dev_ultrabinner_sonnet", "UltraBinner (50 bins)", "v2", "Calibrated CheckM + tightened recruitment"),
        ("v3_dev_ultrabinner_sonnet", "UltraBinner (50 bins)", "v3", "+ Unweighted stealth outlier tails"),
        ("v2_dev_vamb_sonnet", "VAMB (44 bins)", "v2", "Calibrated CheckM + tightened recruitment"),
        ("v3_dev_vamb_sonnet", "VAMB (44 bins)", "v3", "+ Marine chromid/megaplasmid merge surfacing"),
    ]
    abl_rows = []
    for rkey, blbl, ver, change in abl_specs:
        r = runs[rkey]
        ev = r["eval"]
        dl = ev["delta"]
        abl_rows.append({
            "run": rkey,
            "binner": blbl,
            "version": ver,
            "change": change,
            "spend_usd": f"{r['cost_usd']:.2f}",
            "hq_delta": dl["hq_90_5"],
            "q70_delta": dl["q_70_10"],
            "mq_delta": dl["mq_50_10"],
            "improved_q5": ev["n_improved_q5"],
            "regressed_q5": ev["n_regressed_q5"],
            "lost_hq": len(ev["lost_hq"]),
        })
    write_csv(DATA_DIR / "ablations.csv", list(abl_rows[0].keys()), abl_rows)

    # 5. cami3.csv (strictly frozen out-of-sample CAMI III Human Gut Toy benchmark)
    c3_root = Path("/data/scratch/nclb_cami3_runs")
    c3_raw = json.loads((c3_root / "raw_baselines.json").read_text())["raw_binners"]
    c3_rows = []
    # Raw single & ensemble baselines
    raw_specs = [
        ("raw_maxbin", "MaxBin 2 (raw)", "raw_single", "—"),
        ("raw_lorbin", "LorBin (raw)", "raw_single", "—"),
        ("raw_vamb", "VAMB (raw)", "raw_single", "—"),
        ("raw_semibin", "SemiBin2 (raw)", "raw_single", "—"),
        ("raw_metabat", "MetaBAT 2 (raw)", "raw_single", "—"),
        ("raw_dastool", "DAS Tool (5-binner)", "raw_ensemble", "—"),
        ("raw_binette", "Binette (CheckM2 5-binner)", "raw_ensemble", "—"),
    ]
    for rkey, label, mode, model in raw_specs:
        bkey = rkey.replace("raw_", "")
        ev = c3_raw[bkey]
        c3_rows.append({
            "run": rkey,
            "label": label,
            "mode": mode,
            "model": model,
            "taxonomy": "—",
            "spend_usd": "0.00",
            "bins": ev["n_bins"],
            "hq": ev["unique_genomes_hq"],
            "q70": ev["unique_genomes_q70"],
            "mq": ev["unique_genomes_mq"],
            "purity": f"{ev['bp_weighted_purity']:.6f}",
            "comp": f"{ev['bp_weighted_completeness']:.6f}",
            "f1": f"{ev['bp_f1']:.6f}",
            "med_x": f"{ev['median_contamination']:.6f}",
            "contam_gt5": ev["n_contam_gt5"],
            "split": ev["n_split_genomes"],
            "correct_bp": f"{ev['correct_bp_frac']:.6f}",
            "gained_hq": 0,
            "lost_hq": 0,
            "improved_q5": 0,
            "regressed_q5": 0,
        })
    # LLM-refined runs (frozen at commit 148bc05)
    c3_llm_specs = [
        ("cami3_maxbin_haiku", "MaxBin 2 + Haiku 5.5", "llm_single", "Haiku 5.5", "Kraken 2", "cami3_eval.json", None),
        ("cami3_vamb_notax_tiered", "VAMB + NCLB (no taxonomy)", "llm_notax", "Tiered 5.5", "None (ablation)", "cami3_eval.json", None),
        ("cami3_vamb_tiered", "VAMB + NCLB (+Kraken 2)", "llm_single", "Tiered 5.5", "Kraken 2", "cami3_eval.json", None),
        ("cami3_binette_tiered", "Binette + NCLB", "llm_single", "Tiered 5.5", "Kraken 2", "cami3_eval.json", None),
        ("cami3_ensemble_binette_tiered", "Binette Ensemble + NCLB", "llm_ensemble", "Tiered 5.5", "Kraken 2", "cami3_eval.json", None),
        (
            "cami3_ensemble_vamb_pure5_p234",
            "Pure 5-Binner LLM Ensemble",
            "llm_ensemble",
            "Opus/Sonnet/Haiku",
            "Kraken 2",
            "cami3_eval_vs_raw_vamb.json",
            round(
                json.loads((c3_root / "cami3_ensemble_vamb_pure5/run_summary.json").read_text())["budget"]["spent_usd"]
                + json.loads((c3_root / "cami3_ensemble_vamb_pure5_p234/run_summary.json").read_text())["budget"]["spent_usd"],
                2,
            ),
        ),
    ]
    for rkey, label, mode, model, tax, eval_fname, custom_cost in c3_llm_specs:
        rdir = c3_root / rkey
        ev_full = json.loads((rdir / eval_fname).read_text())
        a = ev_full["after"]
        rs = json.loads((rdir / "run_summary.json").read_text())
        spend = custom_cost if custom_cost is not None else round(rs["budget"]["spent_usd"], 2)
        c3_rows.append({
            "run": rkey,
            "label": label,
            "mode": mode,
            "model": model,
            "taxonomy": tax,
            "spend_usd": f"{spend:.2f}",
            "bins": a["n_bins"],
            "hq": a["unique_genomes_hq"],
            "q70": a["unique_genomes_q70"],
            "mq": a["unique_genomes_mq"],
            "purity": f"{a['bp_weighted_purity']:.6f}",
            "comp": f"{a['bp_weighted_completeness']:.6f}",
            "f1": f"{a['bp_f1']:.6f}",
            "med_x": f"{a['median_contamination']:.6f}",
            "contam_gt5": a["n_contam_gt5"],
            "split": a["n_split_genomes"],
            "correct_bp": f"{a['correct_bp_frac']:.6f}",
            "gained_hq": len(ev_full["gained_hq"]),
            "lost_hq": len(ev_full["lost_hq"]),
            "improved_q5": ev_full["n_improved_q5"],
            "regressed_q5": ev_full["n_regressed_q5"],
        })
    write_csv(DATA_DIR / "cami3.csv", list(c3_rows[0].keys()), c3_rows)

    # 6. Generate clean 1200x800 social/index thumbnail using Cryomics Lab palette
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    thumb_items = [
        ("CONCOCT", 79, 330, "#2a78d6"),
        ("MetaBAT2", 130, 206, "#2a78d6"),
        ("MaxBin2", 176, 236, "#2a78d6"),
        ("Binny", 215, 228, "#1baf7a"),
        ("MetaBinner", 239, 312, "#1baf7a"),
        ("VAMB", 260, 314, "#2a78d6"),
        ("UltraBinner", 261, 315, "#2a78d6"),
        ("Ensemble", 79, 338, "#6250d6"),
    ]
    xs = np.arange(len(thumb_items))
    w = 0.36
    ax.bar(xs - w / 2, [t[1] for t in thumb_items], w, color="#8a9aa3", label="Raw binner")
    ax.bar(xs + w / 2, [t[2] for t in thumb_items], w, color=[t[3] for t in thumb_items], label="+ NCLB v3 LLM")
    ax.axhline(338, color="#e34948", linestyle="--", linewidth=1.4, label="8-binner oracle union (338)")
    for i, (_, b, a, _) in enumerate(thumb_items):
        ax.text(i + w / 2, a + 6, str(a), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#14232c")
    ax.set_xticks(xs)
    ax.set_xticklabels([t[0] for t in thumb_items], fontsize=7.5, rotation=20, ha="right", color="#3f5560")
    ax.set_ylabel("Unique HQ MAGs (≥90% / ≤5%)", fontsize=8.5, color="#3f5560")
    ax.set_title("LLM-only MAG refinement on CAMI II Marine", fontsize=10.5, fontweight="bold", color="#14232c", pad=10)
    ax.set_ylim(0, 435)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8a9aa3")
    ax.spines["bottom"].set_color("#8a9aa3")
    ax.grid(axis="y", color="#e6ecef", linestyle="-", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    plt.tight_layout()
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG_DIR / "thumb.png", dpi=200)
    plt.close(fig)
    print(f"[OK] Exported 4 CSVs to {DATA_DIR} and 1200x800 thumbnail to {IMG_DIR / 'thumb.png'}")


if __name__ == "__main__":
    main()
