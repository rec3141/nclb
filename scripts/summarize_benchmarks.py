#!/usr/bin/env python3
"""Aggregate all NCLB CAMI II Marine benchmark runs into tables, novelty stats, and publication plots."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

from nclb.benchmark.cami2 import CAMI2GroundTruth
from nclb.harness.workspace import _load_binning_tsv


CAMI2_BINNER_DIR = Path(
    "/data/scratch/metapanclust_data/cami2_marine/eval_repo/binning/genome_binning/"
    "marine_dataset/data/short_read_pooled_gold_standard_assembly"
)
RAW_BINNERS = {
    "UltraBinner": CAMI2_BINNER_DIR / "pensive_sinoussi_0.binning",
    "VAMB": CAMI2_BINNER_DIR / "vamb_fa045c0_marine_l2000.binning",
    "MetaWRAP": CAMI2_BINNER_DIR / "furious_pare_0.binning",
    "MetaBinner": CAMI2_BINNER_DIR / "furious_ardinghelli_12.binning",
    "Binny": Path("/data/scratch/metapanclust_data/cami2_marine/binny_contig2bin.tsv"),
    "MaxBin2": CAMI2_BINNER_DIR / "elated_bardeen_0.binning",
    "MetaBAT2": CAMI2_BINNER_DIR / "sleepy_ptolemy_4x.binning",
    "CONCOCT": CAMI2_BINNER_DIR / "concoct1.1.0_marine.binning",
}


def load_run_record(run_dir: Path, gt: CAMI2GroundTruth | None = None) -> dict | None:
    sum_p = run_dir / "run_summary.json"
    eval_p = run_dir / "cami2_eval.json"
    if not sum_p.exists() or not eval_p.exists():
        return None
    summary = json.loads(sum_p.read_text())
    ev = json.loads(eval_p.read_text())
    rec = {
        "name": run_dir.name,
        "summary": summary,
        "eval": ev,
        "cost_usd": summary.get("budget", {}).get("spent_usd", 0.0),
        "elapsed_sec": summary.get("elapsed_sec", 0.0),
    }
    if gt is not None and (run_dir / "refined_contig2bin.tsv").exists():
        ea = gt.evaluate_mapping(_load_binning_tsv(run_dir / "refined_contig2bin.tsv"), run_dir.name, min_bp=200000)
        hq_by_cat = Counter()
        mq_by_cat = Counter()
        seen_hq, seen_mq = set(), set()
        for b in ea.per_bin:
            if b.genome and b.is_hq and b.genome not in seen_hq:
                seen_hq.add(b.genome)
                hq_by_cat[b.category] += 1
            if b.genome and b.is_mq and b.genome not in seen_mq:
                seen_mq.add(b.genome)
                mq_by_cat[b.category] += 1
        rec["novelty_hq"] = dict(hq_by_cat)
        rec["novelty_mq"] = dict(mq_by_cat)
        rec["hq_genomes"] = sorted(seen_hq)
        rec["mq_genomes"] = sorted(seen_mq)
    return rec


def make_figure(records: dict[str, dict], oracle_hq: int, oracle_mq: int, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)

    # --- Panel A: Full-Scale Before vs After HQ MAGs across Binners ---
    ax = axes[0]
    binner_runs = [
        ("CONCOCT\n(Sonnet)", "full_concoct_sonnet", "CONCOCT"),
        ("MetaBAT2\n(Sonnet)", "full_metabat2_sonnet", "MetaBAT2"),
        ("MaxBin2\n(Sonnet)", "full_maxbin2_sonnet", "MaxBin2"),
        ("Binny\n(Haiku)", "full_binny_haiku", "Binny"),
        ("MetaBinner\n(Haiku)", "full_metabinner_haiku", "MetaBinner"),
        ("VAMB\n(Opus)", "full_vamb_opus", "VAMB"),
        ("UltraBinner\n(Sonnet)", "full_ultrabinner_sonnet", "UltraBinner"),
        ("Ensemble\n(LLM)", "full_ensemble_concoct_final", "CONCOCT"),
    ]
    labels, before_hq, after_hq = [], [], []
    for lbl, rname, raw_key in binner_runs:
        if rname in records:
            ev = records[rname]["eval"]
            labels.append(lbl)
            bhq = records["full_concoct_sonnet"]["eval"]["before"]["hq_90_5"] if raw_key == "CONCOCT" and "full_concoct_sonnet" in records else ev["before"]["hq_90_5"]
            before_hq.append(bhq)
            after_hq.append(ev["after"]["hq_90_5"])

    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w / 2, before_hq, w, label="Raw binner", color="#94a3b8", edgecolor="#475569", linewidth=0.7)
    colors_a = ["#7c3aed" if "Ensemble" in l else ("#059669" if "Haiku" in l else "#2563eb") for l in labels]
    ax.bar(x + w / 2, after_hq, w, label="+ NCLB (Sonnet/Opus)", color=colors_a, edgecolor="#1e293b", linewidth=0.7)
    # Legend proxies for Haiku & Ensemble colors
    from matplotlib.patches import Patch
    handles, leg_labels = ax.get_legend_handles_labels()
    handles.extend([
        Patch(facecolor="#059669", edgecolor="#1e293b", label="+ NCLB (Haiku 5.5)"),
        Patch(facecolor="#7c3aed", edgecolor="#1e293b", label="+ NCLB Ensemble (6+1)"),
    ])
    line_h = ax.axhline(oracle_hq, color="#dc2626", linestyle="--", linewidth=1.4, label=f"8-binner oracle union ({oracle_hq} HQ)")
    handles.append(line_h)
    for b, a, xi in zip(before_hq, after_hq, x):
        ax.text(xi - w / 2, b + 5, str(b), ha="center", va="bottom", fontsize=7.3, color="#475569")
        ax.text(xi + w / 2, a + 5, f"{a}\n(+{a-b})", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=18, ha="right")
    ax.set_ylabel("Unique High-Quality MAGs (≥90% comp, ≤5% contam)")
    ax.set_title("A. Full CAMI II Marine: HQ MAG Recovery")
    ax.set_ylim(0, max(after_hq + [oracle_hq]) + 95)
    ax.legend(handles=handles, loc="upper left", fontsize=7.5, frameon=False, ncol=2)

    # --- Panel B: Model Scaling (Cost vs HQ MAGs) ---
    ax = axes[1]
    # Explicit non-overlapping label positions (xytext in data coords, ha)
    pos_overrides = {
        ("VAMB", "Raw"): (1.5, 245, "left"),
        ("VAMB", "Haiku 5.5"): (2.5, 270, "left"),
        ("VAMB", "Sonnet 5.5"): (14.5, 265, "center"),
        ("VAMB", "Opus 5.5"): (23.0, 280, "right"),
        ("CONCOCT", "Raw"): (1.8, 78, "left"),
        ("CONCOCT", "Haiku 5.5"): (4.0, 326, "left"),
        ("CONCOCT", "Sonnet 5.5"): (16.5, 355, "center"),
    }
    scaling_specs = [
        ("VAMB", [
            ("Raw", 0.0, None, "#64748b", "s"),
            ("Haiku 5.5", None, "full_vamb_haiku", "#10b981", "o"),
            ("Sonnet 5.5", None, "full_vamb_sonnet", "#2563eb", "o"),
            ("Opus 5.5", None, "full_vamb_opus", "#7c3aed", "D"),
        ]),
        ("CONCOCT", [
            ("Raw", 0.0, None, "#64748b", "s"),
            ("Haiku 5.5", None, "full_concoct_haiku", "#059669", "^"),
            ("Sonnet 5.5", None, "full_concoct_sonnet", "#1d4ed8", "^"),
        ]),
    ]
    for bname, pts in scaling_specs:
        xs, ys = [], []
        raw_hq = None
        for _, _, rname, _, _ in pts:
            if rname and rname in records:
                raw_hq = records[rname]["eval"]["before"]["hq_90_5"]
                break
        if raw_hq is None:
            continue
        for mlbl, fixed_cost, rname, col, mkr in pts:
            if rname is None:
                c, hq = 0.0, raw_hq
            elif rname in records:
                c = records[rname]["cost_usd"]
                hq = records[rname]["eval"]["after"]["hq_90_5"]
            else:
                continue
            xs.append(c)
            ys.append(hq)
            ax.scatter([c], [hq], color=col, marker=mkr, s=75, zorder=5, edgecolors="#0f172a", linewidths=0.7)
            tx, ty, ha = pos_overrides.get((bname, mlbl), (c + 0.8, hq + 8, "left"))
            ax.annotate(
                f"{bname} {mlbl}\n({hq} HQ, ${c:.2f})",
                xy=(c, hq),
                xytext=(tx, ty),
                fontsize=7.6,
                ha=ha,
                color="#0f172a",
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7, shrinkA=2, shrinkB=4),
            )
        ax.plot(xs, ys, linestyle="-", linewidth=1.6, alpha=0.7, color="#2563eb" if bname == "VAMB" else "#f59e0b", label=f"{bname} scaling")
    ax.axhline(oracle_hq, color="#dc2626", linestyle="--", linewidth=1.2, alpha=0.85, label=f"Oracle union ({oracle_hq} HQ)")
    ax.set_xlabel("Total Anthropic API Spend (USD, with prompt caching)")
    ax.set_ylabel("Unique High-Quality MAGs (≥90% / ≤5%)")
    ax.set_title("B. Claude 5.5 Model Scaling (Cost vs HQ)")
    ax.set_xlim(-1.2, 27.5)
    ax.set_ylim(55, 385)
    ax.legend(loc="lower right", fontsize=8.0, frameon=False)

    # --- Panel C: Purity vs Completeness (F1 Shift) ---
    ax = axes[2]
    shift_runs = [
        ("CONCOCT", "full_concoct_sonnet", None, (-11.0, 0.9)),
        ("MetaBAT2", "full_metabat2_sonnet", None, (-12.5, 0.65)),
        ("MaxBin2", "full_maxbin2_sonnet", None, (-4.5, -1.05)),
        ("Binny", "full_binny_haiku", None, (-9.5, 0.65)),
        ("MetaBinner", "full_metabinner_haiku", None, (-12.0, -0.95)),
        ("VAMB (Opus)", "full_vamb_opus", None, (-12.5, -1.0)),
        ("UltraBinner", "full_ultrabinner_sonnet", None, (1.2, 0.35)),
        ("Ensemble (LLM)", "full_ensemble_concoct_final", "full_concoct_sonnet", (-11.0, -1.05)),
    ]
    for lbl, rname, raw_ref, (dx_t, dy_t) in shift_runs:
        if rname not in records:
            continue
        ev = records[rname]["eval"]
        b = records[raw_ref]["eval"]["before"] if raw_ref and raw_ref in records else ev["before"]
        a = ev["after"]
        bp, bc = b["bp_weighted_purity"] * 100, b["bp_weighted_completeness"] * 100
        ap, ac = a["bp_weighted_purity"] * 100, a["bp_weighted_completeness"] * 100
        ax.scatter([bp], [bc], color="#94a3b8", s=55, edgecolors="#475569", zorder=4)
        ax.scatter([ap], [ac], color="#7c3aed" if "Ensemble" in lbl else ("#059669" if lbl in ("Binny", "MetaBinner") else "#2563eb"), s=80, edgecolors="#0f172a", zorder=5)
        ax.annotate(
            "", xy=(ap, ac), xytext=(bp, bc),
            arrowprops=dict(arrowstyle="->", color="#1e293b", lw=1.2, shrinkA=4, shrinkB=5),
        )
        ax.annotate(
            f"{lbl} ({a['bp_f1']:.3f})",
            xy=(ap, ac),
            xytext=(ap + dx_t, ac + dy_t),
            fontsize=7.6,
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#cbd5e1", lw=0.6, shrinkA=1, shrinkB=4),
        )
    ax.set_xlabel("bp-Weighted Purity (%)")
    ax.set_ylabel("bp-Weighted Completeness (%)")
    ax.set_title("C. Assembly-Wide Purity–Completeness Shift")
    ax.set_xlim(50, 106)
    ax.set_ylim(79, 93.5)
    ax.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved figure to {out_png}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, default=Path("/data/scratch/nclb_runs"))
    p.add_argument("--out-json", type=Path, default=Path("/data/scratch/nclb_runs/benchmark_summary.json"))
    p.add_argument("--out-png", type=Path, default=Path("/data/dev/nclb/docs/cami2_benchmark_summary.png"))
    args = p.parse_args()

    gt = CAMI2GroundTruth()

    # Compute raw baselines + oracle union
    raw_stats = {}
    oracle_hq_set, oracle_mq_set = set(), set()
    for bname, bpath in RAW_BINNERS.items():
        if not bpath.exists():
            continue
        ev = gt.evaluate_mapping(_load_binning_tsv(bpath), bname, min_bp=200000)
        raw_stats[bname] = ev.to_dict()
        for b in ev.per_bin:
            if b.genome and b.is_hq:
                oracle_hq_set.add(b.genome)
            if b.genome and b.is_mq:
                oracle_mq_set.add(b.genome)

    records = {}
    total_spend = 0.0
    for d in sorted(args.runs_dir.iterdir()):
        if not d.is_dir():
            continue
        rec = load_run_record(d, gt=gt)
        if rec is not None:
            records[d.name] = rec
            total_spend += rec["cost_usd"]

    print(f"\n=== 8-BINNER ORACLE UNION: HQ={len(oracle_hq_set)} | MQ={len(oracle_mq_set)} ===")
    print(f"=== TOTAL COMPLETED RUNS: {len(records)} | TOTAL API SPEND: ${total_spend:.2f} / $185.00 ===\n")
    hdr = f"{'Run':34s} | {'Cost':>6s} | {'HQ Before->After':>18s} | {'MQ Before->After':>18s} | {'F1 B->A':>13s} | {'Pur B->A':>11s} | {'G/L HQ':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for name, rec in records.items():
        ev = rec["eval"]
        b, a = ev["before"], ev["after"]
        dhq = a["hq_90_5"] - b["hq_90_5"]
        dmq = a["mq_50_10"] - b["mq_50_10"]
        gl = f"+{len(ev['gained_hq'])}/-{len(ev['lost_hq'])}"
        print(
            f"{name:34s} | ${rec['cost_usd']:5.2f} | "
            f"{b['hq_90_5']:3d}->{a['hq_90_5']:3d} ({dhq:+4d})   | "
            f"{b['mq_50_10']:3d}->{a['mq_50_10']:3d} ({dmq:+4d})   | "
            f"{b['bp_f1']:.3f}->{a['bp_f1']:.3f} | "
            f"{b['bp_weighted_purity']:.3f}->{a['bp_weighted_purity']:.3f} | {gl:>7s}"
        )

    out_payload = {
        "oracle_union_hq": len(oracle_hq_set),
        "oracle_union_mq": len(oracle_mq_set),
        "total_spend_usd": round(total_spend, 4),
        "raw_baselines": raw_stats,
        "runs": records,
    }
    args.out_json.write_text(json.dumps(out_payload, indent=2))
    print(f"\n[OK] Saved summary JSON to {args.out_json}")

    make_figure(records, len(oracle_hq_set), len(oracle_mq_set), args.out_png)


if __name__ == "__main__":
    main()
