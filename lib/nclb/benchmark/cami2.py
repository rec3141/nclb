"""AMBER-exact ground-truth evaluator for the CAMI II Marine dataset.

Ground-truth files are ONLY imported here — never inside nclb.harness.

Follows AMBER's exact definitions (Meyer et al. 2018 / CAMI II):
  - Each bin's assigned genome is the genome contributing the maximum bp to that bin.
  - Completeness = (bp of dominant genome in bin) / (total bp of that genome in the GSA).
  - Contamination = 1 - (bp of dominant genome in bin) / (total bp of bin).
    (Purity = 1 - Contamination.)
  - Circular elements (plasmid, virus, unknown) in metadata.tsv count as contamination
    when inside a microbial genome bin; bins whose dominant source is plasmid/virus/unknown
    are excluded from microbial MAG counts (matching prepare.py & AMBER genome binning).
  - Reports BOTH bin-level counts AND unique-genome counts (preventing double-counting
    if a genome is split across two bins!).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

CAMI2_DEFAULT_DIR = Path("/data/scratch/metapanclust_data/cami2_marine")
NON_GENOME_CATS = {"plasmid", "unknown", "virus"}


@dataclass
class BinEval:
    bin_id: str
    bp: int
    n_contigs: int
    genome: str
    category: str
    completeness: float
    contamination: float
    purity: float
    n_genomes: int
    second_genome: str
    second_frac: float
    is_hq: bool
    is_q70: bool
    is_mq: bool


@dataclass
class EvalSummary:
    name: str
    n_bins: int
    hq_90_5: int
    q_70_10: int
    mq_50_10: int
    unique_genomes_hq: int
    unique_genomes_q70: int
    unique_genomes_mq: int
    binned_bp_frac: float
    correct_bp_frac: float
    bp_weighted_purity: float
    bp_weighted_completeness: float
    bp_f1: float
    median_completeness: float
    median_contamination: float
    mean_completeness: float
    mean_contamination: float
    n_contam_gt5: int
    n_contam_gt10: int
    n_split_genomes: int
    by_category: dict[str, dict[str, int]] = field(default_factory=dict)
    per_bin: list[BinEval] = field(default_factory=list)

    def to_dict(self, include_bins: bool = False) -> dict:
        d = {
            "name": self.name,
            "n_bins": self.n_bins,
            "hq_90_5": self.hq_90_5,
            "q_70_10": self.q_70_10,
            "mq_50_10": self.mq_50_10,
            "unique_genomes_hq": self.unique_genomes_hq,
            "unique_genomes_q70": self.unique_genomes_q70,
            "unique_genomes_mq": self.unique_genomes_mq,
            "binned_bp_frac": round(self.binned_bp_frac, 4),
            "correct_bp_frac": round(self.correct_bp_frac, 4),
            "bp_weighted_purity": round(self.bp_weighted_purity, 4),
            "bp_weighted_completeness": round(self.bp_weighted_completeness, 4),
            "bp_f1": round(self.bp_f1, 4),
            "median_completeness": round(self.median_completeness, 4),
            "median_contamination": round(self.median_contamination, 4),
            "mean_completeness": round(self.mean_completeness, 4),
            "mean_contamination": round(self.mean_contamination, 4),
            "n_contam_gt5": self.n_contam_gt5,
            "n_contam_gt10": self.n_contam_gt10,
            "n_split_genomes": self.n_split_genomes,
            "by_category": self.by_category,
        }
        if include_bins:
            d["per_bin"] = [vars(b) for b in self.per_bin]
        return d

    def format_row(self) -> str:
        return (
            f"{self.name:28s} | bins={self.n_bins:4d} | "
            f"HQ={self.hq_90_5:3d} (u={self.unique_genomes_hq:3d}) | "
            f"Q70={self.q_70_10:3d} | "
            f"MQ={self.mq_50_10:3d} (u={self.unique_genomes_mq:3d}) | "
            f"pur={self.bp_weighted_purity:.3f} comp={self.bp_weighted_completeness:.3f} F1={self.bp_f1:.3f} | "
            f"medC={self.median_completeness:.3f} medX={self.median_contamination:.3f} | "
            f"X>5%={self.n_contam_gt5:3d} split={self.n_split_genomes:3d}"
        )


class CAMI2GroundTruth:
    """Loaded CAMI II Marine ground truth for fast repeated evaluation."""

    def __init__(self, cami_dir: Path = CAMI2_DEFAULT_DIR):
        self.cami_dir = Path(cami_dir)
        gt_path = (
            self.cami_dir
            / "eval_repo/binning/genome_binning/marine_dataset/data/ground_truth/gsa_pooled_mapping_short.binning"
        )
        meta_path = self.cami_dir / "simulation_short_read/metadata.tsv"

        gt = pd.read_csv(
            gt_path,
            sep="\t",
            comment="@",
            header=None,
            names=["contig", "genome", "taxid", "len"],
        )
        meta = pd.read_csv(meta_path, sep="\t").set_index("genome_ID")

        self.contig_genome: dict[str, str] = dict(zip(gt["contig"], gt["genome"]))
        self.contig_len: dict[str, int] = dict(zip(gt["contig"], gt["len"].astype(int)))
        self.genome_len: dict[str, int] = gt.groupby("genome")["len"].sum().to_dict()
        self.genome_cat: dict[str, str] = meta["novelty_category"].to_dict()
        self.total_genome_bp: int = int(
            sum(bp for g, bp in self.genome_len.items() if self.genome_cat.get(g) not in NON_GENOME_CATS)
        )
        self.total_gsa_bp: int = int(gt["len"].sum())

    def evaluate_mapping(
        self,
        contig_to_bin: dict[str, str],
        name: str = "unnamed",
        min_bp: int = 0,
        subset_genomes: Optional[set[str]] = None,
    ) -> EvalSummary:
        """Evaluate a {contig_id: bin_id} mapping against CAMI II Marine ground truth."""
        bins: dict[str, list[tuple[str, str, int]]] = {}
        for cid, bid in contig_to_bin.items():
            if not bid:
                continue
            g = self.contig_genome.get(cid)
            if g is None:
                continue
            length = self.contig_len[cid]
            bins.setdefault(bid, []).append((cid, g, length))

        per_bin: list[BinEval] = []
        genome_bins: dict[str, list[BinEval]] = {}
        total_binned_bp = 0
        total_correct_bp = 0
        weighted_comp_num = 0.0

        for bid, items in bins.items():
            bp = sum(x[2] for x in items)
            if bp < min_bp:
                continue
            per_g: dict[str, int] = {}
            for _, g, l in items:
                per_g[g] = per_g.get(g, 0) + l
            ordered = sorted(per_g.items(), key=lambda kv: -kv[1])
            dom_g, dom_bp = ordered[0]
            cat = self.genome_cat.get(dom_g, "unknown")
            if cat in NON_GENOME_CATS:
                continue
            if subset_genomes is not None and dom_g not in subset_genomes:
                continue

            compl = dom_bp / max(self.genome_len[dom_g], 1)
            purity = dom_bp / max(bp, 1)
            contam = 1.0 - purity
            sec_g = ordered[1][0] if len(ordered) > 1 else ""
            sec_frac = ordered[1][1] / max(bp, 1) if len(ordered) > 1 else 0.0

            is_hq = (compl >= 0.90) and (contam <= 0.05)
            is_q70 = (compl >= 0.70) and (contam <= 0.10)
            is_mq = (compl >= 0.50) and (contam <= 0.10)

            be = BinEval(
                bin_id=bid,
                bp=bp,
                n_contigs=len(items),
                genome=dom_g,
                category=cat,
                completeness=compl,
                contamination=contam,
                purity=purity,
                n_genomes=len(ordered),
                second_genome=sec_g,
                second_frac=sec_frac,
                is_hq=is_hq,
                is_q70=is_q70,
                is_mq=is_mq,
            )
            per_bin.append(be)
            genome_bins.setdefault(dom_g, []).append(be)
            total_binned_bp += bp
            total_correct_bp += dom_bp
            weighted_comp_num += compl * bp

        hq_bins = [b for b in per_bin if b.is_hq]
        q70_bins = [b for b in per_bin if b.is_q70]
        mq_bins = [b for b in per_bin if b.is_mq]

        unique_hq = len({b.genome for b in hq_bins})
        unique_q70 = len({b.genome for b in q70_bins})
        unique_mq = len({b.genome for b in mq_bins})

        denom_bp = (
            sum(self.genome_len[g] for g in subset_genomes if g in self.genome_len)
            if subset_genomes is not None
            else self.total_genome_bp
        )

        bp_pur = total_correct_bp / max(total_binned_bp, 1)
        bp_comp = weighted_comp_num / max(total_binned_bp, 1)
        bp_f1 = 2 * bp_pur * bp_comp / max(bp_pur + bp_comp, 1e-9)

        compls = [b.completeness for b in per_bin]
        contams = [b.contamination for b in per_bin]

        # Breakdown by novelty category
        by_cat: dict[str, dict[str, int]] = {}
        for b in per_bin:
            entry = by_cat.setdefault(b.category, {"bins": 0, "hq": 0, "mq": 0})
            entry["bins"] += 1
            if b.is_hq:
                entry["hq"] += 1
            if b.is_mq:
                entry["mq"] += 1

        return EvalSummary(
            name=name,
            n_bins=len(per_bin),
            hq_90_5=len(hq_bins),
            q_70_10=len(q70_bins),
            mq_50_10=len(mq_bins),
            unique_genomes_hq=unique_hq,
            unique_genomes_q70=unique_q70,
            unique_genomes_mq=unique_mq,
            binned_bp_frac=total_binned_bp / max(denom_bp, 1),
            correct_bp_frac=total_correct_bp / max(denom_bp, 1),
            bp_weighted_purity=bp_pur,
            bp_weighted_completeness=bp_comp,
            bp_f1=bp_f1,
            median_completeness=float(np.median(compls)) if compls else 0.0,
            median_contamination=float(np.median(contams)) if contams else 0.0,
            mean_completeness=float(np.mean(compls)) if compls else 0.0,
            mean_contamination=float(np.mean(contams)) if contams else 0.0,
            n_contam_gt5=sum(1 for b in per_bin if b.contamination > 0.05),
            n_contam_gt10=sum(1 for b in per_bin if b.contamination > 0.10),
            n_split_genomes=sum(1 for bs in genome_bins.values() if len(bs) >= 2),
            by_category=by_cat,
            per_bin=per_bin,
        )

    def load_cami_binning(self, path: Path) -> dict[str, str]:
        """Load CAMI .binning or standard 2-col TSV -> {contig: bin_id}."""
        c2b: dict[str, str] = {}
        with open(path) as f:
            for line in f:
                if not line.strip() or line.startswith("@") or line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    c2b[parts[0]] = parts[1]
        return c2b

    def compare_before_after(
        self,
        before_map: dict[str, str],
        after_map: dict[str, str],
        label_before: str = "before",
        label_after: str = "after",
        min_bp: int = 200000,
        subset_genomes: Optional[set[str]] = None,
    ) -> dict:
        """Detailed genome-level before/after transition report."""
        eb = self.evaluate_mapping(before_map, label_before, min_bp=min_bp, subset_genomes=subset_genomes)
        ea = self.evaluate_mapping(after_map, label_after, min_bp=min_bp, subset_genomes=subset_genomes)

        best_before: dict[str, BinEval] = {}
        for b in eb.per_bin:
            prev = best_before.get(b.genome)
            if prev is None or (b.is_hq, b.completeness - 5 * b.contamination) > (prev.is_hq, prev.completeness - 5 * prev.contamination):
                best_before[b.genome] = b

        best_after: dict[str, BinEval] = {}
        for b in ea.per_bin:
            prev = best_after.get(b.genome)
            if prev is None or (b.is_hq, b.completeness - 5 * b.contamination) > (prev.is_hq, prev.completeness - 5 * prev.contamination):
                best_after[b.genome] = b

        all_g = sorted(set(best_before) | set(best_after))
        gained_hq = []
        lost_hq = []
        gained_mq = []
        lost_mq = []
        improved = []
        regressed = []

        for g in all_g:
            bb = best_before.get(g)
            ba = best_after.get(g)
            b_hq = bb.is_hq if bb else False
            a_hq = ba.is_hq if ba else False
            b_mq = bb.is_mq if bb else False
            a_mq = ba.is_mq if ba else False
            b_score = (bb.completeness - 5 * bb.contamination) if bb else 0.0
            a_score = (ba.completeness - 5 * ba.contamination) if ba else 0.0

            rec = {
                "genome": g,
                "category": self.genome_cat.get(g, "unknown"),
                "before_compl": round(bb.completeness, 4) if bb else 0.0,
                "before_contam": round(bb.contamination, 4) if bb else 0.0,
                "after_compl": round(ba.completeness, 4) if ba else 0.0,
                "after_contam": round(ba.contamination, 4) if ba else 0.0,
                "delta_q5": round(a_score - b_score, 4),
            }
            if a_hq and not b_hq:
                gained_hq.append(rec)
            elif b_hq and not a_hq:
                lost_hq.append(rec)
            if a_mq and not b_mq:
                gained_mq.append(rec)
            elif b_mq and not a_mq:
                lost_mq.append(rec)
            if a_score - b_score > 0.02:
                improved.append(rec)
            elif a_score - b_score < -0.02:
                regressed.append(rec)

        return {
            "before": eb.to_dict(),
            "after": ea.to_dict(),
            "delta": {
                "hq_90_5": ea.hq_90_5 - eb.hq_90_5,
                "unique_genomes_hq": ea.unique_genomes_hq - eb.unique_genomes_hq,
                "q_70_10": ea.q_70_10 - eb.q_70_10,
                "mq_50_10": ea.mq_50_10 - eb.mq_50_10,
                "unique_genomes_mq": ea.unique_genomes_mq - eb.unique_genomes_mq,
                "bp_f1": round(ea.bp_f1 - eb.bp_f1, 4),
                "n_contam_gt5": ea.n_contam_gt5 - eb.n_contam_gt5,
                "n_contam_gt10": ea.n_contam_gt10 - eb.n_contam_gt10,
                "n_split_genomes": ea.n_split_genomes - eb.n_split_genomes,
            },
            "gained_hq": sorted(gained_hq, key=lambda x: -x["delta_q5"]),
            "lost_hq": sorted(lost_hq, key=lambda x: x["delta_q5"]),
            "gained_mq": len(gained_mq),
            "lost_mq": len(lost_mq),
            "n_improved_q5": len(improved),
            "n_regressed_q5": len(regressed),
            "top_regressions": sorted(regressed, key=lambda x: x["delta_q5"])[:15],
        }
