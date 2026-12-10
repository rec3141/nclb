#!/usr/bin/env python3
"""Render fastsne 2D assembly plots colored by every individual raw binner, LLM-refined binner,
and ground-truth genomes for CAMI II Marine and CAMI III Human Gut Toy.

Uses fastsne/render.py's exact density-shaded log-alpha + golden-ratio vivid HSV algorithm:
  - Bins >= 200 kb: vivid golden-ratio hues (every eligible bin colored)
  - Bins <  200 kb: medium grey (0.42) so tiny single-contig fragments do not wash out real MAGs
  - Unbinned contigs: dark grey (0.22)
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CAMI2_BINNER_DIR = Path(
    "/data/scratch/metapanclust_data/cami2_marine/eval_repo/binning/genome_binning/"
    "marine_dataset/data/short_read_pooled_gold_standard_assembly"
)
CAMI2_RAW = {
    "concoct": ("CONCOCT (raw)", CAMI2_BINNER_DIR / "concoct1.1.0_marine.binning"),
    "metabat2": ("MetaBAT 2 (raw)", CAMI2_BINNER_DIR / "sleepy_ptolemy_4x.binning"),
    "maxbin2": ("MaxBin 2 (raw)", CAMI2_BINNER_DIR / "elated_bardeen_0.binning"),
    "binny": ("Binny (raw)", Path("/data/scratch/metapanclust_data/cami2_marine/binny_contig2bin.tsv")),
    "metabinner": ("MetaBinner (raw)", CAMI2_BINNER_DIR / "furious_ardinghelli_12.binning"),
    "vamb": ("VAMB (raw)", CAMI2_BINNER_DIR / "vamb_fa045c0_marine_l2000.binning"),
    "ultrabinner": ("UltraBinner (raw)", CAMI2_BINNER_DIR / "pensive_sinoussi_0.binning"),
    "metawrap": ("MetaWRAP (raw)", CAMI2_BINNER_DIR / "furious_pare_0.binning"),
}

CAMI2_LLM = {
    "full_concoct_sonnet": ("CONCOCT + Sonnet 5.5", Path("/data/scratch/nclb_runs/full_concoct_sonnet/refined_contig2bin.tsv")),
    "full_concoct_haiku": ("CONCOCT + Haiku 5.5", Path("/data/scratch/nclb_runs/full_concoct_haiku/refined_contig2bin.tsv")),
    "full_metabat2_sonnet": ("MetaBAT 2 + Sonnet 5.5", Path("/data/scratch/nclb_runs/full_metabat2_sonnet/refined_contig2bin.tsv")),
    "full_maxbin2_sonnet": ("MaxBin 2 + Sonnet 5.5", Path("/data/scratch/nclb_runs/full_maxbin2_sonnet/refined_contig2bin.tsv")),
    "full_binny_haiku": ("Binny + Haiku 5.5", Path("/data/scratch/nclb_runs/full_binny_haiku/refined_contig2bin.tsv")),
    "full_metabinner_haiku": ("MetaBinner + Haiku 5.5", Path("/data/scratch/nclb_runs/full_metabinner_haiku/refined_contig2bin.tsv")),
    "full_vamb_haiku": ("VAMB + Haiku 5.5", Path("/data/scratch/nclb_runs/full_vamb_haiku/refined_contig2bin.tsv")),
    "full_vamb_sonnet": ("VAMB + Sonnet 5.5", Path("/data/scratch/nclb_runs/full_vamb_sonnet/refined_contig2bin.tsv")),
    "full_vamb_opus": ("VAMB + Opus 5.5", Path("/data/scratch/nclb_runs/full_vamb_opus/refined_contig2bin.tsv")),
    "full_ultrabinner_sonnet": ("UltraBinner + Sonnet 5.5", Path("/data/scratch/nclb_runs/full_ultrabinner_sonnet/refined_contig2bin.tsv")),
    "full_ensemble_concoct_final": ("LLM Ensemble (CONCOCT + 6)", Path("/data/scratch/nclb_runs/full_ensemble_concoct_final/refined_contig2bin.tsv")),
}

CAMI3_BINNER_DIR = Path("/data/scratch/nclb_cami3_short/binners")
CAMI3_RAW = {
    "maxbin": ("MaxBin 2 (raw)", CAMI3_BINNER_DIR / "maxbin_bins.tsv"),
    "lorbin": ("LorBin (raw)", CAMI3_BINNER_DIR / "lorbin_bins.tsv"),
    "vamb": ("VAMB (raw)", CAMI3_BINNER_DIR / "vamb_bins.tsv"),
    "dastool": ("DAS Tool (raw)", CAMI3_BINNER_DIR / "dastool_bins.tsv"),
    "semibin": ("SemiBin2 (raw)", CAMI3_BINNER_DIR / "semibin_bins.tsv"),
    "metabat": ("MetaBAT 2 (raw)", CAMI3_BINNER_DIR / "metabat_bins.tsv"),
    "binette": ("Binette (raw)", CAMI3_BINNER_DIR / "binette_bins.tsv"),
}

CAMI3_LLM = {
    "cami3_maxbin_haiku": ("MaxBin 2 + Haiku 5.5", Path("/data/scratch/nclb_cami3_runs/cami3_maxbin_haiku/refined_contig2bin.tsv")),
    "cami3_vamb_notax_tiered": ("VAMB + NCLB (no taxonomy)", Path("/data/scratch/nclb_cami3_runs/cami3_vamb_notax_tiered/refined_contig2bin.tsv")),
    "cami3_vamb_tiered": ("VAMB + NCLB (+Kraken 2)", Path("/data/scratch/nclb_cami3_runs/cami3_vamb_tiered/refined_contig2bin.tsv")),
    "cami3_binette_tiered": ("Binette + NCLB", Path("/data/scratch/nclb_cami3_runs/cami3_binette_tiered/refined_contig2bin.tsv")),
    "cami3_ensemble_binette_tiered": ("Binette Ensemble + NCLB", Path("/data/scratch/nclb_cami3_runs/cami3_ensemble_binette_tiered/refined_contig2bin.tsv")),
    "cami3_ensemble_vamb_pure5_p234": ("Pure 5-Binner LLM Ensemble", Path("/data/scratch/nclb_cami3_runs/cami3_ensemble_vamb_pure5_p234/refined_contig2bin.tsv")),
}


def load_binning_map(path: Path) -> dict[str, str]:
    """Load CAMI .binning (@@SEQUENCEID\tBINID...) or 2-col contig\tbin TSV."""
    mapping: dict[str, str] = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("@") or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                continue
            if parts[0].lower() in ("contig", "contig_id", "sequenceid", "id"):
                continue
            mapping[parts[0]] = parts[1]
    return mapping


def load_cami2_truth() -> dict[str, str]:
    """Load CAMI II microbial ground-truth genome per contig (excluding plasmids/viruses)."""
    base = Path("/data/scratch/metapanclust_data/cami2_marine")
    meta = {}
    with open(base / "simulation_short_read/metadata.tsv") as f:
        next(f)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                meta[parts[0]] = parts[2]
    mapping: dict[str, str] = {}
    with open(base / "eval_repo/binning/genome_binning/marine_dataset/data/ground_truth/gsa_pooled_mapping_short.binning") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("@") or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) >= 2:
                g = parts[1]
                if meta.get(g, "unknown") not in ("plasmid", "virus", "unknown"):
                    mapping[parts[0]] = g
    return mapping


def load_cami3_truth() -> dict[str, str]:
    """Load CAMI III microbial ground-truth genome per contig (excluding human host 9606 / hASV)."""
    mapping: dict[str, str] = {}
    with gzip.open("/data/scratch/nclb_cami3_short/truth/gsa_pooled_mapping.tsv.gz", "rt") as f:
        hdr = next(f)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            cid, gid, taxid = parts[0], parts[1], parts[2]
            if taxid == "9606" or gid.startswith("hASV") or gid.startswith("human"):
                continue
            mapping[cid] = gid
    return mapping


class EmbeddingCanvas:
    """Precomputed pixel grid and density alpha from fastsne coordinates."""

    def __init__(self, tsne_tsv: Path, npz_path: Path, px: int = 1200):
        e = pd.read_csv(tsne_tsv, sep="\t", dtype={"id": str}, engine="c")
        z = np.load(npz_path, allow_pickle=True)
        len_map = dict(zip((str(s) for s in z["names"]), z["lengths"].astype(np.int64)))
        self.ids = e["id"].tolist()
        self.lengths = np.array([len_map.get(cid, 0) for cid in self.ids], dtype=np.int64)
        x = e["x"].to_numpy(dtype=np.float64)
        y = e["y"].to_numpy(dtype=np.float64)
        lo = np.percentile(np.c_[x, y], 0.05, axis=0)
        hi = np.percentile(np.c_[x, y], 99.95, axis=0)
        span = (hi - lo).max() * 1.04
        c = (hi + lo) / 2.0
        x0, y0 = c - span / 2.0
        self.px = px
        ix = np.clip(((x - x0) / span * px).astype(int), 0, px - 1)
        iy = np.clip(((y - y0) / span * px).astype(int), 0, px - 1)
        self.lin = (px - 1 - iy) * px + ix
        cnt = np.bincount(self.lin, minlength=px * px).astype(np.float64)
        alpha = np.log1p(cnt) / np.log1p(np.percentile(cnt[cnt > 0], 99.5))
        alpha = np.clip(alpha, 0.0, 1.0) ** 0.6
        alpha[cnt > 0] = np.maximum(alpha[cnt > 0], 0.25)
        self.alpha = alpha
        self.bg = np.array([0.06, 0.07, 0.11], dtype=np.float64)

    def render_rgb(self, contig_to_bin: dict[str, str], min_bp: int = 200_000) -> np.ndarray:
        """Return (px, px, 3) float RGB image using fastsne/render.py palette & compositing."""
        px = self.px
        # Compute total bp per bin across indexed contigs
        bin_bp: dict[str, int] = {}
        assigned = []
        for cid, L in zip(self.ids, self.lengths):
            b = contig_to_bin.get(cid)
            assigned.append(b)
            if b is not None:
                bin_bp[b] = bin_bp.get(b, 0) + int(L)

        # Eligible bins sorted by total bp descending for consistent golden-ratio hue spacing
        elig = [b for b, bp in sorted(bin_bp.items(), key=lambda kv: -kv[1]) if bp >= min_bp]
        k = np.arange(len(elig), dtype=np.float64)
        hsv = np.c_[(0.08 + k * 0.618034) % 1.0, 1.0 - 0.12 * (k % 2), 1.0 - 0.14 * ((k // 2) % 3)]
        pal = mcolors.hsv_to_rgb(hsv).reshape(-1, 3) if len(elig) else np.zeros((0, 3))
        rank = {b: i for i, b in enumerate(elig)}

        code = np.fromiter((rank.get(b, -1) if b is not None else -2 for b in assigned), dtype=np.int32, count=len(assigned))
        known = code >= 0
        small = code == -1

        rgb = np.zeros((px * px, 3), dtype=np.float64)
        nk = np.bincount(self.lin[known], minlength=px * px)
        if np.any(known):
            for ch in range(3):
                rgb[:, ch] = np.bincount(self.lin[known], weights=pal[code[known], ch], minlength=px * px)
            rgb /= np.maximum(nk, 1)[:, None]
        ns = np.bincount(self.lin[small], minlength=px * px)
        empty_k = nk == 0
        rgb[empty_k] = np.where((ns[empty_k] > 0)[:, None], 0.44, 0.22)

        img = self.bg[None, :] * (1.0 - self.alpha[:, None]) + rgb * self.alpha[:, None]
        return np.clip(img.reshape(px, px, 3), 0.0, 1.0)

    def save_single(self, img: np.ndarray, out_path: Path, title: str, subtitle: str = "") -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        px = self.px
        fig = plt.figure(figsize=(px / 100.0, px / 100.0), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img, interpolation="nearest")
        ax.axis("off")
        ax.text(
            0.018, 0.982, title,
            color="#f4f7fa", fontsize=17, fontweight="bold", va="top", ha="left",
            transform=ax.transAxes,
            bbox=dict(facecolor="#0f121c", alpha=0.72, edgecolor="none", pad=3.5),
        )
        if subtitle:
            ax.text(
                0.018, 0.938, subtitle,
                color="#b8c9d4", fontsize=12.5, va="top", ha="left",
                transform=ax.transAxes,
                bbox=dict(facecolor="#0f121c", alpha=0.68, edgecolor="none", pad=2.5),
            )
        fig.savefig(out_path, facecolor=self.bg, dpi=100)
        plt.close(fig)


def save_grid(panels: list[tuple[np.ndarray, str, str]], out_path: Path, ncols: int, suptitle: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.8, nrows * 3.9 + 0.55), dpi=180)
    fig.patch.set_facecolor("#0f121c")
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, (img, title, sub) in zip(axes_flat, panels):
        ax.imshow(img, interpolation="nearest")
        ax.axis("off")
        short_sub = sub.rsplit(" · ", 1)[0] if sub.endswith(" bins") else sub
        ax.set_title(f"{title}\n{short_sub}" if short_sub else title, color="#eef3f7", fontsize=8.3, pad=4, fontweight="bold")
    for ax in axes_flat[len(panels):]:
        ax.set_facecolor("#0f121c")
        ax.axis("off")
    fig.suptitle(suptitle, color="#ffffff", fontsize=13.0, fontweight="bold", y=0.992)
    plt.subplots_adjust(left=0.015, right=0.985, bottom=0.012, top=0.945, wspace=0.06, hspace=0.15)
    fig.savefig(out_path, facecolor="#0f121c", dpi=180)
    plt.close(fig)
    print(f"[OK] Grid saved: {out_path}")


def fmt_sub(ev: dict | None) -> str:
    if not ev:
        return ""
    return (
        f"HQ {ev['unique_genomes_hq']} · MQ {ev['unique_genomes_mq']} · "
        f"pur {100*ev['bp_weighted_purity']:.1f}% · F1 {100*ev['bp_f1']:.1f}% · {ev['n_bins']} bins"
    )


def render_cami2(out_root: Path, report_img_dir: Path | None, docs_dir: Path | None) -> None:
    print("[CAMI II] Loading fastsne embedding & benchmark summary...")
    canvas = EmbeddingCanvas(
        Path("/data/scratch/nclb_fastsne/cami2_marine_tsne.tsv"),
        Path("/data/scratch/nclb_cami2_cache/tnf_1kb.npz"),
        px=1000,
    )
    summary = json.loads(Path("/data/scratch/nclb_runs/benchmark_summary.json").read_text())["runs"]
    raw_ev_map = {
        "concoct": summary["full_concoct_sonnet"]["eval"]["before"],
        "metabat2": summary["full_metabat2_sonnet"]["eval"]["before"],
        "maxbin2": summary["full_maxbin2_sonnet"]["eval"]["before"],
        "binny": summary["full_binny_haiku"]["eval"]["before"],
        "metabinner": summary["full_metabinner_haiku"]["eval"]["before"],
        "vamb": summary["full_vamb_opus"]["eval"]["before"],
        "ultrabinner": summary["full_ultrabinner_sonnet"]["eval"]["before"],
    }

    c2_dir = out_root / "cami2"
    c2_dir.mkdir(parents=True, exist_ok=True)
    imgs: dict[str, tuple[np.ndarray, str, str]] = {}

    # 1. Ground truth
    gt_map = load_cami2_truth()
    gt_img = canvas.render_rgb(gt_map, min_bp=0)
    gt_sub = "Microbial reference genomes (350,238 contigs ≥1 kb)"
    canvas.save_single(gt_img, c2_dir / "00_ground_truth.png", "CAMI II Marine · Ground Truth", gt_sub)
    imgs["truth"] = (gt_img, "Ground Truth", "Microbial genomes (2.08 Gb ≥1 kb)")

    # 2. All raw binners individually
    for idx, (key, (label, path)) in enumerate(CAMI2_RAW.items(), 1):
        if not path.exists():
            continue
        m = load_binning_map(path)
        img = canvas.render_rgb(m, min_bp=200_000)
        sub = fmt_sub(raw_ev_map.get(key)) or f"{len(set(m.values()))} raw bins"
        canvas.save_single(img, c2_dir / f"{idx:02d}_raw_{key}.png", f"CAMI II · {label}", sub)
        imgs[f"raw_{key}"] = (img, label, sub)

    # 3. All LLM-refined binners individually
    for idx, (rkey, (label, path)) in enumerate(CAMI2_LLM.items(), 1):
        if not path.exists():
            continue
        m = load_binning_map(path)
        img = canvas.render_rgb(m, min_bp=200_000)
        ev = summary.get(rkey, {}).get("eval", {}).get("after")
        sub = fmt_sub(ev)
        canvas.save_single(img, c2_dir / f"{10+idx:02d}_llm_{rkey}.png", f"CAMI II · {label}", sub)
        imgs[f"llm_{rkey}"] = (img, label, sub)

    # 4. Paired overview grid (4 cols x 4 rows = 16 panels: Truth + 7 raw + 7 best single LLM + Ensemble)
    grid_order = [
        "truth", "raw_concoct", "llm_full_concoct_sonnet", "llm_full_ensemble_concoct_final",
        "raw_metabat2", "llm_full_metabat2_sonnet", "raw_maxbin2", "llm_full_maxbin2_sonnet",
        "raw_binny", "llm_full_binny_haiku", "raw_metabinner", "llm_full_metabinner_haiku",
        "raw_vamb", "llm_full_vamb_opus", "raw_ultrabinner", "llm_full_ultrabinner_sonnet",
    ]
    panels = [imgs[k] for k in grid_order if k in imgs]
    save_grid(
        panels,
        out_root / "cami2_fastsne_grid.png",
        ncols=4,
        suptitle="CAMI II Marine (350,238 contigs ≥1 kb) · fastsne TNF Embedding Colored by Raw & LLM-Refined Binners (bins ≥200 kb)",
    )
    if docs_dir is not None:
        save_grid(
            panels,
            docs_dir / "cami2_fastsne_grid.png",
            ncols=4,
            suptitle="CAMI II Marine (350,238 contigs ≥1 kb) · fastsne TNF Embedding Colored by Raw & LLM-Refined Binners (bins ≥200 kb)",
        )
    if report_img_dir is not None:
        rdir = report_img_dir / "cami2"
        rdir.mkdir(parents=True, exist_ok=True)
        # Save clean compact 720x720 PNGs for the interactive report explorer
        report_canvas = EmbeddingCanvas(
            Path("/data/scratch/nclb_fastsne/cami2_marine_tsne.tsv"),
            Path("/data/scratch/nclb_cami2_cache/tnf_1kb.npz"),
            px=640,
        )
        from PIL import Image
        for key_name, path_or_truth in [
            ("truth", None),
            *[(f"raw_{k}", p) for k, (_, p) in CAMI2_RAW.items() if p.exists()],
            *[(f"llm_{k}", p) for k, (_, p) in CAMI2_LLM.items() if p.exists()],
        ]:
            m = gt_map if path_or_truth is None else load_binning_map(path_or_truth)
            im = report_canvas.render_rgb(m, min_bp=0 if path_or_truth is None else 200_000)
            Image.fromarray((im * 255).astype(np.uint8)).save(rdir / f"{key_name}.webp", "WEBP", quality=84, method=6)
    print(f"[CAMI II] Rendered {len(imgs)} individual fastsne plots to {c2_dir}")


def render_cami3(out_root: Path, report_img_dir: Path | None, docs_dir: Path | None) -> None:
    print("[CAMI III] Loading fastsne embedding & evaluations...")
    canvas = EmbeddingCanvas(
        Path("/data/scratch/nclb_fastsne/cami3_gut_tsne.tsv"),
        Path("/data/scratch/nclb_cami3_short_cache/tnf_1kb.npz"),
        px=1000,
    )
    raw_base = json.loads(Path("/data/scratch/nclb_cami3_runs/raw_baselines.json").read_text())["raw_binners"]

    c3_dir = out_root / "cami3"
    c3_dir.mkdir(parents=True, exist_ok=True)
    imgs: dict[str, tuple[np.ndarray, str, str]] = {}

    # 1. Ground truth
    gt_map = load_cami3_truth()
    gt_img = canvas.render_rgb(gt_map, min_bp=0)
    gt_sub = "Microbial genomes (240,001 contigs ≥1 kb; host grey)"
    canvas.save_single(gt_img, c3_dir / "00_ground_truth.png", "CAMI III Human Gut · Ground Truth", gt_sub)
    imgs["truth"] = (gt_img, "Ground Truth", "Microbial genomes (host grey)")

    # 2. All 7 raw binners individually
    for idx, (key, (label, path)) in enumerate(CAMI3_RAW.items(), 1):
        if not path.exists():
            continue
        m = load_binning_map(path)
        img = canvas.render_rgb(m, min_bp=200_000)
        sub = fmt_sub(raw_base.get(key))
        canvas.save_single(img, c3_dir / f"{idx:02d}_raw_{key}.png", f"CAMI III · {label}", sub)
        imgs[f"raw_{key}"] = (img, label, sub)

    # 3. All LLM-refined binners individually
    for idx, (rkey, (label, path)) in enumerate(CAMI3_LLM.items(), 1):
        if not path.exists():
            continue
        m = load_binning_map(path)
        img = canvas.render_rgb(m, min_bp=200_000)
        ev_path = path.parent / "cami3_eval.json"
        ev = json.loads(ev_path.read_text())["after"] if ev_path.exists() else None
        sub = fmt_sub(ev)
        canvas.save_single(img, c3_dir / f"{10+idx:02d}_llm_{rkey}.png", f"CAMI III · {label}", sub)
        imgs[f"llm_{rkey}"] = (img, label, sub)

    # 4. Overview grid (4 cols x 4 rows = 14 panels: Truth + 7 raw + 6 LLM)
    grid_order = [
        "truth", "raw_binette", "raw_dastool", "llm_cami3_ensemble_vamb_pure5_p234",
        "raw_vamb", "llm_cami3_vamb_notax_tiered", "llm_cami3_vamb_tiered", "llm_cami3_binette_tiered",
        "raw_maxbin", "llm_cami3_maxbin_haiku", "raw_metabat", "raw_semibin",
        "raw_lorbin", "llm_cami3_ensemble_binette_tiered",
    ]
    panels = [imgs[k] for k in grid_order if k in imgs]
    save_grid(
        panels,
        out_root / "cami3_fastsne_grid.png",
        ncols=4,
        suptitle="CAMI III Human Gut Toy (240,001 contigs ≥1 kb) · fastsne TNF Embedding Colored by Raw & LLM-Refined Binners (bins ≥200 kb)",
    )
    if docs_dir is not None:
        save_grid(
            panels,
            docs_dir / "cami3_fastsne_grid.png",
            ncols=4,
            suptitle="CAMI III Human Gut Toy (240,001 contigs ≥1 kb) · fastsne TNF Embedding Colored by Raw & LLM-Refined Binners (bins ≥200 kb)",
        )
    if report_img_dir is not None:
        rdir = report_img_dir / "cami3"
        rdir.mkdir(parents=True, exist_ok=True)
        report_canvas = EmbeddingCanvas(
            Path("/data/scratch/nclb_fastsne/cami3_gut_tsne.tsv"),
            Path("/data/scratch/nclb_cami3_short_cache/tnf_1kb.npz"),
            px=640,
        )
        from PIL import Image
        for key_name, path_or_truth in [
            ("truth", None),
            *[(f"raw_{k}", p) for k, (_, p) in CAMI3_RAW.items() if p.exists()],
            *[(f"llm_{k}", p) for k, (_, p) in CAMI3_LLM.items() if p.exists()],
        ]:
            m = gt_map if path_or_truth is None else load_binning_map(path_or_truth)
            im = report_canvas.render_rgb(m, min_bp=0 if path_or_truth is None else 200_000)
            Image.fromarray((im * 255).astype(np.uint8)).save(rdir / f"{key_name}.webp", "WEBP", quality=84, method=6)
    print(f"[CAMI III] Rendered {len(imgs)} individual fastsne plots to {c3_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cami2", "cami3", "all"], default="all")
    ap.add_argument("--outdir", type=Path, default=Path("/data/scratch/nclb_fastsne/plots"))
    ap.add_argument("--report-img-dir", type=Path, default=Path("/data/dev/cryomics.org/site/reports/llm-mag-refinement/img/fastsne"))
    ap.add_argument("--docs-dir", type=Path, default=Path("/data/dev/nclb/docs"))
    args = ap.parse_args()
    if args.dataset in ("cami2", "all"):
        render_cami2(args.outdir, args.report_img_dir, args.docs_dir)
    if args.dataset in ("cami3", "all"):
        render_cami3(args.outdir, args.report_img_dir, args.docs_dir)


if __name__ == "__main__":
    main()
