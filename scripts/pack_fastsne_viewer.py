#!/usr/bin/env python3
"""Pack CAMI II Marine and CAMI III Human Gut fastsne embeddings + all raw & LLM binner
colour layers into native fastsne FSV2 bundles using /data/dev/fastsne/tools/pack_viewer.py.

Produces:
  1. Full 100%-contig (>=1 kb) FSV2 bundles + viewer.html in /data/scratch/nclb_fastsne/viewer/
  2. Compact web-report FSV2 bundles (under Cryomics Lab's 3 MB/file & 8 MB/folder limits)
     + viewer.html in /data/dev/cryomics.org/site/reports/llm-mag-refinement/fastsne/
"""

from __future__ import annotations

import gzip
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FASTSNE_DIR = Path("/data/dev/fastsne")
PACK_SCRIPT = FASTSNE_DIR / "tools/pack_viewer.py"
VIEWER_HTML = FASTSNE_DIR / "viewer.html"

CAMI2_BINNER_DIR = Path(
    "/data/scratch/metapanclust_data/cami2_marine/eval_repo/binning/genome_binning/"
    "marine_dataset/data/short_read_pooled_gold_standard_assembly"
)

CAMI2_LAYERS = [
    ("CONCOCT (raw)", CAMI2_BINNER_DIR / "concoct1.1.0_marine.binning"),
    ("CONCOCT + Sonnet 5.5", Path("/data/scratch/nclb_runs/full_concoct_sonnet/refined_contig2bin.tsv")),
    ("CONCOCT + Haiku 5.5", Path("/data/scratch/nclb_runs/full_concoct_haiku/refined_contig2bin.tsv")),
    ("LLM Ensemble (CONCOCT+6)", Path("/data/scratch/nclb_runs/full_ensemble_concoct_final/refined_contig2bin.tsv")),
    ("MetaBAT 2 (raw)", CAMI2_BINNER_DIR / "sleepy_ptolemy_4x.binning"),
    ("MetaBAT 2 + Sonnet 5.5", Path("/data/scratch/nclb_runs/full_metabat2_sonnet/refined_contig2bin.tsv")),
    ("MaxBin 2 (raw)", CAMI2_BINNER_DIR / "elated_bardeen_0.binning"),
    ("MaxBin 2 + Sonnet 5.5", Path("/data/scratch/nclb_runs/full_maxbin2_sonnet/refined_contig2bin.tsv")),
    ("Binny (raw)", Path("/data/scratch/metapanclust_data/cami2_marine/binny_contig2bin.tsv")),
    ("Binny + Haiku 5.5", Path("/data/scratch/nclb_runs/full_binny_haiku/refined_contig2bin.tsv")),
    ("MetaBinner (raw)", CAMI2_BINNER_DIR / "furious_ardinghelli_12.binning"),
    ("MetaBinner + Haiku 5.5", Path("/data/scratch/nclb_runs/full_metabinner_haiku/refined_contig2bin.tsv")),
    ("VAMB (raw)", CAMI2_BINNER_DIR / "vamb_fa045c0_marine_l2000.binning"),
    ("VAMB + Haiku 5.5", Path("/data/scratch/nclb_runs/full_vamb_haiku/refined_contig2bin.tsv")),
    ("VAMB + Sonnet 5.5", Path("/data/scratch/nclb_runs/full_vamb_sonnet/refined_contig2bin.tsv")),
    ("VAMB + Opus 5.5", Path("/data/scratch/nclb_runs/full_vamb_opus/refined_contig2bin.tsv")),
    ("UltraBinner (raw)", CAMI2_BINNER_DIR / "pensive_sinoussi_0.binning"),
    ("UltraBinner + Sonnet 5.5", Path("/data/scratch/nclb_runs/full_ultrabinner_sonnet/refined_contig2bin.tsv")),
    ("MetaWRAP (raw)", CAMI2_BINNER_DIR / "furious_pare_0.binning"),
]

CAMI3_BINNER_DIR = Path("/data/scratch/nclb_cami3_short/binners")
CAMI3_LAYERS = [
    ("Pure 5-Binner LLM Ensemble", Path("/data/scratch/nclb_cami3_runs/cami3_ensemble_vamb_pure5_p234/refined_contig2bin.tsv")),
    ("VAMB (raw)", CAMI3_BINNER_DIR / "vamb_bins.tsv"),
    ("VAMB + NCLB (no taxonomy)", Path("/data/scratch/nclb_cami3_runs/cami3_vamb_notax_tiered/refined_contig2bin.tsv")),
    ("VAMB + NCLB (+Kraken 2)", Path("/data/scratch/nclb_cami3_runs/cami3_vamb_tiered/refined_contig2bin.tsv")),
    ("Binette (raw)", CAMI3_BINNER_DIR / "binette_bins.tsv"),
    ("Binette + NCLB", Path("/data/scratch/nclb_cami3_runs/cami3_binette_tiered/refined_contig2bin.tsv")),
    ("Binette Ensemble + NCLB", Path("/data/scratch/nclb_cami3_runs/cami3_ensemble_binette_tiered/refined_contig2bin.tsv")),
    ("DAS Tool (raw)", CAMI3_BINNER_DIR / "dastool_bins.tsv"),
    ("MetaBAT 2 (raw)", CAMI3_BINNER_DIR / "metabat_bins.tsv"),
    ("SemiBin2 (raw)", CAMI3_BINNER_DIR / "semibin_bins.tsv"),
    ("LorBin (raw)", CAMI3_BINNER_DIR / "lorbin_bins.tsv"),
    ("MaxBin 2 (raw)", CAMI3_BINNER_DIR / "maxbin_bins.tsv"),
    ("MaxBin 2 + Haiku 5.5", Path("/data/scratch/nclb_cami3_runs/cami3_maxbin_haiku/refined_contig2bin.tsv")),
]


def load_binning_map(path: Path) -> dict[str, str]:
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


TAXDUMP_DIR = Path("/data/scratch/refdbs/blast")


def load_ncbi_taxdump(taxdump_dir: Path = TAXDUMP_DIR) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    """Load NCBI nodes.dmp, names.dmp, and merged.dmp for exact truth taxid lineage lookup."""
    parent: dict[str, str] = {}
    rank: dict[str, str] = {}
    name: dict[str, str] = {}
    merged: dict[str, str] = {}
    with open(taxdump_dir / "nodes.dmp") as f:
        for line in f:
            p = [x.strip() for x in line.split("|")]
            parent[p[0]] = p[1]
            rank[p[0]] = "domain" if p[2] == "superkingdom" else p[2]
    with open(taxdump_dir / "names.dmp") as f:
        for line in f:
            p = [x.strip() for x in line.split("|")]
            if p[3] == "scientific name":
                name[p[0]] = p[1]
    mp = taxdump_dir / "merged.dmp"
    if mp.exists():
        with open(mp) as f:
            for line in f:
                p = [x.strip() for x in line.split("|")]
                merged[p[0]] = p[1]
    return parent, rank, name, merged


def resolve_taxids(
    contig_taxid: dict[str, str],
    taxdump: tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]],
    ranks: list[str],
) -> dict[str, dict[str, str]]:
    """Resolve {contig_id: taxid} to {rank: {contig_id: scientific_name}} via NCBI taxdump."""
    parent, rank, name, merged = taxdump
    rank_set = set(ranks)
    tid_cache: dict[str, dict[str, str]] = {}
    for tid in set(contig_taxid.values()):
        cur = merged.get(tid, tid)
        lin: dict[str, str] = {}
        seen: set[str] = set()
        while cur and cur not in seen and cur in parent:
            seen.add(cur)
            r = rank.get(cur, "")
            if r in rank_set and r not in lin:
                lin[r] = name.get(cur, "")
            nxt = parent[cur]
            if nxt == cur:
                break
            cur = nxt
        tid_cache[tid] = lin
    out: dict[str, dict[str, str]] = {}
    for r in ranks:
        rmap = {cid: tid_cache[tid][r] for cid, tid in contig_taxid.items() if r in tid_cache.get(tid, {}) and tid_cache[tid][r]}
        if rmap:
            out[r] = rmap
    return out


def load_cami2_truth() -> tuple[dict[str, str], dict[str, str]]:
    base = Path("/data/scratch/metapanclust_data/cami2_marine")
    meta = {}
    with open(base / "simulation_short_read/metadata.tsv") as f:
        next(f)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                meta[parts[0]] = parts[2]
    mapping: dict[str, str] = {}
    taxids: dict[str, str] = {}
    with open(base / "eval_repo/binning/genome_binning/marine_dataset/data/ground_truth/gsa_pooled_mapping_short.binning") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("@") or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) >= 3:
                g = parts[1]
                cat = meta.get(g, "unknown")
                mapping[parts[0]] = "(plasmid/virus)" if cat in ("plasmid", "virus", "unknown") else g
                taxids[parts[0]] = parts[2]
    return mapping, taxids


def load_cami3_truth() -> tuple[dict[str, str], dict[str, str]]:
    mapping: dict[str, str] = {}
    taxids: dict[str, str] = {}
    with gzip.open("/data/scratch/nclb_cami3_short/truth/gsa_pooled_mapping.tsv.gz", "rt") as f:
        for line in f:
            if line.startswith("@") or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            cid, gid, taxid = parts[0], parts[1], parts[2]
            if taxid == "9606" or gid.startswith("hASV") or gid.startswith("human"):
                mapping[cid] = "(human host)"
            else:
                mapping[cid] = gid
            taxids[cid] = taxid
    return mapping, taxids


def filter_bin_map(ids: list[str], lengths: np.ndarray, mapping: dict[str, str], min_bp: int = 200_000) -> list[str]:
    """Keep eligible bins >= min_bp with their bin ID; mark < min_bp as '(<200 kb)' (grey in viewer.html)."""
    bin_bp: dict[str, int] = {}
    for cid, L in zip(ids, lengths):
        b = mapping.get(cid)
        if b is not None:
            bin_bp[b] = bin_bp.get(b, 0) + int(L)
    out = []
    for cid in ids:
        b = mapping.get(cid)
        if b is None:
            out.append("")
        elif bin_bp.get(b, 0) >= min_bp:
            out.append(b)
        else:
            out.append("(<200 kb)")
    return out


def load_taxonomy_ranks(tax_path: Path, ranks: list[str]) -> dict[str, dict[str, str]]:
    """Load Kraken 2 taxonomy TSV into {rank: {contig_id: taxon_name}} for non-empty ranks."""
    df = pd.read_csv(tax_path, sep="\t", dtype=str).fillna("")
    cids = df[df.columns[0]].tolist()
    out: dict[str, dict[str, str]] = {}
    for r in ranks:
        if r not in df.columns:
            continue
        vals = df[r].tolist()
        if any(vals):
            out[r] = {cid: v for cid, v in zip(cids, vals) if v}
    return out


def build_table(
    tsne_tsv: Path,
    npz_path: Path,
    truth_map: dict[str, str],
    truth_tax_maps: dict[str, dict[str, str]],
    kraken_tax_maps: dict[str, dict[str, str]],
    layer_specs: list[tuple[str, Path]],
    min_len: int = 1000,
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Assemble a single unified TSV DataFrame with x, y, gc, depth, truth, phylogeny, and every binner layer."""
    e = pd.read_csv(tsne_tsv, sep="\t", dtype={"id": str}, engine="c")
    z = np.load(npz_path, allow_pickle=True)
    names = [str(s) for s in z["names"]]
    len_map = dict(zip(names, z["lengths"].astype(np.int64)))
    gc_map = dict(zip(names, z["gc"].astype(np.float64)))
    if "depths" in z:
        d_arr = z["depths"].mean(axis=1).astype(np.float64)
    else:
        d_arr = z["pooled_depth"].astype(np.float64)
    dep_map = dict(zip(names, d_arr))

    # Full-contig length lookup for >=200kb bin eligibility (always computed over all >=1kb contigs!)
    all_ids = e["id"].tolist()
    all_lengths = np.array([len_map.get(cid, 0) for cid in all_ids], dtype=np.int64)
    keep_mask = all_lengths >= min_len

    df = pd.DataFrame({
        "id": np.array(all_ids, dtype=object)[keep_mask],
        "x": e["x"].to_numpy()[keep_mask],
        "y": e["y"].to_numpy()[keep_mask],
        "gc": np.array([gc_map.get(cid, np.nan) for cid in all_ids])[keep_mask] * 100.0,
        "depth": np.array([dep_map.get(cid, np.nan) for cid in all_ids])[keep_mask],
    })

    # Layer ordering: Ground Truth, Truth Phylogeny, Kraken 2 Phylogeny, binners/LLM binners, GC and Depth
    layer_args: list[tuple[str, str]] = []

    truth_col = np.array([truth_map.get(cid, "") for cid in all_ids], dtype=object)[keep_mask]
    df["col_truth"] = truth_col
    layer_args.append(("Ground Truth (genome)", "col_truth"))

    for rank, rmap in truth_tax_maps.items():
        cname = f"ttax_{rank}"
        df[cname] = np.array([rmap.get(cid, "") for cid in all_ids], dtype=object)[keep_mask]
        layer_args.append((f"Truth: {rank.capitalize()}", cname))

    for rank, rmap in kraken_tax_maps.items():
        cname = f"ktax_{rank}"
        df[cname] = np.array([rmap.get(cid, "") for cid in all_ids], dtype=object)[keep_mask]
        layer_args.append((f"Kraken 2: {rank.capitalize()}", cname))

    for idx, (label, path) in enumerate(layer_specs):
        if not path.exists():
            print(f"  [WARN] missing {path}, skipping {label}")
            continue
        m = load_binning_map(path)
        col_full = np.array(filter_bin_map(all_ids, all_lengths, m, min_bp=200_000), dtype=object)
        cname = f"b_{idx:02d}"
        df[cname] = col_full[keep_mask]
        layer_args.append((label, cname))

    layer_args.append(("GC (%)", "gc~num"))
    layer_args.append(("Mean depth", "depth~log"))
    return df, layer_args


def run_pack(tsv_path: Path, out_path: Path, title: str, layer_args: list[tuple[str, str]], page_size: int = 0) -> None:
    cmd = [
        sys.executable, str(PACK_SCRIPT), str(out_path),
        "--emb", f"fastsne 5-mers={tsv_path}:x,y",
        "--title", title,
    ]
    if page_size > 0:
        cmd += ["--page-size", str(page_size)]
    for label, colspec in layer_args:
        cmd += ["--layer", f"{label}={tsv_path}:{colspec}"]
    subprocess.run(cmd, check=True)


def main() -> None:
    work = Path("/data/scratch/nclb_fastsne/viewer")
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(VIEWER_HTML, work / "viewer.html")

    report_vdir = Path("/data/dev/cryomics.org/site/reports/llm-mag-refinement/fastsne")
    report_vdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(VIEWER_HTML, report_vdir / "viewer.html")

    tax_ranks = ["domain", "phylum", "class", "order", "family", "genus", "species"]
    print("[0/2] Loading NCBI taxdump from", TAXDUMP_DIR)
    taxdump = load_ncbi_taxdump(TAXDUMP_DIR)

    # 1. CAMI II Marine — FULL (all 350,238 contigs >=1 kb)
    print("[1/2] Building CAMI II Marine FULL (>=1 kb, all 350,238 contigs)...")
    c2_truth, c2_tids = load_cami2_truth()
    c2_ttax = resolve_taxids(c2_tids, taxdump, tax_ranks)
    c2_ktax = load_taxonomy_ranks(Path("/data/scratch/nclb_cami2_cache/taxonomy_1kb.tsv"), tax_ranks)
    df_c2_full, c2_layers = build_table(
        Path("/data/scratch/nclb_fastsne/cami2_marine_tsne.tsv"),
        Path("/data/scratch/nclb_cami2_cache/tnf_1kb.npz"),
        c2_truth, c2_ttax, c2_ktax, CAMI2_LAYERS, min_len=1000,
    )
    t_c2_full = work / "_cami2_full.tsv"
    df_c2_full.to_csv(t_c2_full, sep="\t", index=False)
    run_pack(t_c2_full, work / "cami2_marine.fsv", "CAMI II Marine (350,238 contigs ≥1 kb)", c2_layers)
    t_c2_full.unlink()

    # 2. CAMI III Human Gut — FULL (all 240,001 contigs >=1 kb)
    print("[2/2] Building CAMI III Human Gut FULL (>=1 kb, all 240,001 contigs)...")
    c3_truth, c3_tids = load_cami3_truth()
    c3_ttax = resolve_taxids(c3_tids, taxdump, tax_ranks)
    c3_ktax = load_taxonomy_ranks(Path("/data/scratch/nclb_cami3_short_cache/taxonomy_1kb.tsv"), tax_ranks)
    df_c3_full, c3_layers = build_table(
        Path("/data/scratch/nclb_fastsne/cami3_gut_tsne.tsv"),
        Path("/data/scratch/nclb_cami3_short_cache/tnf_1kb.npz"),
        c3_truth, c3_ttax, c3_ktax, CAMI3_LAYERS, min_len=1000,
    )
    t_c3_full = work / "_cami3_full.tsv"
    df_c3_full.to_csv(t_c3_full, sep="\t", index=False)
    run_pack(t_c3_full, work / "cami3_gut.fsv", "CAMI III Human Gut (240,001 contigs ≥1 kb)", c3_layers)
    t_c3_full.unlink()

    # 3. Copy full >=1 kb bundles into Cryomics Lab report (under 100 MB report / 50 MB file limits)
    for old in report_vdir.glob("cami*"):
        old.unlink()
    shutil.copy2(work / "cami2_marine.fsv", report_vdir / "cami2_marine.fsv")
    shutil.copy2(work / "cami3_gut.fsv", report_vdir / "cami3_gut.fsv")

    print("\n=== File sizes ===")
    for d in [work, report_vdir]:
        print(f"\n{d}:")
        tot = 0
        for p in sorted(d.glob("*")):
            sz = p.stat().st_size
            tot += sz
            print(f"  {p.name:30s} {sz/1e6:6.2f} MB")
        print(f"  TOTAL: {tot/1e6:.2f} MB")


if __name__ == "__main__":
    main()
