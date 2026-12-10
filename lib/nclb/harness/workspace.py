"""Fast, vectorized, leak-free metagenome workspace for LLM-only MAG refinement.

Supports any metagenome assembly + initial binning (+ optional depths, CheckM markers,
taxonomy, assembly graph, and additional binner votes for ensemble mode).
"""

from __future__ import annotations

import copy
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

RANKS = ("domain", "phylum", "class", "order", "family", "genus", "species")
RANK_IDX = {r: i for i, r in enumerate(RANKS)}


@dataclass
class BinMetrics:
    """Observable, leak-free quality & coherence metrics for a set of contigs."""

    n_contigs: int
    total_bp: int
    n50: int
    max_contig_bp: int

    # CheckM domain-level collocated marker metrics
    marker_domain: str
    completeness: float          # 0..100
    contamination: float         # 0..inf
    q5_score: float              # completeness - 5 * contamination
    n_unique_markers: int
    n_total_marker_hits: int
    n_duplicated_markers: int
    duplicated_markers: dict[str, int] = field(default_factory=dict)

    # Composition
    gc_mean: float = 0.0
    gc_std: float = 0.0
    gc_iqr: float = 0.0
    tnf_cos_mean: float = 0.0
    tnf_cos_std: float = 0.0
    tnf_clr_dist_mean: float = 0.0
    tnf_clr_dist_std: float = 0.0

    # Depth / coverage
    depth_median: float = 0.0
    depth_iqr: float = 0.0
    depth_log2_mad: float = 0.0
    cov_corr_mean: Optional[float] = None  # multi-sample only

    # Taxonomy (bp-weighted)
    classified_bp_frac: float = 0.0
    purity_by_rank: dict[str, float] = field(default_factory=dict)
    dominant_lineage: dict[str, str] = field(default_factory=dict)
    top_phyla: list[dict] = field(default_factory=list)
    top_families: list[dict] = field(default_factory=list)
    top_genera: list[dict] = field(default_factory=list)

    # Unweighted tail-outlier summary (catches stealth contamination hidden by a large backbone contig!)
    outlier_tail_n: int = 0
    outlier_tail_bp: int = 0
    outlier_tail_frac: float = 0.0

    # Diagnostic flags (purely factual summaries of observable metrics)
    flags: list[str] = field(default_factory=list)

    def to_compact_dict(self) -> dict:
        d = {
            "n_contigs": self.n_contigs,
            "total_bp": self.total_bp,
            "n50": self.n50,
            "max_contig_bp": self.max_contig_bp,
            "marker_domain": self.marker_domain,
            "completeness": round(self.completeness, 2),
            "contamination": round(self.contamination, 2),
            "q5_score": round(self.q5_score, 2),
            "n_unique_markers": self.n_unique_markers,
            "n_duplicated_markers": self.n_duplicated_markers,
            "gc_mean": round(self.gc_mean, 4),
            "gc_std": round(self.gc_std, 4),
            "gc_iqr": round(self.gc_iqr, 4),
            "tnf_cos_mean": round(self.tnf_cos_mean, 4),
            "tnf_cos_std": round(self.tnf_cos_std, 4),
            "tnf_clr_dist_mean": round(self.tnf_clr_dist_mean, 3),
            "tnf_clr_dist_std": round(self.tnf_clr_dist_std, 3),
            "depth_median": round(self.depth_median, 2),
            "depth_iqr": round(self.depth_iqr, 2),
            "depth_log2_mad": round(self.depth_log2_mad, 3),
            "classified_bp_frac": round(self.classified_bp_frac, 3),
            "purity_by_rank": {k: round(v, 3) for k, v in self.purity_by_rank.items()},
            "dominant_lineage": self.dominant_lineage,
            "top_phyla": self.top_phyla[:4],
            "top_families": self.top_families[:5],
            "top_genera": self.top_genera[:6],
            "outlier_tail_n": self.outlier_tail_n,
            "outlier_tail_bp": self.outlier_tail_bp,
            "outlier_tail_frac": round(self.outlier_tail_frac, 3),
            "flags": self.flags,
        }
        if self.cov_corr_mean is not None:
            d["cov_corr_mean"] = round(self.cov_corr_mean, 4)
        return d


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w)
    total = cum[-1]
    if total <= 0:
        return float(np.quantile(v, q))
    return float(np.interp(q * total, cum, v))


def _compute_n50(lengths: np.ndarray) -> int:
    if len(lengths) == 0:
        return 0
    s = np.sort(lengths)[::-1]
    half = s.sum() / 2.0
    cs = np.cumsum(s)
    idx = int(np.searchsorted(cs, half))
    return int(s[min(idx, len(s) - 1)])


class MetagenomeWorkspace:
    """Shared vectorized contig feature store + mutable bin assignment state."""

    def __init__(
        self,
        names: np.ndarray,
        lengths: np.ndarray,
        gc: np.ndarray,
        tnf: np.ndarray,
        depths: np.ndarray,
        markers: list[list[str]],
        marker_sets: dict[str, list[list[str]]],
        taxonomy: list[Optional[tuple[str, ...]]],
        initial_bins: dict[str, str],
        binner_votes: Optional[dict[str, dict[int, str]]] = None,
        graph_adj: Optional[dict[int, dict[int, int]]] = None,
        min_bin_bp_for_active: int = 50000,
    ):
        self.names = np.asarray(names)
        self.n_contigs = len(self.names)
        self.name_to_idx: dict[str, int] = {str(n): i for i, n in enumerate(self.names)}
        self.lengths = np.asarray(lengths, dtype=np.int32)
        self.gc = np.asarray(gc, dtype=np.float32)
        self.tnf = np.asarray(tnf, dtype=np.float32)

        # Precompute L2-normalized TNF and CLR-transformed TNF
        norms = np.linalg.norm(self.tnf, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.tnf_norm = (self.tnf / norms).astype(np.float32)

        safe_tnf = np.clip(self.tnf, 1e-6, None)
        log_tnf = np.log(safe_tnf)
        self.tnf_clr = (log_tnf - log_tnf.mean(axis=1, keepdims=True)).astype(np.float32)

        # Depths: shape (N, S)
        d = np.asarray(depths, dtype=np.float32)
        if d.ndim == 1:
            d = d[:, None]
        self.depths = d
        self.n_samples = d.shape[1]
        self.log_depths = np.log2(np.clip(self.depths, 0.0, None) + 1.0).astype(np.float32)
        # Scalar summary depth (mean across samples)
        self.mean_depth = self.depths.mean(axis=1).astype(np.float32)

        # Markers
        self.markers = markers
        self.marker_sets = marker_sets
        # Precompute marker weights for fast CheckM scoring
        self._domain_marker_weights: dict[str, dict[str, float]] = {}
        self._domain_set_counts: dict[str, int] = {}
        for dom, sets in marker_sets.items():
            wmap: dict[str, float] = {}
            n_sets = max(len(sets), 1)
            self._domain_set_counts[dom] = n_sets
            for s in sets:
                w = 100.0 / (n_sets * max(len(s), 1))
                for m in s:
                    wmap[m] = wmap.get(m, 0.0) + w
            self._domain_marker_weights[dom] = wmap

        # Taxonomy (7-rank tuples or None)
        self.taxonomy = taxonomy

        # Optional ensemble binner votes & assembly graph
        self.binner_votes: dict[str, dict[int, str]] = binner_votes or {}
        self.graph_adj: dict[int, dict[int, int]] = graph_adj or {}
        self.min_bin_bp_for_active = min_bin_bp_for_active

        # Mutable bin state
        self.bin_to_contigs: dict[str, set[int]] = defaultdict(set)
        self.contig_to_bin: dict[int, str] = {}
        for cid, bid in initial_bins.items():
            idx = self.name_to_idx.get(cid)
            if idx is not None and bid:
                self.bin_to_contigs[bid].add(idx)
                self.contig_to_bin[idx] = bid
        # Keep any contigs not in our >=min_len index verbatim for lossless export!
        self._passthrough_assignments: dict[str, str] = {
            cid: bid for cid, bid in initial_bins.items() if cid not in self.name_to_idx
        }

        # Snapshot & audit state
        # Full snapshots: ("full", bin_to_contigs, contig_to_bin)
        # Scoped snapshots (safe under concurrent Phase 2/3 workers): ("scoped", {contig_idx: old_bin_or_None})
        self._snapshots: dict[str, tuple] = {}
        self._snap_counter = 0
        self.audit_log: list[dict] = []

        # Lazy KNN index for unbinned recruitment
        self._knn_valid = False
        self._knn_unbinned_indices: Optional[np.ndarray] = None
        self._knn_tnf_norm: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    @classmethod
    def from_files(
        cls,
        fasta_path: Path,
        binning_path: Path,
        depths_path: Optional[Path] = None,
        markers_path: Optional[Path] = None,
        marker_sets_path: Optional[Path] = None,
        taxonomy_path: Optional[Path] = None,
        extra_binner_paths: Optional[dict[str, Path]] = None,
        min_len: int = 1000,
    ) -> "MetagenomeWorkspace":
        """Universal loader for any metagenome assembly + contig2bin TSV + optional evidence."""
        from itertools import product

        bases = "ACGT"
        rc_map = str.maketrans("ACGT", "TGCA")
        canonical = sorted({
            min("".join(c), "".join(c).translate(rc_map)[::-1])
            for c in product(bases, repeat=4)
        })
        k2i = {k: i for i, k in enumerate(canonical)}
        lut = np.zeros(256, dtype=np.int32)
        for i, combo in enumerate(product(bases, repeat=4)):
            km = "".join(combo)
            lut[i] = k2i[min(km, km.translate(rc_map)[::-1])]
        alut = np.full(256, -1, dtype=np.int8)
        for ch, v in (("A", 0), ("a", 0), ("C", 1), ("c", 1), ("G", 2), ("g", 2), ("T", 3), ("t", 3)):
            alut[ord(ch)] = v

        names, lengths, gcs, tnfs = [], [], [], []

        def _proc(cid: str, seq: str):
            if len(seq) < min_len:
                return
            arr = alut[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
            valid = arr >= 0
            vb = int(valid.sum())
            gc_val = float(((arr == 1) | (arr == 2)).sum() / max(vb, 1))
            v4 = valid[:-3] & valid[1:-2] & valid[2:-1] & valid[3:]
            codes = (
                (arr[:-3].astype(np.int32) << 6)
                | (arr[1:-2].astype(np.int32) << 4)
                | (arr[2:-1].astype(np.int32) << 2)
                | arr[3:].astype(np.int32)
            )
            counts = np.bincount(lut[codes[v4]], minlength=136).astype(np.float32) + 1.0
            names.append(cid)
            lengths.append(len(seq))
            gcs.append(gc_val)
            tnfs.append(counts / counts.sum())

        import gzip as _gzip
        opener = _gzip.open if str(fasta_path).endswith(".gz") else open
        with opener(fasta_path, "rt") as f:
            cur = None
            buf: list[str] = []
            for line in f:
                if line.startswith(">"):
                    if cur is not None:
                        _proc(cur, "".join(buf))
                    cur = line[1:].split()[0]
                    buf = []
                else:
                    buf.append(line.strip())
            if cur is not None:
                _proc(cur, "".join(buf))

        n = len(names)
        name_to_idx = {nm: i for i, nm in enumerate(names)}

        # Depths (supports CoverM/JGI format OR plain contig\tdepth1\t... TSV)
        depths = np.ones((n, 1), dtype=np.float32)
        if depths_path and Path(depths_path).exists():
            with open(depths_path) as f:
                header = f.readline().rstrip("\n").split("\t")
                is_jgi = len(header) >= 4 and header[0] in ("contigName", "Contig") and header[1] == "contigLen"
                rows_map: dict[int, list[float]] = {}
                n_cols = 0
                if not is_jgi and len(header) >= 2:
                    # Might be headerless
                    try:
                        vals = [float(x) for x in header[1:]]
                        idx = name_to_idx.get(header[0])
                        if idx is not None:
                            rows_map[idx] = vals
                            n_cols = len(vals)
                    except ValueError:
                        pass
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    idx = name_to_idx.get(parts[0])
                    if idx is None:
                        continue
                    if is_jgi:
                        vals = [float(parts[i]) for i in range(3, len(parts), 2)]
                        if not vals:
                            vals = [float(parts[2])]
                    else:
                        vals = [float(x) for x in parts[1:]]
                    rows_map[idx] = vals
                    n_cols = max(n_cols, len(vals))
                if n_cols > 0:
                    depths = np.zeros((n, n_cols), dtype=np.float32)
                    for idx, vals in rows_map.items():
                        depths[idx, :len(vals)] = vals

        # Markers
        marker_sets: dict[str, list[list[str]]] = {}
        if marker_sets_path and Path(marker_sets_path).exists():
            marker_sets = json.loads(Path(marker_sets_path).read_text())
        markers: list[list[str]] = [[] for _ in range(n)]
        if markers_path and Path(markers_path).exists():
            mp = Path(markers_path)
            if mp.suffix == ".json":
                raw_m = json.loads(mp.read_text())
                for cid, ml in raw_m.items():
                    idx = name_to_idx.get(cid)
                    if idx is not None:
                        markers[idx] = list(ml)
            else:
                with open(mp) as f:
                    for line in f:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) >= 2:
                            cid = parts[0]
                            idx = name_to_idx.get(cid)
                            if idx is None and "_" in cid:
                                idx = name_to_idx.get(cid.rsplit("_", 1)[0])
                            if idx is not None:
                                markers[idx].append(parts[1])
                if not marker_sets:
                    uniq_m = sorted({m for ml in markers for m in ml})
                    if uniq_m:
                        marker_sets = {"Bacteria": [[m] for m in uniq_m]}

        # Taxonomy
        taxonomy: list[Optional[tuple[str, ...]]] = [None] * n
        if taxonomy_path and Path(taxonomy_path).exists():
            with open(taxonomy_path) as f:
                first = f.readline().rstrip("\n").split("\t")
                has_header = first[0].lower() in ("contig", "contig_id", "sequenceid")
                lines_iter = f if has_header else [("\t".join(first) + "\n")] + list(f)
                for line in lines_iter:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 9:
                        idx = name_to_idx.get(parts[0])
                        if idx is not None:
                            taxonomy[idx] = tuple(parts[2:9])
                    elif len(parts) >= 2:
                        idx = name_to_idx.get(parts[0])
                        if idx is not None:
                            ranks_parsed = [p.strip().split("__")[-1] for p in parts[-1].split(";")]
                            ranks_parsed = (ranks_parsed + [""] * 7)[:7]
                            taxonomy[idx] = tuple(ranks_parsed)

        initial_bins = _load_binning_tsv(binning_path)
        binner_votes: dict[str, dict[int, str]] = {}
        if extra_binner_paths:
            for bname, bpath in extra_binner_paths.items():
                raw = _load_binning_tsv(bpath)
                binner_votes[bname] = {
                    name_to_idx[cid]: bid for cid, bid in raw.items() if cid in name_to_idx
                }

        return cls(
            names=np.array(names),
            lengths=np.array(lengths, dtype=np.int32),
            gc=np.array(gcs, dtype=np.float32),
            tnf=np.vstack(tnfs).astype(np.float32) if tnfs else np.zeros((0, 136), dtype=np.float32),
            depths=depths,
            markers=markers,
            marker_sets=marker_sets,
            taxonomy=taxonomy,
            initial_bins=initial_bins,
            binner_votes=binner_votes,
        )

    @classmethod
    def from_cami2_cache(
        cls,
        cache_dir: Path,
        binning_path: Path,
        extra_binner_paths: Optional[dict[str, Path]] = None,
        min_len: int = 1000,
    ) -> "MetagenomeWorkspace":
        """Load CAMI II Marine leak-free feature cache + an initial binning file."""
        cache_dir = Path(cache_dir)
        npz = np.load(cache_dir / "tnf_1kb.npz", allow_pickle=True)
        names = npz["names"]
        lengths = npz["lengths"]
        gc = npz["gc"]
        tnf = npz["tnf"]
        depths = npz["depths"] if "depths" in npz else npz["pooled_depth"]

        if min_len > 1000:
            mask = lengths >= min_len
            names = names[mask]
            lengths = lengths[mask]
            gc = gc[mask]
            tnf = tnf[mask]
            depths = depths[mask]

        n = len(names)
        name_to_idx = {str(nm): i for i, nm in enumerate(names)}

        # Marker sets & per-contig markers
        marker_sets = json.loads((cache_dir / "marker_sets.json").read_text())
        raw_markers = json.loads((cache_dir / "markers_1kb.json").read_text())
        markers: list[list[str]] = [[] for _ in range(n)]
        for cid, mlist in raw_markers.items():
            idx = name_to_idx.get(cid)
            if idx is not None:
                markers[idx] = mlist

        # Taxonomy
        taxonomy: list[Optional[tuple[str, ...]]] = [None] * n
        tax_path = cache_dir / "taxonomy_1kb.tsv"
        if tax_path.exists():
            with open(tax_path) as f:
                header = f.readline()
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 9:
                        idx = name_to_idx.get(parts[0])
                        if idx is not None:
                            taxonomy[idx] = tuple(parts[2:9])

        # Load initial binning
        initial_bins = _load_binning_tsv(binning_path)

        # Optional extra binners (for ensemble mode)
        binner_votes: dict[str, dict[int, str]] = {}
        if extra_binner_paths:
            for bname, bpath in extra_binner_paths.items():
                raw = _load_binning_tsv(bpath)
                votes = {}
                for cid, bid in raw.items():
                    idx = name_to_idx.get(cid)
                    if idx is not None:
                        votes[idx] = bid
                binner_votes[bname] = votes

        return cls(
            names=names,
            lengths=lengths,
            gc=gc,
            tnf=tnf,
            depths=depths,
            markers=markers,
            marker_sets=marker_sets,
            taxonomy=taxonomy,
            initial_bins=initial_bins,
            binner_votes=binner_votes,
        )

    # ------------------------------------------------------------------
    # Exact CheckM Collocated Marker Scoring
    # ------------------------------------------------------------------

    def score_markers(self, indices: np.ndarray | list[int] | set[int]) -> dict:
        """Compute exact CheckM domain-level collocated completeness & contamination."""
        counts: Counter[str] = Counter()
        for idx in indices:
            for m in self.markers[idx]:
                counts[m] += 1

        if not self._domain_marker_weights:
            return {
                "domain": "Bacteria",
                "completeness": 0.0,
                "contamination": 0.0,
                "n_unique": len(counts),
                "n_total": sum(counts.values()),
                "duplicated": {m: c for m, c in counts.items() if c > 1},
            }

        best_dom = "Bacteria"
        best_comp = -1.0
        best_cont = 0.0
        best_dups: dict[str, int] = {}
        best_unique = 0
        best_total = 0

        for dom, wmap in self._domain_marker_weights.items():
            comp = 0.0
            cont = 0.0
            dups = {}
            uniq = 0
            tot = 0
            for m, c in counts.items():
                w = wmap.get(m)
                if w is None:
                    continue
                uniq += 1
                tot += c
                comp += w
                if c > 1:
                    cont += w * (c - 1)
                    dups[m] = c
            # Prefer domain with higher completeness (tie-break: Bacteria)
            if comp > best_comp + 0.5 or (abs(comp - best_comp) <= 0.5 and dom == "Bacteria"):
                best_dom = dom
                best_comp = comp
                best_cont = cont
                best_dups = dups
                best_unique = uniq
                best_total = tot

        return {
            "domain": best_dom,
            "completeness": best_comp,
            "contamination": best_cont,
            "n_unique": best_unique,
            "n_total": best_total,
            "duplicated": best_dups,
        }

    # ------------------------------------------------------------------
    # Full Observable Bin Metrics
    # ------------------------------------------------------------------

    def compute_metrics(self, indices: np.ndarray | list[int] | set[int]) -> BinMetrics:
        """Compute full leak-free quality & coherence metrics for any contig subset."""
        arr = np.fromiter(indices, dtype=np.int32) if not isinstance(indices, np.ndarray) else indices
        n = len(arr)
        if n == 0:
            return BinMetrics(
                n_contigs=0, total_bp=0, n50=0, max_contig_bp=0,
                marker_domain="Bacteria", completeness=0.0, contamination=0.0,
                q5_score=0.0, n_unique_markers=0, n_total_marker_hits=0,
                n_duplicated_markers=0,
            )

        lens = self.lengths[arr]
        w = lens.astype(np.float64)
        total_bp = int(lens.sum())
        w_norm = w / max(total_bp, 1.0)
        n50 = _compute_n50(lens)
        max_bp = int(lens.max())

        # Markers
        ms = self.score_markers(arr)
        comp = ms["completeness"]
        cont = ms["contamination"]
        q5 = comp - 5.0 * cont

        # GC (length-weighted)
        gcs = self.gc[arr]
        gc_mean = float(np.dot(w_norm, gcs))
        gc_std = float(np.sqrt(np.dot(w_norm, (gcs - gc_mean) ** 2)))
        gc_iqr = _weighted_quantile(gcs, w, 0.75) - _weighted_quantile(gcs, w, 0.25)

        # TNF (length-weighted centroids)
        tnf_n = self.tnf_norm[arr]
        c_norm = np.average(tnf_n, axis=0, weights=w)
        cn = np.linalg.norm(c_norm)
        if cn > 0:
            c_norm = c_norm / cn
        cos_sims = tnf_n @ c_norm
        tnf_cos_mean = float(np.dot(w_norm, cos_sims))
        tnf_cos_std = float(np.sqrt(np.dot(w_norm, (cos_sims - tnf_cos_mean) ** 2)))

        tnf_c = self.tnf_clr[arr]
        c_clr = np.average(tnf_c, axis=0, weights=w)
        clr_dists = np.linalg.norm(tnf_c - c_clr, axis=1)
        tnf_clr_mean = float(np.dot(w_norm, clr_dists))
        tnf_clr_std = float(np.sqrt(np.dot(w_norm, (clr_dists - tnf_clr_mean) ** 2)))

        # Depth
        dm = self.mean_depth[arr]
        depth_med = _weighted_quantile(dm, w, 0.5)
        depth_iqr = _weighted_quantile(dm, w, 0.75) - _weighted_quantile(dm, w, 0.25)
        log2_d = np.log2(np.clip(dm, 0.0, None) + 1.0)
        log2_med = _weighted_quantile(log2_d, w, 0.5)
        depth_log2_mad = _weighted_quantile(np.abs(log2_d - log2_med), w, 0.5)

        cov_corr_mean = None
        if self.n_samples > 1 and n >= 2:
            sub_d = self.depths[arr]
            c_d = np.average(sub_d, axis=0, weights=w)
            c_std = c_d.std()
            if c_std > 0:
                c_z = (c_d - c_d.mean()) / c_std
                s_std = sub_d.std(axis=1)
                valid = s_std > 0
                if valid.any():
                    s_z = (sub_d[valid] - sub_d[valid].mean(axis=1, keepdims=True)) / s_std[valid, None]
                    corrs = (s_z @ c_z) / self.n_samples
                    cov_corr_mean = float(np.average(corrs, weights=w[valid]))

        # Taxonomy (bp-weighted)
        rank_bp: list[dict[str, int]] = [defaultdict(int) for _ in range(7)]
        rank_cnt: list[dict[str, int]] = [defaultdict(int) for _ in range(7)]
        classified_bp = 0
        for idx, length in zip(arr, lens):
            tax = self.taxonomy[idx]
            if tax is None:
                continue
            has_any = False
            for r_i, val in enumerate(tax):
                if val:
                    rank_bp[r_i][val] += int(length)
                    rank_cnt[r_i][val] += 1
                    has_any = True
            if has_any:
                classified_bp += int(length)

        classified_bp_frac = classified_bp / max(total_bp, 1)
        purity_by_rank: dict[str, float] = {}
        dominant_lineage: dict[str, str] = {}

        for r_i, r_name in enumerate(RANKS):
            bp_map = rank_bp[r_i]
            tot_r_bp = sum(bp_map.values())
            if tot_r_bp > 0:
                top_taxon, top_bp = max(bp_map.items(), key=lambda kv: kv[1])
                purity_by_rank[r_name] = top_bp / tot_r_bp
                dominant_lineage[r_name] = top_taxon

        def _top_taxa(r_i: int, limit: int) -> list[dict]:
            bp_map = rank_bp[r_i]
            tot_r = max(sum(bp_map.values()), 1)
            items = sorted(bp_map.items(), key=lambda kv: -kv[1])[:limit]
            return [
                {
                    "taxon": t,
                    "bp": bp,
                    "classified_frac": round(bp / tot_r, 3),
                    "total_bp_frac": round(bp / max(total_bp, 1), 3),
                    "n_contigs": rank_cnt[r_i][t],
                }
                for t, bp in items
            ]

        # Compute stealth outlier tail (immune to backbone length-weighting masking!)
        clr_med = _weighted_quantile(clr_dists, w, 0.5)
        clr_mad = max(_weighted_quantile(np.abs(clr_dists - clr_med), w, 0.5) * 1.4826, 0.45)
        gc_med = _weighted_quantile(gcs, w, 0.5)
        dom_fam = dominant_lineage.get("family", "")
        dom_phy = dominant_lineage.get("phylum", "")
        fam_pur = purity_by_rank.get("family", 0.0)
        phy_pur = purity_by_rank.get("phylum", 0.0)

        tail_mask = np.zeros(n, dtype=bool)
        if n >= 5:
            clr_thresh = max(clr_med + 3.2 * clr_mad, 6.2)
            for pos_i in range(n):
                idx_i = int(arr[pos_i])
                c_dist = float(clr_dists[pos_i])
                c_cos = float(cos_sims[pos_i])
                d_dev = abs(float(log2_d[pos_i] - log2_med))
                g_dev = abs(float(gcs[pos_i] - gc_med))
                # Strong compositional/depth outlier OR taxonomic mismatch corroborated by compositional/depth shift
                strong_comp = (c_dist >= clr_thresh and (c_cos < 0.92 or g_dev >= 0.04 or d_dev >= 0.7))
                strong_depth_gc = (d_dev >= 1.3 and (g_dev >= 0.03 or c_dist >= clr_med + 2.2 * clr_mad))
                strong_gc = (g_dev >= 0.075 and c_dist >= clr_med + 2.0 * clr_mad)
                tax_corr = False
                tax_i = self.taxonomy[idx_i]
                if tax_i is not None and classified_bp_frac >= 0.25:
                    if dom_phy and phy_pur >= 0.70 and tax_i[1] and tax_i[1] != dom_phy:
                        if g_dev >= 0.025 or d_dev >= 0.5 or c_dist >= clr_med + 1.8 * clr_mad:
                            tax_corr = True
                    elif dom_fam and fam_pur >= 0.65 and tax_i[4] and tax_i[4] != dom_fam:
                        if g_dev >= 0.035 or d_dev >= 0.65 or c_dist >= clr_med + 2.2 * clr_mad:
                            tax_corr = True
                if strong_comp or strong_depth_gc or strong_gc or tax_corr:
                    tail_mask[pos_i] = True

        outlier_tail_n = int(tail_mask.sum())
        outlier_tail_bp = int(lens[tail_mask].sum()) if outlier_tail_n > 0 else 0
        outlier_tail_frac = outlier_tail_bp / max(total_bp, 1)

        # Diagnostic flags
        flags = []
        if cont >= 10.0:
            flags.append("HIGH_MARKER_CONTAM")
        elif cont >= 5.0:
            flags.append("MODERATE_MARKER_CONTAM")
        if outlier_tail_frac >= 0.035:
            flags.append("STEALTH_OUTLIER_TAIL")
        if classified_bp_frac >= 0.15:
            if purity_by_rank.get("phylum", 1.0) < 0.85:
                flags.append("PHYLUM_CHIMERA")
            elif purity_by_rank.get("family", 1.0) < 0.80:
                flags.append("FAMILY_CHIMERA")
            elif purity_by_rank.get("genus", 1.0) < 0.75:
                flags.append("GENUS_MIX")
        if gc_std > 0.045:
            flags.append("HIGH_GC_SPREAD")
        if depth_log2_mad > 0.65:
            flags.append("HIGH_DEPTH_SPREAD")
        if tnf_clr_mean > 7.5 or tnf_cos_mean < 0.92:
            flags.append("HIGH_TNF_DISPERSION")
        if comp < 50.0:
            flags.append("LOW_COMPLETENESS")
        elif comp < 90.0:
            flags.append("INCOMPLETE_NEAR_HQ")
        if total_bp > 7_500_000 and cont >= 5.0:
            flags.append("OVERSIZED_CHIMERA_CANDIDATE")

        return BinMetrics(
            n_contigs=n,
            total_bp=total_bp,
            n50=n50,
            max_contig_bp=max_bp,
            marker_domain=ms["domain"],
            completeness=comp,
            contamination=cont,
            q5_score=q5,
            n_unique_markers=ms["n_unique"],
            n_total_marker_hits=ms["n_total"],
            n_duplicated_markers=len(ms["duplicated"]),
            duplicated_markers=ms["duplicated"],
            gc_mean=gc_mean,
            gc_std=gc_std,
            gc_iqr=gc_iqr,
            tnf_cos_mean=tnf_cos_mean,
            tnf_cos_std=tnf_cos_std,
            tnf_clr_dist_mean=tnf_clr_mean,
            tnf_clr_dist_std=tnf_clr_std,
            depth_median=depth_med,
            depth_iqr=depth_iqr,
            depth_log2_mad=depth_log2_mad,
            cov_corr_mean=cov_corr_mean,
            classified_bp_frac=classified_bp_frac,
            purity_by_rank=purity_by_rank,
            dominant_lineage=dominant_lineage,
            top_phyla=_top_taxa(RANK_IDX["phylum"], 5),
            top_families=_top_taxa(RANK_IDX["family"], 6),
            top_genera=_top_taxa(RANK_IDX["genus"], 8),
            outlier_tail_n=outlier_tail_n,
            outlier_tail_bp=outlier_tail_bp,
            outlier_tail_frac=outlier_tail_frac,
            flags=flags,
        )

    def bin_metrics(self, bin_id: str) -> BinMetrics:
        return self.compute_metrics(self.bin_to_contigs.get(bin_id, set()))

    def bin_centroid_and_dispersion(self, indices: np.ndarray) -> dict:
        """Compute length-weighted CLR centroid, L2-norm TNF centroid, GC, and log-depth stats."""
        lens = self.lengths[indices].astype(np.float64)
        w = lens / max(lens.sum(), 1.0)

        c_clr = np.average(self.tnf_clr[indices], axis=0, weights=w)
        clr_dists = np.linalg.norm(self.tnf_clr[indices] - c_clr, axis=1)
        clr_med = _weighted_quantile(clr_dists, lens, 0.5)
        clr_mad = max(_weighted_quantile(np.abs(clr_dists - clr_med), lens, 0.5) * 1.4826, 0.35)

        c_norm = np.average(self.tnf_norm[indices], axis=0, weights=w)
        cn = np.linalg.norm(c_norm)
        if cn > 0:
            c_norm = c_norm / cn

        gcs = self.gc[indices]
        gc_med = _weighted_quantile(gcs, lens, 0.5)
        gc_mad = max(_weighted_quantile(np.abs(gcs - gc_med), lens, 0.5) * 1.4826, 0.012)

        l2d = np.log2(np.clip(self.mean_depth[indices], 0.0, None) + 1.0)
        d_med = _weighted_quantile(l2d, lens, 0.5)
        d_mad = max(_weighted_quantile(np.abs(l2d - d_med), lens, 0.5) * 1.4826, 0.25)

        return {
            "c_clr": c_clr,
            "clr_med": clr_med,
            "clr_mad": clr_mad,
            "clr_dists": clr_dists,
            "c_norm": c_norm,
            "gc_med": gc_med,
            "gc_mad": gc_mad,
            "log2_depth_med": d_med,
            "log2_depth_mad": d_mad,
            "log2_depths": l2d,
        }

    # ------------------------------------------------------------------
    # Transactional Mutations & Snapshots
    # ------------------------------------------------------------------

    def take_snapshot(self, label: str = "") -> str:
        self._snap_counter += 1
        snap_id = f"snap_{self._snap_counter:04d}"
        self._snapshots[snap_id] = (
            "full",
            {k: set(v) for k, v in self.bin_to_contigs.items()},
            dict(self.contig_to_bin),
        )
        return snap_id

    def take_scoped_snapshot(self, contig_indices: set[int], label: str = "") -> str:
        """Record previous assignments only for touched contigs (safe under parallel workers)."""
        self._snap_counter += 1
        snap_id = f"snap_{self._snap_counter:04d}"
        prev_map = {int(idx): self.contig_to_bin.get(int(idx)) for idx in contig_indices}
        self._snapshots[snap_id] = ("scoped", prev_map)
        return snap_id

    def rollback(self, snap_id: str) -> bool:
        if snap_id not in self._snapshots:
            return False
        entry = self._snapshots[snap_id]
        if entry[0] == "scoped":
            prev_map: dict[int, Optional[str]] = entry[1]
            for idx, old_bin in prev_map.items():
                cur_bin = self.contig_to_bin.pop(idx, None)
                if cur_bin is not None and cur_bin in self.bin_to_contigs:
                    self.bin_to_contigs[cur_bin].discard(idx)
                    if not self.bin_to_contigs[cur_bin]:
                        del self.bin_to_contigs[cur_bin]
                if old_bin is not None:
                    self.bin_to_contigs[old_bin].add(idx)
                    self.contig_to_bin[idx] = old_bin
        else:
            _, b2c, c2b = entry
            self.bin_to_contigs = defaultdict(set, {k: set(v) for k, v in b2c.items()})
            self.contig_to_bin = dict(c2b)
        self._knn_valid = False
        self.audit_log.append({"ts": time.time(), "op": "rollback", "snap_id": snap_id})
        return True

    def apply_remove(self, bin_id: str, contig_indices: set[int], reason: str = "") -> dict:
        if bin_id not in self.bin_to_contigs:
            raise ValueError(f"Unknown bin: {bin_id}")
        cur = self.bin_to_contigs[bin_id]
        to_rem = cur & contig_indices
        if not to_rem:
            return {"removed": 0}
        snap = self.take_scoped_snapshot(to_rem, f"before_remove_{bin_id}")
        before = self.compute_metrics(cur).to_compact_dict()
        for idx in to_rem:
            cur.discard(idx)
            if self.contig_to_bin.get(idx) == bin_id:
                del self.contig_to_bin[idx]
        if not cur:
            del self.bin_to_contigs[bin_id]
        self._knn_valid = False
        after = self.compute_metrics(self.bin_to_contigs.get(bin_id, set())).to_compact_dict()
        rec = {
            "ts": time.time(), "op": "remove", "bin_id": bin_id,
            "n_removed": len(to_rem), "bp_removed": int(self.lengths[list(to_rem)].sum()),
            "reason": reason, "snapshot_id": snap, "before": before, "after": after,
        }
        self.audit_log.append(rec)
        return rec

    def apply_split(
        self,
        bin_id: str,
        groups: list[tuple[str, set[int]]],
        drop_unassigned: bool = True,
        reason: str = "",
    ) -> dict:
        if bin_id not in self.bin_to_contigs:
            raise ValueError(f"Unknown bin: {bin_id}")
        cur = self.bin_to_contigs[bin_id]
        snap = self.take_scoped_snapshot(cur, f"before_split_{bin_id}")
        before = self.compute_metrics(cur).to_compact_dict()

        # Ensure disjoint groups restricted to cur
        claimed: set[int] = set()
        clean_groups: list[tuple[str, set[int]]] = []
        for gname, idxs in groups:
            gset = (idxs & cur) - claimed
            if gset:
                claimed |= gset
                clean_groups.append((gname, gset))

        if len(clean_groups) < 1:
            raise ValueError("Split produced zero non-empty groups")

        remainder = cur - claimed
        if remainder and not drop_unassigned:
            clean_groups.append(("remainder", remainder))

        # Remove old bin
        for idx in cur:
            if self.contig_to_bin.get(idx) == bin_id:
                del self.contig_to_bin[idx]
        del self.bin_to_contigs[bin_id]

        # Create daughter bins (largest daughter keeps clean suffix .s1, .s2, ...)
        clean_groups.sort(key=lambda kv: -int(self.lengths[list(kv[1])].sum()))
        daughters = []
        for i, (glabel, gset) in enumerate(clean_groups, 1):
            new_id = f"{bin_id}__s{i}"
            while new_id in self.bin_to_contigs:
                new_id += "x"
            self.bin_to_contigs[new_id] = set(gset)
            for idx in gset:
                self.contig_to_bin[idx] = new_id
            m = self.compute_metrics(gset).to_compact_dict()
            daughters.append({"bin_id": new_id, "label": glabel, "metrics": m})

        self._knn_valid = False
        rec = {
            "ts": time.time(), "op": "split", "bin_id": bin_id,
            "daughters": daughters,
            "n_unassigned_dropped": len(remainder) if drop_unassigned else 0,
            "bp_unassigned_dropped": int(self.lengths[list(remainder)].sum()) if (remainder and drop_unassigned) else 0,
            "reason": reason, "snapshot_id": snap, "before": before,
        }
        self.audit_log.append(rec)
        return rec

    def apply_merge(self, bin_ids: list[str], reason: str = "") -> dict:
        unique_ids = []
        for b in bin_ids:
            if b in self.bin_to_contigs and b not in unique_ids:
                unique_ids.append(b)
        if len(unique_ids) < 2:
            raise ValueError(f"Need at least 2 valid bins to merge, got {unique_ids}")

        touched = set()
        for b in unique_ids:
            touched |= self.bin_to_contigs[b]
        snap = self.take_scoped_snapshot(touched, f"before_merge_{unique_ids[0]}")
        before_bins = {b: self.compute_metrics(self.bin_to_contigs[b]).to_compact_dict() for b in unique_ids}

        # Keep the largest bin's ID as target
        unique_ids.sort(key=lambda b: -int(self.lengths[list(self.bin_to_contigs[b])].sum()))
        target = unique_ids[0]
        for src in unique_ids[1:]:
            for idx in list(self.bin_to_contigs[src]):
                self.bin_to_contigs[target].add(idx)
                self.contig_to_bin[idx] = target
            del self.bin_to_contigs[src]

        self._knn_valid = False
        after = self.compute_metrics(self.bin_to_contigs[target]).to_compact_dict()
        rec = {
            "ts": time.time(), "op": "merge", "target_bin": target,
            "merged_bins": unique_ids, "reason": reason,
            "snapshot_id": snap, "before": before_bins, "after": after,
        }
        self.audit_log.append(rec)
        return rec

    def apply_recruit(self, bin_id: str, contig_indices: set[int], reason: str = "") -> dict:
        if bin_id not in self.bin_to_contigs:
            raise ValueError(f"Unknown bin: {bin_id}")
        eligible = {idx for idx in contig_indices if idx not in self.contig_to_bin}
        if not eligible:
            return {"recruited": 0}
        snap = self.take_scoped_snapshot(eligible, f"before_recruit_{bin_id}")
        before = self.compute_metrics(self.bin_to_contigs[bin_id]).to_compact_dict()
        for idx in eligible:
            self.bin_to_contigs[bin_id].add(idx)
            self.contig_to_bin[idx] = bin_id
        self._knn_valid = False
        after = self.compute_metrics(self.bin_to_contigs[bin_id]).to_compact_dict()
        rec = {
            "ts": time.time(), "op": "recruit", "bin_id": bin_id,
            "n_recruited": len(eligible), "bp_recruited": int(self.lengths[list(eligible)].sum()),
            "reason": reason, "snapshot_id": snap, "before": before, "after": after,
        }
        self.audit_log.append(rec)
        return rec

    def apply_create_bin(
        self,
        new_bin_id: str,
        contig_indices: set[int],
        only_unbinned: bool = True,
        reason: str = "",
    ) -> dict:
        eligible = {idx for idx in contig_indices if (not only_unbinned or idx not in self.contig_to_bin)}
        if not eligible:
            return {"created": False, "n_contigs": 0}
        snap = self.take_scoped_snapshot(eligible, f"before_create_{new_bin_id}")
        bid = new_bin_id
        while bid in self.bin_to_contigs:
            bid += "_n"
        self.bin_to_contigs[bid] = set(eligible)
        for idx in eligible:
            old = self.contig_to_bin.get(idx)
            if old and old in self.bin_to_contigs:
                self.bin_to_contigs[old].discard(idx)
            self.contig_to_bin[idx] = bid
        self._knn_valid = False
        metrics = self.compute_metrics(eligible).to_compact_dict()
        rec = {
            "ts": time.time(), "op": "create_bin", "bin_id": bid,
            "n_contigs": len(eligible), "bp": int(self.lengths[list(eligible)].sum()),
            "reason": reason, "snapshot_id": snap, "metrics": metrics,
        }
        self.audit_log.append(rec)
        return rec

    def apply_move(self, from_bin: str, to_bin: str, contig_indices: set[int], reason: str = "") -> dict:
        if from_bin not in self.bin_to_contigs or to_bin not in self.bin_to_contigs:
            raise ValueError(f"Unknown bin(s): {from_bin} -> {to_bin}")
        eligible = self.bin_to_contigs[from_bin] & contig_indices
        if not eligible:
            return {"moved": 0}
        snap = self.take_scoped_snapshot(eligible, f"before_move_{from_bin}_{to_bin}")
        before_from = self.compute_metrics(self.bin_to_contigs[from_bin]).to_compact_dict()
        before_to = self.compute_metrics(self.bin_to_contigs[to_bin]).to_compact_dict()
        for idx in eligible:
            self.bin_to_contigs[from_bin].discard(idx)
            self.bin_to_contigs[to_bin].add(idx)
            self.contig_to_bin[idx] = to_bin
        if not self.bin_to_contigs[from_bin]:
            del self.bin_to_contigs[from_bin]
        self._knn_valid = False
        after_from = self.compute_metrics(self.bin_to_contigs.get(from_bin, set())).to_compact_dict()
        after_to = self.compute_metrics(self.bin_to_contigs[to_bin]).to_compact_dict()
        rec = {
            "ts": time.time(), "op": "move", "from_bin": from_bin, "to_bin": to_bin,
            "n_moved": len(eligible), "bp_moved": int(self.lengths[list(eligible)].sum()),
            "reason": reason, "snapshot_id": snap,
            "before_from": before_from, "after_from": after_from,
            "before_to": before_to, "after_to": after_to,
        }
        self.audit_log.append(rec)
        return rec

    # ------------------------------------------------------------------
    # Unbinned Index & Export
    # ------------------------------------------------------------------

    def get_unbinned_index(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (unbinned_contig_indices, their L2-normalized TNF matrix)."""
        if not self._knn_valid or self._knn_unbinned_indices is None:
            unbinned = np.array(
                [i for i in range(self.n_contigs) if i not in self.contig_to_bin],
                dtype=np.int32,
            )
            self._knn_unbinned_indices = unbinned
            self._knn_tnf_norm = self.tnf_norm[unbinned] if len(unbinned) > 0 else np.zeros((0, 136), dtype=np.float32)
            self._knn_valid = True
        return self._knn_unbinned_indices, self._knn_tnf_norm

    def to_contig_bin_map(self, include_passthrough: bool = True) -> dict[str, str]:
        out = dict(self._passthrough_assignments) if include_passthrough else {}
        for idx, bid in self.contig_to_bin.items():
            out[str(self.names[idx])] = bid
        return out

    def export_tsv(self, path: Path, include_passthrough: bool = True) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        c2b = self.to_contig_bin_map(include_passthrough=include_passthrough)
        with open(path, "w") as f:
            for cid, bid in sorted(c2b.items()):
                f.write(f"{cid}\t{bid}\n")


def _load_binning_tsv(path: Path) -> dict[str, str]:
    c2b: dict[str, str] = {}
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("@") or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                c2b[parts[0]] = parts[1]
    return c2b
