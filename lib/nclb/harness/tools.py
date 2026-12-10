"""Science workbench tools for LLM-only MAG refinement.

Every decision (remove, split, merge, recruit, rollback) is explicitly invoked by the LLM.
Diagnostic tools compute pure, leak-free biological statistics and register named contig
groups so the LLM can reason over and manipulate arbitrarily large bins cleanly.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Optional

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from .workspace import MetagenomeWorkspace, RANKS, RANK_IDX, _weighted_quantile


class BinScopedWorkspace:
    """Thread-safe local mutable view of a single bin (or small bin subset) for parallel Phase 1.

    Shares the parent's immutable NumPy arrays (zero memory copy), while maintaining
    isolated bin_to_contigs / contig_to_bin / snapshots for the scoped bins.
    """

    def __init__(self, parent: MetagenomeWorkspace, target_bin: str):
        self.parent = parent
        self.target_bin = target_bin
        self.original_members: set[int] = set(parent.bin_to_contigs.get(target_bin, set()))
        self.bin_to_contigs: dict[str, set[int]] = {target_bin: set(self.original_members)}
        self.contig_to_bin: dict[int, str] = {idx: target_bin for idx in self.original_members}
        self._snapshots: dict[str, tuple[dict[str, set[int]], dict[int, str]]] = {}
        self._snap_counter = 0
        self.audit_log: list[dict] = []

    # Delegate immutable attributes to parent
    def __getattr__(self, name: str):
        return getattr(self.parent, name)

    def bin_metrics(self, bin_id: str):
        return self.parent.compute_metrics(self.bin_to_contigs.get(bin_id, set()))

    def take_snapshot(self, label: str = "") -> str:
        self._snap_counter += 1
        snap_id = f"snap_{self._snap_counter:04d}"
        self._snapshots[snap_id] = (
            {k: set(v) for k, v in self.bin_to_contigs.items()},
            dict(self.contig_to_bin),
        )
        return snap_id

    def rollback(self, snap_id: str) -> bool:
        if snap_id not in self._snapshots:
            return False
        b2c, c2b = self._snapshots[snap_id]
        self.bin_to_contigs = {k: set(v) for k, v in b2c.items()}
        self.contig_to_bin = dict(c2b)
        self.audit_log.append({"op": "rollback", "snap_id": snap_id})
        return True

    def apply_remove(self, bin_id: str, contig_indices: set[int], reason: str = "") -> dict:
        if bin_id not in self.bin_to_contigs:
            raise ValueError(f"Unknown bin: {bin_id}")
        cur = self.bin_to_contigs[bin_id]
        to_rem = cur & contig_indices
        if not to_rem:
            return {"n_removed": 0}
        snap = self.take_snapshot(f"remove_{bin_id}")
        before = self.parent.compute_metrics(cur).to_compact_dict()
        for idx in to_rem:
            cur.discard(idx)
            self.contig_to_bin.pop(idx, None)
        if not cur:
            del self.bin_to_contigs[bin_id]
        after = self.parent.compute_metrics(self.bin_to_contigs.get(bin_id, set())).to_compact_dict()
        rec = {
            "op": "remove", "bin_id": bin_id,
            "n_removed": len(to_rem), "bp_removed": int(self.parent.lengths[list(to_rem)].sum()),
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
        snap = self.take_snapshot(f"split_{bin_id}")
        before = self.parent.compute_metrics(cur).to_compact_dict()

        claimed: set[int] = set()
        clean_groups: list[tuple[str, set[int]]] = []
        for gname, idxs in groups:
            gset = (idxs & cur) - claimed
            if gset:
                claimed |= gset
                clean_groups.append((gname, gset))
        if not clean_groups:
            raise ValueError("Split produced zero non-empty groups")

        remainder = cur - claimed
        if remainder and not drop_unassigned:
            clean_groups.append(("remainder", remainder))

        for idx in cur:
            self.contig_to_bin.pop(idx, None)
        del self.bin_to_contigs[bin_id]

        clean_groups.sort(key=lambda kv: -int(self.parent.lengths[list(kv[1])].sum()))
        daughters = []
        for i, (glabel, gset) in enumerate(clean_groups, 1):
            new_id = f"{bin_id}__s{i}"
            while new_id in self.bin_to_contigs:
                new_id += "x"
            self.bin_to_contigs[new_id] = set(gset)
            for idx in gset:
                self.contig_to_bin[idx] = new_id
            m = self.parent.compute_metrics(gset).to_compact_dict()
            daughters.append({"bin_id": new_id, "label": glabel, "metrics": m})

        rec = {
            "op": "split", "bin_id": bin_id, "daughters": daughters,
            "n_unassigned_dropped": len(remainder) if drop_unassigned else 0,
            "bp_unassigned_dropped": int(self.parent.lengths[list(remainder)].sum()) if (remainder and drop_unassigned) else 0,
            "reason": reason, "snapshot_id": snap, "before": before,
        }
        self.audit_log.append(rec)
        return rec

    def commit_to_parent(self) -> dict:
        """Atomically apply this bin's final local state back to parent workspace."""
        # Remove original bin from parent
        old_members = self.parent.bin_to_contigs.pop(self.target_bin, set())
        for idx in old_members:
            if self.parent.contig_to_bin.get(idx) == self.target_bin:
                del self.parent.contig_to_bin[idx]

        # Write final local bins into parent
        for bid, members in self.bin_to_contigs.items():
            if not members:
                continue
            final_bid = bid
            while final_bid in self.parent.bin_to_contigs:
                final_bid += "_r"
            self.parent.bin_to_contigs[final_bid] = set(members)
            for idx in members:
                self.parent.contig_to_bin[idx] = final_bid

        self.parent._knn_valid = False
        self.parent.audit_log.extend(self.audit_log)
        return {
            "target_bin": self.target_bin,
            "final_bins": list(self.bin_to_contigs.keys()),
            "n_ops": len(self.audit_log),
        }


class HarnessToolkit:
    """Tool runtime exposed to the Claude refinement agent."""

    def __init__(self, ws: MetagenomeWorkspace | BinScopedWorkspace, phase: str = "purify_split"):
        self.ws = ws
        self.phase = phase
        self.named_groups: dict[str, set[int]] = {}
        self.finished: bool = False
        self.finish_payload: Optional[dict] = None
        # Precomputed bin-centroid cache for merge phase
        self._bin_centroid_cache: Optional[dict[str, dict]] = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_group_or_contigs(self, spec: str | list[str]) -> set[int]:
        if isinstance(spec, str):
            if spec in self.named_groups:
                return set(self.named_groups[spec])
            idx = self.ws.name_to_idx.get(spec)
            if idx is not None:
                return {idx}
            raise ValueError(f"Unknown group or contig: '{spec}'. Available groups: {sorted(self.named_groups.keys())[:20]}")
        out: set[int] = set()
        for item in spec:
            if item in self.named_groups:
                out |= self.named_groups[item]
            else:
                idx = self.ws.name_to_idx.get(item)
                if idx is not None:
                    out.add(idx)
        return out

    def _get_bin_arr(self, bin_id: str) -> np.ndarray:
        members = self.ws.bin_to_contigs.get(bin_id)
        if members is None:
            raise ValueError(f"Unknown bin: '{bin_id}'. Active bins in scope: {sorted(self.ws.bin_to_contigs.keys())[:15]}")
        return np.fromiter(members, dtype=np.int32)

    def _tax_str(self, idx: int, rank: str = "genus") -> str:
        tax = self.ws.taxonomy[idx]
        if tax is None:
            return "Unclassified"
        r_i = RANK_IDX.get(rank, 5)
        for i in range(r_i, -1, -1):
            if tax[i]:
                return f"{RANKS[i][0]}__{tax[i]}"
        return "Unclassified"

    def _marker_set(self, indices: set[int] | np.ndarray) -> set[str]:
        s: set[str] = set()
        for idx in indices:
            s.update(self.ws.markers[idx])
        return s

    # ------------------------------------------------------------------
    # Diagnostic Tools
    # ------------------------------------------------------------------

    def inspect_bin(self, bin_id: str) -> dict:
        if bin_id not in self.ws.bin_to_contigs:
            return {"error": f"Unknown bin: {bin_id}"}
        m = self.ws.bin_metrics(bin_id)
        d = m.to_compact_dict()
        d["bin_id"] = bin_id
        if m.duplicated_markers:
            top_dups = sorted(m.duplicated_markers.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
            d["top_duplicated_markers"] = {k: v for k, v in top_dups}
        # Show top 5 largest contigs (immediately reveals mega-contig / complete chromosome backbones!)
        arr = self._get_bin_arr(bin_id)
        if len(arr) > 0:
            top_pos = np.argsort(-self.ws.lengths[arr])[:5]
            d["largest_contigs"] = [
                {
                    "contig": str(self.ws.names[int(arr[p])]),
                    "len": int(self.ws.lengths[int(arr[p])]),
                    "gc": round(float(self.ws.gc[int(arr[p])]), 4),
                    "depth": round(float(self.ws.mean_depth[int(arr[p])]), 2),
                    "n_markers": len(self.ws.markers[int(arr[p])]),
                    "tax": self._tax_str(int(arr[p]), "species"),
                }
                for p in top_pos
            ]
        return d

    def analyze_bin_structure(
        self,
        bin_id: str,
        feature_space: str = "joint",
        method: str = "gmm",
        k: Optional[int] = None,
        max_k: int = 6,
    ) -> dict:
        """Cluster contigs inside bin_id in CLR-TNF, depth, or joint feature space.

        Supports GMM (handles unequal cluster sizes/variances, computes 1-vs-k BIC delta
        to test unimodality vs multimodality!) and length-weighted KMeans.
        """
        arr = self._get_bin_arr(bin_id)
        n = len(arr)
        if n < 6:
            return {"bin_id": bin_id, "note": f"Too few contigs ({n}) for clustering."}

        # Build standardized feature matrix
        tnf_c = self.ws.tnf_clr[arr].astype(np.float64)
        n_pcs = min(8, n - 1, tnf_c.shape[1])
        pca = PCA(n_components=n_pcs, random_state=42)
        tnf_pca = pca.fit_transform(tnf_c)
        tnf_scale = max(float(np.std(tnf_pca)), 1e-6)
        tnf_feat = tnf_pca / tnf_scale

        l2d = self.ws.log_depths[arr].astype(np.float64)
        d_std = np.std(l2d, axis=0, keepdims=True)
        d_std[d_std < 1e-4] = 1.0
        depth_feat = (l2d - np.mean(l2d, axis=0, keepdims=True)) / d_std

        gc_v = self.ws.gc[arr].astype(np.float64)[:, None]
        gc_std = max(float(np.std(gc_v)), 0.01)
        gc_feat = (gc_v - np.mean(gc_v)) / gc_std

        if feature_space == "tnf":
            X = tnf_feat
        elif feature_space == "depth":
            X = depth_feat
        elif feature_space == "gc_depth":
            X = np.hstack([gc_feat, depth_feat * 1.5])
        else:
            X = np.hstack([tnf_feat * 1.5, gc_feat * 0.8, depth_feat * 1.2])

        max_k = min(max(max_k, k or 2), 10, max(2, n // 4))
        ks = [k] if (k is not None and 2 <= k <= max_k) else list(range(2, max_k + 1))

        # Baseline 1-component GMM BIC to quantify unimodal vs multimodal evidence
        bic_1 = None
        try:
            gmm1 = GaussianMixture(n_components=1, covariance_type="diag", random_state=42)
            gmm1.fit(X)
            bic_1 = float(gmm1.bic(X))
        except Exception:
            pass

        sil_by_k = {}
        bic_gain_by_k = {}
        best_k = ks[0]
        best_score = -1e9
        best_labels = None
        weights = np.sqrt(self.ws.lengths[arr].astype(np.float64))

        for kv in ks:
            labels = None
            bic_gain = None
            if method == "gmm" and n >= kv * 3:
                try:
                    gmm = GaussianMixture(
                        n_components=kv, covariance_type="diag",
                        n_init=3, reg_covar=1e-4, random_state=42,
                    )
                    labels = gmm.fit_predict(X)
                    if bic_1 is not None:
                        bic_gain = bic_1 - float(gmm.bic(X))
                        bic_gain_by_k[str(kv)] = round(bic_gain, 1)
                except Exception:
                    labels = None
            if labels is None:
                km = KMeans(n_clusters=kv, n_init=10, random_state=42)
                labels = km.fit_predict(X, sample_weight=weights)
            if len(set(labels)) < 2:
                continue
            if n > 1500:
                rng = np.random.default_rng(42)
                sub = rng.choice(n, size=1500, replace=False)
                sil = float(silhouette_score(X[sub], labels[sub]))
            else:
                sil = float(silhouette_score(X, labels))
            sil_by_k[str(kv)] = round(sil, 3)
            # Prefer highest silhouette (or fixed k)
            if sil > best_score:
                best_score = sil
                best_k = kv
                best_labels = labels

        if best_labels is None:
            return {"bin_id": bin_id, "note": "Could not form distinct clusters."}

        # Summarize clusters & register named groups
        clusters_out = []
        cluster_markers: dict[int, set[str]] = {}
        label_bp = {
            lbl: int(self.ws.lengths[arr[best_labels == lbl]].sum())
            for lbl in set(best_labels)
        }
        ordered_labels = sorted(label_bp.keys(), key=lambda l: -label_bp[l])

        prefix = f"sub:{feature_space}:{method}:k{best_k}"
        for new_i, lbl in enumerate(ordered_labels):
            c_idx = set(int(x) for x in arr[best_labels == lbl])
            gname = f"{prefix}:C{new_i}"
            self.named_groups[gname] = c_idx
            m = self.ws.compute_metrics(c_idx)
            cluster_markers[new_i] = self._marker_set(c_idx)
            clusters_out.append({
                "group": gname,
                "n_contigs": m.n_contigs,
                "total_bp": m.total_bp,
                "completeness": round(m.completeness, 2),
                "contamination": round(m.contamination, 2),
                "q5_score": round(m.q5_score, 2),
                "gc_mean": round(m.gc_mean, 4),
                "gc_std": round(m.gc_std, 4),
                "depth_median": round(m.depth_median, 2),
                "depth_log2_mad": round(m.depth_log2_mad, 3),
                "tnf_cos_mean": round(m.tnf_cos_mean, 4),
                "classified_bp_frac": round(m.classified_bp_frac, 3),
                "dominant_phylum": m.dominant_lineage.get("phylum", ""),
                "dominant_family": m.dominant_lineage.get("family", ""),
                "dominant_genus": m.dominant_lineage.get("genus", ""),
                "genus_purity": round(m.purity_by_rank.get("genus", 0.0), 3),
                "family_purity": round(m.purity_by_rank.get("family", 0.0), 3),
            })

        pairwise_overlap = []
        for i in range(len(ordered_labels)):
            for j in range(i + 1, len(ordered_labels)):
                shared = len(cluster_markers[i] & cluster_markers[j])
                union = len(cluster_markers[i] | cluster_markers[j])
                pairwise_overlap.append({
                    "pair": f"C{i} vs C{j}",
                    "shared_markers": shared,
                    "union_markers": union,
                    "jaccard": round(shared / max(union, 1), 3),
                })

        return {
            "bin_id": bin_id,
            "feature_space": feature_space,
            "method": method,
            "pca_var_explained_top3": [round(float(x), 3) for x in pca.explained_variance_ratio_[:3]],
            "silhouette_by_k": sil_by_k,
            "bic_gain_vs_unimodal": bic_gain_by_k,
            "selected_k": best_k,
            "clusters": clusters_out,
            "pairwise_marker_overlap": pairwise_overlap,
        }

    def inspect_taxonomy_groups(self, bin_id: str, rank: str = "genus", top_n: int = 12) -> dict:
        """Group bin contigs by Kraken2 taxon at `rank` with TNF/depth/marker comparisons to bin core."""
        if rank not in RANK_IDX:
            return {"error": f"Invalid rank '{rank}'. Choose from {RANKS}"}
        arr = self._get_bin_arr(bin_id)
        r_i = RANK_IDX[rank]

        groups: dict[str, list[int]] = defaultdict(list)
        for idx in arr:
            tax = self.ws.taxonomy[idx]
            val = tax[r_i] if (tax is not None and tax[r_i]) else "Unclassified"
            groups[val].append(int(idx))

        # Compute dominant classified taxon's centroid & markers as reference
        classified_groups = [(t, idxs) for t, idxs in groups.items() if t != "Unclassified"]
        classified_groups.sort(key=lambda kv: -int(self.ws.lengths[kv[1]].sum()))

        if classified_groups:
            dom_taxon, dom_idxs = classified_groups[0]
            ref_arr = np.array(dom_idxs, dtype=np.int32)
            ref_stats = self.ws.bin_centroid_and_dispersion(ref_arr)
            ref_markers = self._marker_set(dom_idxs)
        else:
            dom_taxon = ""
            ref_stats = self.ws.bin_centroid_and_dispersion(arr)
            ref_markers = set()

        total_bp = int(self.ws.lengths[arr].sum())
        all_sorted = sorted(groups.items(), key=lambda kv: -int(self.ws.lengths[kv[1]].sum()))

        out = []
        for taxon, idxs in all_sorted[:top_n]:
            sub_arr = np.array(idxs, dtype=np.int32)
            m = self.ws.compute_metrics(sub_arr)
            # Distance of this taxon group to dominant taxon's CLR centroid & depth
            clr_dists = np.linalg.norm(self.ws.tnf_clr[sub_arr] - ref_stats["c_clr"], axis=1)
            tnf_z = float(np.median((clr_dists - ref_stats["clr_med"]) / ref_stats["clr_mad"]))
            l2d = np.log2(np.clip(self.ws.mean_depth[sub_arr], 0.0, None) + 1.0)
            depth_log2_diff = float(np.median(l2d) - ref_stats["log2_depth_med"])
            gc_diff = float(m.gc_mean - ref_stats["gc_med"])
            shared_m = len(self._marker_set(idxs) & ref_markers) if taxon != dom_taxon else m.n_unique_markers

            gname = f"tax:{rank}:{taxon.replace(' ', '_')}"
            self.named_groups[gname] = set(idxs)
            out.append({
                "group": gname,
                "taxon": taxon,
                "n_contigs": m.n_contigs,
                "total_bp": m.total_bp,
                "bp_frac": round(m.total_bp / max(total_bp, 1), 3),
                "completeness": round(m.completeness, 2),
                "contamination": round(m.contamination, 2),
                "gc_mean": round(m.gc_mean, 4),
                "gc_diff_vs_dom": round(gc_diff, 4),
                "depth_median": round(m.depth_median, 2),
                "depth_log2_diff_vs_dom": round(depth_log2_diff, 2),
                "tnf_z_vs_dom": round(tnf_z, 2),
                "shared_markers_with_dom": shared_m,
            })

        return {
            "bin_id": bin_id,
            "rank": rank,
            "dominant_classified_taxon": dom_taxon,
            "n_distinct_taxa": len(classified_groups),
            "groups": out,
        }

    def inspect_duplicated_markers(self, bin_id: str, limit: int = 20) -> dict:
        """Inspect contigs carrying duplicated CheckM markers inside bin_id."""
        arr = self._get_bin_arr(bin_id)
        stats = self.ws.bin_centroid_and_dispersion(arr)
        idx_to_pos = {int(idx): pos for pos, idx in enumerate(arr)}

        marker_carriers: dict[str, list[int]] = defaultdict(list)
        for idx in arr:
            for m in self.ws.markers[idx]:
                marker_carriers[m].append(int(idx))

        dups = [(m, cs) for m, cs in marker_carriers.items() if len(cs) >= 2]
        dups.sort(key=lambda kv: (-len(kv[1]), kv[0]))

        rows = []
        for m, cs in dups[:limit]:
            carriers = []
            for idx in cs:
                pos = idx_to_pos[idx]
                tnf_z = float((stats["clr_dists"][pos] - stats["clr_med"]) / stats["clr_mad"])
                d_dev = float(stats["log2_depths"][pos] - stats["log2_depth_med"])
                carriers.append({
                    "contig": str(self.ws.names[idx]),
                    "len": int(self.ws.lengths[idx]),
                    "gc": round(float(self.ws.gc[idx]), 4),
                    "depth": round(float(self.ws.mean_depth[idx]), 2),
                    "depth_log2_dev": round(d_dev, 2),
                    "tnf_z": round(tnf_z, 2),
                    "tax": self._tax_str(idx, "genus"),
                    "n_markers_on_contig": len(self.ws.markers[idx]),
                })
            rows.append({"marker": m, "n_copies": len(cs), "carriers": carriers})

        return {
            "bin_id": bin_id,
            "n_duplicated_markers": len(dups),
            "shown": len(rows),
            "duplicated_markers": rows,
        }

    def find_outlier_contigs(self, bin_id: str, metric: str = "joint", top_n: int = 25) -> dict:
        """Rank anomalous contigs in bin_id using robust length-weighted z-scores."""
        arr = self._get_bin_arr(bin_id)
        if len(arr) < 3:
            return {"bin_id": bin_id, "note": "Too few contigs"}

        stats = self.ws.bin_centroid_and_dispersion(arr)
        tnf_z = (stats["clr_dists"] - stats["clr_med"]) / stats["clr_mad"]
        gc_z = np.abs(self.ws.gc[arr] - stats["gc_med"]) / stats["gc_mad"]
        depth_z = np.abs(stats["log2_depths"] - stats["log2_depth_med"]) / stats["log2_depth_mad"]

        if metric == "tnf":
            score = tnf_z
        elif metric == "gc":
            score = gc_z
        elif metric == "depth":
            score = depth_z
        else:
            score = np.sqrt(np.clip(tnf_z, 0, None) ** 2 + 0.5 * gc_z ** 2 + 0.8 * depth_z ** 2)

        qs = np.quantile(score, [0.5, 0.75, 0.9, 0.95, 0.99, 1.0])
        order = np.argsort(-score)

        # Also register convenience outlier groups at z>2.5, z>3.5, and stealth_tail
        for thresh, tag in [(2.5, "z2.5"), (3.5, "z3.5")]:
            mask = score >= thresh
            if mask.any():
                self.named_groups[f"outliers:{metric}:{tag}"] = set(int(x) for x in arr[mask])

        # Register multi-signal stealth_tail (immune to backbone length-weighting masking!)
        m_cur = self.ws.compute_metrics(arr)
        dom_fam = m_cur.dominant_lineage.get("family", "")
        dom_phy = m_cur.dominant_lineage.get("phylum", "")
        fam_pur = m_cur.purity_by_rank.get("family", 0.0)
        phy_pur = m_cur.purity_by_rank.get("phylum", 0.0)
        clr_thresh = max(stats["clr_med"] + 3.2 * stats["clr_mad"], 6.2)
        cos_sims = self.ws.tnf_norm[arr] @ stats["c_norm"]
        stealth_idx: set[int] = set()
        for pos_i in range(len(arr)):
            idx_i = int(arr[pos_i])
            c_dist = float(stats["clr_dists"][pos_i])
            c_cos = float(cos_sims[pos_i])
            d_dev = abs(float(stats["log2_depths"][pos_i] - stats["log2_depth_med"]))
            g_dev = abs(float(self.ws.gc[idx_i] - stats["gc_med"]))
            strong_comp = (c_dist >= clr_thresh and (c_cos < 0.92 or g_dev >= 0.04 or d_dev >= 0.7))
            strong_depth_gc = (d_dev >= 1.3 and (g_dev >= 0.03 or c_dist >= stats["clr_med"] + 2.2 * stats["clr_mad"]))
            strong_gc = (g_dev >= 0.075 and c_dist >= stats["clr_med"] + 2.0 * stats["clr_mad"])
            tax_corr = False
            tax_i = self.ws.taxonomy[idx_i]
            if tax_i is not None and m_cur.classified_bp_frac >= 0.25:
                if dom_phy and phy_pur >= 0.70 and tax_i[1] and tax_i[1] != dom_phy:
                    if g_dev >= 0.025 or d_dev >= 0.5 or c_dist >= stats["clr_med"] + 1.8 * stats["clr_mad"]:
                        tax_corr = True
                elif dom_fam and fam_pur >= 0.65 and tax_i[4] and tax_i[4] != dom_fam:
                    if g_dev >= 0.035 or d_dev >= 0.65 or c_dist >= stats["clr_med"] + 2.2 * stats["clr_mad"]:
                        tax_corr = True
            if strong_comp or strong_depth_gc or strong_gc or tax_corr:
                stealth_idx.add(idx_i)
        if stealth_idx:
            self.named_groups["outliers:stealth_tail"] = stealth_idx

        top_list = []
        for pos in order[:top_n]:
            idx = int(arr[pos])
            top_list.append({
                "contig": str(self.ws.names[idx]),
                "score": round(float(score[pos]), 2),
                "tnf_z": round(float(tnf_z[pos]), 2),
                "gc_z": round(float(gc_z[pos]), 2),
                "depth_z": round(float(depth_z[pos]), 2),
                "len": int(self.ws.lengths[idx]),
                "gc": round(float(self.ws.gc[idx]), 4),
                "depth": round(float(self.ws.mean_depth[idx]), 2),
                "n_markers": len(self.ws.markers[idx]),
                "tax": self._tax_str(idx, "genus"),
            })

        return {
            "bin_id": bin_id,
            "metric": metric,
            "quantiles": {
                k: round(float(v), 2) for k, v in zip(["p50", "p75", "p90", "p95", "p99", "max"], qs)
            },
            "n_ge_2.5": int(np.sum(score >= 2.5)),
            "bp_ge_2.5": int(self.ws.lengths[arr[score >= 2.5]].sum()),
            "n_ge_3.5": int(np.sum(score >= 3.5)),
            "bp_ge_3.5": int(self.ws.lengths[arr[score >= 3.5]].sum()),
            "n_stealth_tail": len(stealth_idx),
            "bp_stealth_tail": int(self.ws.lengths[list(stealth_idx)].sum()) if stealth_idx else 0,
            "registered_groups": [
                g for g in [f"outliers:{metric}:z2.5", f"outliers:{metric}:z3.5", "outliers:stealth_tail"]
                if g in self.named_groups
            ],
            "top_outliers": top_list,
        }

    def select_contigs(
        self,
        bin_id: str,
        group_name: str,
        base_group: Optional[str] = None,
        union_groups: Optional[list[str]] = None,
        subtract_groups: Optional[list[str]] = None,
        min_tnf_z: Optional[float] = None,
        max_tnf_z: Optional[float] = None,
        min_gc: Optional[float] = None,
        max_gc: Optional[float] = None,
        min_depth: Optional[float] = None,
        max_depth: Optional[float] = None,
        min_depth_log2_dev: Optional[float] = None,
        min_len: Optional[int] = None,
        max_len: Optional[int] = None,
        taxonomy_rank: str = "family",
        include_taxa: Optional[list[str]] = None,
        exclude_taxa: Optional[list[str]] = None,
        exclude_unclassified: bool = False,
        only_if_marker_conflicts_with_complement: bool = False,
    ) -> dict:
        """Select a named contig group inside bin_id using explicit biological criteria."""
        bin_set = set(self.ws.bin_to_contigs.get(bin_id, set()))
        if not bin_set:
            return {"error": f"Unknown or empty bin: {bin_id}"}
        arr = np.fromiter(bin_set, dtype=np.int32)
        stats = self.ws.bin_centroid_and_dispersion(arr)
        idx_to_pos = {int(idx): pos for pos, idx in enumerate(arr)}

        # Starting set
        if base_group:
            selected = self._resolve_group_or_contigs(base_group) & bin_set
        else:
            selected = set(bin_set)

        if union_groups:
            for ug in union_groups:
                selected |= (self._resolve_group_or_contigs(ug) & bin_set)
        if subtract_groups:
            for sg in subtract_groups:
                selected -= self._resolve_group_or_contigs(sg)

        r_i = RANK_IDX.get(taxonomy_rank, 4)
        inc_set = set(include_taxa) if include_taxa else None
        exc_set = set(exclude_taxa) if exclude_taxa else None

        filtered: set[int] = set()
        for idx in selected:
            pos = idx_to_pos[idx]
            tz = float((stats["clr_dists"][pos] - stats["clr_med"]) / stats["clr_mad"])
            if min_tnf_z is not None and tz < min_tnf_z:
                continue
            if max_tnf_z is not None and tz > max_tnf_z:
                continue
            gc_val = float(self.ws.gc[idx])
            if min_gc is not None and gc_val < min_gc:
                continue
            if max_gc is not None and gc_val > max_gc:
                continue
            d_val = float(self.ws.mean_depth[idx])
            if min_depth is not None and d_val < min_depth:
                continue
            if max_depth is not None and d_val > max_depth:
                continue
            d_dev = abs(float(stats["log2_depths"][pos] - stats["log2_depth_med"]))
            if min_depth_log2_dev is not None and d_dev < min_depth_log2_dev:
                continue
            l_val = int(self.ws.lengths[idx])
            if min_len is not None and l_val < min_len:
                continue
            if max_len is not None and l_val > max_len:
                continue

            tax = self.ws.taxonomy[idx]
            tval = tax[r_i] if (tax is not None and tax[r_i]) else "Unclassified"
            if exclude_unclassified and tval == "Unclassified":
                continue
            if inc_set is not None and tval not in inc_set:
                continue
            if exc_set is not None and tval in exc_set:
                continue
            filtered.add(idx)

        if only_if_marker_conflicts_with_complement and filtered:
            comp_markers = self._marker_set(bin_set - filtered)
            filtered = {idx for idx in filtered if bool(set(self.ws.markers[idx]) & comp_markers)}

        full_name = f"sel:{group_name}" if not group_name.startswith("sel:") else group_name
        self.named_groups[full_name] = filtered
        comp_name = f"{full_name}:complement"
        complement = bin_set - filtered
        self.named_groups[comp_name] = complement

        return {
            "group": full_name,
            "complement_group": comp_name,
            "selected_metrics": self.ws.compute_metrics(filtered).to_compact_dict(),
            "complement_metrics": self.ws.compute_metrics(complement).to_compact_dict(),
        }

    def refine_partition_by_centroid(
        self,
        bin_id: str,
        seed_groups: list[str],
        use_depth: bool = True,
        max_assign_z: Optional[float] = None,
        min_margin: float = 0.0,
    ) -> dict:
        """Assign ALL contigs in bin_id (including unclassified ones) to nearest seed centroid.

        Uses length-weighted CLR-TNF + GC (+ optional log2-depth) centroids of each seed group.
        Ideal for cleanly separating chimeric bins where only a subset of contigs have taxonomy!
        """
        if len(seed_groups) < 2:
            return {"error": "Provide at least 2 seed_groups to partition."}
        bin_set = set(self.ws.bin_to_contigs.get(bin_id, set()))
        if not bin_set:
            return {"error": f"Unknown or empty bin: {bin_id}"}
        arr = np.fromiter(bin_set, dtype=np.int32)

        # Build bin-standardized features
        tnf_c = self.ws.tnf_clr[arr].astype(np.float64)
        # Standardize CLR features across the bin so TNF & GC & depth are comparable
        tnf_scale = max(float(np.std(tnf_c)), 1e-4)
        gc_v = self.ws.gc[arr].astype(np.float64)[:, None]
        gc_scale = max(float(np.std(gc_v)), 0.01)
        l2d = self.ws.log_depths[arr].astype(np.float64)
        d_scale = np.std(l2d, axis=0, keepdims=True)
        d_scale[d_scale < 0.15] = 0.15

        # Feature vector per contig (weights: TNF CLR dominates, GC & depth reinforce)
        if use_depth:
            feats = np.hstack([
                tnf_c / (tnf_scale * math.sqrt(136.0)) * 2.5,
                (gc_v - gc_v.mean()) / gc_scale * 1.0,
                (l2d - l2d.mean(axis=0, keepdims=True)) / d_scale * 1.2,
            ])
        else:
            feats = np.hstack([
                tnf_c / (tnf_scale * math.sqrt(136.0)) * 2.5,
                (gc_v - gc_v.mean()) / gc_scale * 1.0,
            ])

        idx_to_pos = {int(idx): pos for pos, idx in enumerate(arr)}

        # Compute length-weighted seed centroids and dispersions
        centroids = []
        dispersions = []
        valid_seeds = []
        for sg in seed_groups:
            s_idx = self._resolve_group_or_contigs(sg) & bin_set
            if not s_idx:
                continue
            pos = np.array([idx_to_pos[i] for i in s_idx], dtype=np.int32)
            w = self.ws.lengths[arr[pos]].astype(np.float64)
            c = np.average(feats[pos], axis=0, weights=w)
            dists = np.linalg.norm(feats[pos] - c, axis=1)
            med = _weighted_quantile(dists, w, 0.5)
            mad = max(_weighted_quantile(np.abs(dists - med), w, 0.5) * 1.4826, 0.25)
            centroids.append(c)
            dispersions.append((med, mad))
            valid_seeds.append(sg)

        if len(valid_seeds) < 2:
            return {"error": "Fewer than 2 non-empty seed groups found in bin."}

        C = np.vstack(centroids)  # (K, D)
        # Distances (N, K)
        dists = np.linalg.norm(feats[:, None, :] - C[None, :, :], axis=2)
        order = np.argsort(dists, axis=1)
        best_k = order[:, 0]
        d_best = dists[np.arange(len(arr)), best_k]
        d_second = dists[np.arange(len(arr)), order[:, 1]]
        margins = d_second - d_best

        parts: list[set[int]] = [set() for _ in valid_seeds]
        unassigned: set[int] = set()
        for pos, idx in enumerate(arr):
            k = int(best_k[pos])
            med, mad = dispersions[k]
            z = (d_best[pos] - med) / mad
            if max_assign_z is not None and z > max_assign_z:
                unassigned.add(int(idx))
            elif margins[pos] < min_margin:
                unassigned.add(int(idx))
            else:
                parts[k].add(int(idx))

        out_parts = []
        for k, (sg, pset) in enumerate(zip(valid_seeds, parts)):
            pname = f"part:{k}"
            self.named_groups[pname] = pset
            out_parts.append({
                "group": pname,
                "seed": sg,
                "metrics": self.ws.compute_metrics(pset).to_compact_dict(),
            })

        self.named_groups["part:unassigned"] = unassigned
        return {
            "bin_id": bin_id,
            "partitions": out_parts,
            "unassigned": {
                "group": "part:unassigned",
                "n_contigs": len(unassigned),
                "total_bp": int(self.ws.lengths[list(unassigned)].sum()) if unassigned else 0,
            },
        }

    def inspect_binner_agreement(self, bin_id: str, top_n: int = 8) -> dict:
        """Show how other binners (when loaded in ensemble mode) partition bin_id."""
        if not self.ws.binner_votes:
            return {"bin_id": bin_id, "note": "Single-binner mode: no external binner votes loaded."}
        arr = self._get_bin_arr(bin_id)
        total_bp = int(self.ws.lengths[arr].sum())
        per_binner = {}
        for bname, votes in self.ws.binner_votes.items():
            sub_bins: dict[str, list[int]] = defaultdict(list)
            unbinned_bp = 0
            for idx in arr:
                vb = votes.get(int(idx))
                if vb:
                    sub_bins[vb].append(int(idx))
                else:
                    unbinned_bp += int(self.ws.lengths[idx])
            ordered = sorted(sub_bins.items(), key=lambda kv: -int(self.ws.lengths[kv[1]].sum()))
            entries = []
            for vb, idxs in ordered[:top_n]:
                bp = int(self.ws.lengths[idxs].sum())
                gname = f"binner:{bname}:{vb}"
                self.named_groups[gname] = set(idxs)
                m = self.ws.compute_metrics(idxs)
                entries.append({
                    "group": gname,
                    "binner_bin": vb,
                    "n_contigs": len(idxs),
                    "bp": bp,
                    "bp_frac": round(bp / max(total_bp, 1), 3),
                    "completeness": round(m.completeness, 2),
                    "contamination": round(m.contamination, 2),
                    "dominant_genus": m.dominant_lineage.get("genus", ""),
                })
            per_binner[bname] = {
                "n_binner_bins_overlapping": len(ordered),
                "unbinned_bp_frac": round(unbinned_bp / max(total_bp, 1), 3),
                "top_bins": entries,
            }
        return {"bin_id": bin_id, "binners": per_binner}

    # ------------------------------------------------------------------
    # Global Merge Tools (Phase 2)
    # ------------------------------------------------------------------

    def _ensure_bin_centroids(self):
        if self._bin_centroid_cache is not None:
            return
        cache = {}
        for bid, members in self.ws.bin_to_contigs.items():
            if not members:
                continue
            arr = np.fromiter(members, dtype=np.int32)
            bp = int(self.ws.lengths[arr].sum())
            if bp < 30000:
                continue
            w = self.ws.lengths[arr].astype(np.float64)
            c_norm = np.average(self.ws.tnf_norm[arr], axis=0, weights=w)
            cn = np.linalg.norm(c_norm)
            if cn > 0:
                c_norm = c_norm / cn
            c_clr = np.average(self.ws.tnf_clr[arr], axis=0, weights=w)
            gc_mean = float(np.average(self.ws.gc[arr], weights=w))
            l2d = _weighted_quantile(np.log2(np.clip(self.ws.mean_depth[arr], 0.0, None) + 1.0), w, 0.5)
            ms = self.ws.score_markers(arr)
            # Dominant family/genus
            fam_bp: dict[str, int] = defaultdict(int)
            gen_bp: dict[str, int] = defaultdict(int)
            for idx in arr:
                tax = self.ws.taxonomy[idx]
                if tax:
                    if tax[4]:
                        fam_bp[tax[4]] += int(self.ws.lengths[idx])
                    if tax[5]:
                        gen_bp[tax[5]] += int(self.ws.lengths[idx])
            cache[bid] = {
                "bp": bp,
                "n_contigs": len(arr),
                "c_norm": c_norm,
                "c_clr": c_clr,
                "gc": gc_mean,
                "l2d": l2d,
                "compl": ms["completeness"],
                "contam": ms["contamination"],
                "markers": self._marker_set(arr),
                "family": max(fam_bp.items(), key=lambda kv: kv[1])[0] if fam_bp else "",
                "genus": max(gen_bp.items(), key=lambda kv: kv[1])[0] if gen_bp else "",
            }
        self._bin_centroid_cache = cache

    def find_merge_candidates(self, bin_id: str, top_n: int = 8) -> dict:
        """Find other bins that may be split fragments of the same genome as bin_id."""
        if bin_id not in self.ws.bin_to_contigs:
            return {"error": f"Unknown bin: {bin_id}"}
        self._ensure_bin_centroids()
        info_a = self._bin_centroid_cache.get(bin_id)
        if not info_a:
            return {"bin_id": bin_id, "candidates": []}

        members_a = self.ws.bin_to_contigs[bin_id]
        scored = []
        for bid, info_b in self._bin_centroid_cache.items():
            if bid == bin_id or bid not in self.ws.bin_to_contigs:
                continue
            tnf_cos = float(np.dot(info_a["c_norm"], info_b["c_norm"]))
            clr_dist = float(np.linalg.norm(info_a["c_clr"] - info_b["c_clr"]))
            gc_diff = abs(info_a["gc"] - info_b["gc"])
            d_diff = abs(info_a["l2d"] - info_b["l2d"])
            same_gen = bool(info_a["genus"] and info_a["genus"] == info_b["genus"])
            shared = len(info_a["markers"] & info_b["markers"])
            # Also allow same-genus + near-identical depth chromid/megaplasmid matches (4-8% GC shift)
            is_chromid_match = (
                same_gen and d_diff <= 0.25 and shared == 0 and tnf_cos >= 0.85 and gc_diff <= 0.09
                and (info_b["compl"] < 15.0 or info_a["compl"] < 15.0)
            )
            if not is_chromid_match and (tnf_cos < 0.90 or gc_diff > 0.08):
                continue
            rank_score = (
                tnf_cos - 0.04 * clr_dist - 1.8 * gc_diff - 0.08 * d_diff - 0.015 * shared
                + (0.12 if same_gen else 0.0)
                + (0.18 if is_chromid_match else 0.0)
            )
            scored.append((rank_score, bid, tnf_cos, clr_dist, gc_diff, d_diff, shared, is_chromid_match))

        scored.sort(key=lambda x: -x[0])
        candidates = []
        for _, bid, tnf_cos, clr_dist, gc_diff, d_diff, shared, is_chromid in scored[:top_n]:
            info_b = self._bin_centroid_cache[bid]
            merged_ms = self.ws.score_markers(members_a | self.ws.bin_to_contigs[bid])
            # Optional binner co-occurrence check
            co_binners = 0
            if self.ws.binner_votes:
                for bname, votes in self.ws.binner_votes.items():
                    va = Counter(votes[i] for i in members_a if i in votes)
                    vb = Counter(votes[i] for i in self.ws.bin_to_contigs[bid] if i in votes)
                    if va and vb and va.most_common(1)[0][0] == vb.most_common(1)[0][0]:
                        co_binners += 1

            entry = {
                "candidate_bin": bid,
                "bp_b": info_b["bp"],
                "n_contigs_b": info_b["n_contigs"],
                "compl_b": round(info_b["compl"], 2),
                "contam_b": round(info_b["contam"], 2),
                "tnf_cos": round(tnf_cos, 4),
                "tnf_clr_dist": round(clr_dist, 3),
                "gc_diff": round(gc_diff, 4),
                "depth_log2_diff": round(d_diff, 3),
                "family_b": info_b["family"],
                "genus_b": info_b["genus"],
                "same_genus": bool(info_a["genus"] and info_a["genus"] == info_b["genus"]),
                "same_family": bool(info_a["family"] and info_a["family"] == info_b["family"]),
                "chromid_or_plasmid_match": is_chromid,
                "shared_markers": shared,
                "merged_compl": round(merged_ms["completeness"], 2),
                "merged_contam": round(merged_ms["contamination"], 2),
                "merged_bp": info_a["bp"] + info_b["bp"],
                "compl_gain_vs_best": round(merged_ms["completeness"] - max(info_a["compl"], info_b["compl"]), 2),
                "contam_delta_vs_sum": round(merged_ms["contamination"] - (info_a["contam"] + info_b["contam"]), 2),
            }
            if self.ws.binner_votes:
                entry["binner_cooccurrence"] = f"{co_binners}/{len(self.ws.binner_votes)}"
            candidates.append(entry)

        return {
            "bin_id": bin_id,
            "bin_a_summary": {
                "bp": info_a["bp"],
                "compl": round(info_a["compl"], 2),
                "contam": round(info_a["contam"], 2),
                "gc": round(info_a["gc"], 4),
                "family": info_a["family"],
                "genus": info_a["genus"],
            },
            "candidates": candidates,
        }

    # ------------------------------------------------------------------
    # Global Recruitment Tools (Phase 3)
    # ------------------------------------------------------------------

    def find_recruitment_candidates(
        self,
        bin_id: str,
        top_n: int = 50,
        max_tnf_z: float = 2.0,
        max_gc_diff: float = 0.04,
        max_depth_log2_dev: float = 0.8,
        min_contig_len: int = 1500,
    ) -> dict:
        """Scan all unbinned contigs for strong matches to bin_id's composition, depth, and missing markers."""
        if bin_id not in self.ws.bin_to_contigs:
            return {"error": f"Unknown bin: {bin_id}"}
        arr = self._get_bin_arr(bin_id)
        if len(arr) == 0:
            return {"error": f"Empty bin: {bin_id}"}

        unbinned_idx, unbinned_tnf_norm = self.ws.get_unbinned_index()
        if len(unbinned_idx) == 0:
            return {"bin_id": bin_id, "n_candidates": 0}

        stats = self.ws.bin_centroid_and_dispersion(arr)
        m_bin = self.ws.compute_metrics(arr)
        bin_markers = self._marker_set(arr)
        dom_fam = m_bin.dominant_lineage.get("family", "")
        dom_phy = m_bin.dominant_lineage.get("phylum", "")
        dom_gen = m_bin.dominant_lineage.get("genus", "")
        domain_wmap = self.ws._domain_marker_weights.get(m_bin.marker_domain, {})

        # Fast vectorized prefilter by cosine similarity + length + GC + depth
        cos_sims = unbinned_tnf_norm @ stats["c_norm"]
        gc_diffs = np.abs(self.ws.gc[unbinned_idx] - stats["gc_med"])
        l2d = np.log2(np.clip(self.ws.mean_depth[unbinned_idx], 0.0, None) + 1.0)
        d_devs = np.abs(l2d - stats["log2_depth_med"])
        lens = self.ws.lengths[unbinned_idx]

        pre_mask = (
            (lens >= min_contig_len)
            & (cos_sims >= 0.92)
            & (gc_diffs <= max_gc_diff)
            & (d_devs <= max_depth_log2_dev)
        )
        cand_pos = np.where(pre_mask)[0]
        if len(cand_pos) == 0:
            return {"bin_id": bin_id, "n_candidates": 0, "note": "No unbinned contigs passed prefilter."}

        cand_idx = unbinned_idx[cand_pos]
        clr_dists = np.linalg.norm(self.ws.tnf_clr[cand_idx] - stats["c_clr"], axis=1)
        tnf_zs = (clr_dists - stats["clr_med"]) / stats["clr_mad"]

        keep = tnf_zs <= max_tnf_z
        cand_pos = cand_pos[keep]
        cand_idx = cand_idx[keep]
        tnf_zs = tnf_zs[keep]
        clr_dists = clr_dists[keep]

        if len(cand_idx) == 0:
            return {"bin_id": bin_id, "n_candidates": 0, "note": "No unbinned contigs within max_tnf_z."}

        # Categorize candidates into clean selectable tiers
        missing_marker_clean: set[int] = set()
        strict_clean: set[int] = set()
        tax_confirmed: set[int] = set()
        moderate_clean: set[int] = set()
        binner_supported: set[int] = set()
        dom_sp = m_bin.dominant_lineage.get("species", "")
        high_genus_purity = m_bin.classified_bp_frac >= 0.30 and m_bin.purity_by_rank.get("genus", 0.0) >= 0.85

        # Precompute bin's majority binner labels if ensemble
        bin_binner_maj = {}
        if self.ws.binner_votes:
            for bname, votes in self.ws.binner_votes.items():
                vc = Counter(votes[i] for i in arr if i in votes)
                if vc:
                    top_b, top_c = vc.most_common(1)[0]
                    if top_c >= max(2, 0.3 * len(arr)):
                        bin_binner_maj[bname] = top_b

        scored_rows = []
        for pos_i, (u_pos, idx, tz) in enumerate(zip(cand_pos, cand_idx, tnf_zs)):
            idx = int(idx)
            c_markers = [mk for mk in self.ws.markers[idx] if mk in domain_wmap]
            new_m = [mk for mk in c_markers if mk not in bin_markers]
            dup_m = [mk for mk in c_markers if mk in bin_markers]

            tax = self.ws.taxonomy[idx]
            tax_conflict = False
            tax_match = False
            if tax is not None:
                if dom_phy and tax[1] and tax[1] != dom_phy:
                    tax_conflict = True
                elif dom_fam and tax[4] and tax[4] != dom_fam:
                    tax_conflict = True
                if (dom_gen and tax[5] == dom_gen) or (dom_fam and tax[4] == dom_fam):
                    tax_match = True

            n_binner_match = 0
            for bname, maj_b in bin_binner_maj.items():
                if self.ws.binner_votes[bname].get(idx) == maj_b:
                    n_binner_match += 1

            d_dev = float(d_devs[u_pos])
            gc_d = float(gc_diffs[u_pos])
            cs = float(cos_sims[u_pos])

            if not dup_m and not tax_conflict:
                if new_m and tz <= 1.4 and d_dev <= 0.45:
                    missing_marker_clean.add(idx)
                # In single-sample pooled-depth mode, keep strict recruitment ultra-tight to avoid sister strains
                if self.ws.n_samples == 1:
                    if tz <= 0.8 and d_dev <= 0.25 and gc_d <= 0.015 and cs >= 0.975 and self.ws.lengths[idx] >= 2000:
                        strict_clean.add(idx)
                else:
                    if tz <= 1.0 and d_dev <= 0.45 and gc_d <= 0.025 and cs >= 0.96:
                        strict_clean.add(idx)
                if high_genus_purity and tax is not None and ((dom_sp and tax[6] == dom_sp) or (dom_gen and tax[5] == dom_gen)) and tz <= 1.1 and d_dev <= 0.30 and gc_d <= 0.02 and cs >= 0.965:
                    tax_confirmed.add(idx)
                if tz <= 1.5 and d_dev <= 0.55 and gc_d <= 0.03 and cs >= 0.945:
                    moderate_clean.add(idx)
                if n_binner_match >= 1 and tz <= 1.8 and d_dev <= 0.7:
                    binner_supported.add(idx)

            priority = (3.0 * len(new_m) - 4.0 * len(dup_m) + 1.5 * n_binner_match
                        + (1.0 if tax_match else 0.0) - (3.0 if tax_conflict else 0.0)
                        - tz - d_dev)
            scored_rows.append((priority, idx, cs, float(tz), gc_d, d_dev, new_m, dup_m, tax_conflict, n_binner_match))

        # Register named groups
        registered = {}
        for gname, gset in [
            ("recruit:missing_markers", missing_marker_clean),
            ("recruit:strict", strict_clean),
            ("recruit:tax_confirmed", tax_confirmed),
            ("recruit:moderate", moderate_clean),
            ("recruit:binner_supported", binner_supported),
        ]:
            if gset:
                self.named_groups[gname] = gset
                after_m = self.ws.score_markers(set(arr.tolist()) | gset)
                registered[gname] = {
                    "n_contigs": len(gset),
                    "bp": int(self.ws.lengths[list(gset)].sum()),
                    "predicted_compl": round(after_m["completeness"], 2),
                    "predicted_contam": round(after_m["contamination"], 2),
                    "compl_gain": round(after_m["completeness"] - m_bin.completeness, 2),
                    "contam_delta": round(after_m["contamination"] - m_bin.contamination, 2),
                }

        scored_rows.sort(key=lambda x: -x[0])
        top_contigs = []
        for _, idx, cs, tz, gc_d, d_dev, new_m, dup_m, tax_conflict, nb in scored_rows[:top_n]:
            top_contigs.append({
                "contig": str(self.ws.names[idx]),
                "len": int(self.ws.lengths[idx]),
                "tnf_cos": round(cs, 4),
                "tnf_z": round(tz, 2),
                "gc_diff": round(gc_d, 4),
                "depth_log2_dev": round(d_dev, 2),
                "new_markers": new_m,
                "dup_markers": dup_m,
                "tax": self._tax_str(idx, "genus"),
                "tax_conflict": tax_conflict,
                "binner_matches": nb,
            })

        return {
            "bin_id": bin_id,
            "current": {
                "bp": m_bin.total_bp,
                "compl": round(m_bin.completeness, 2),
                "contam": round(m_bin.contamination, 2),
                "gc": round(m_bin.gc_mean, 4),
                "depth_med": round(m_bin.depth_median, 2),
            },
            "n_candidates_passed": len(cand_idx),
            "tier_summaries": registered,
            "top_candidates": top_contigs[:25],
        }

    # ------------------------------------------------------------------
    # Preview Tools (Dry-Run Before Committing)
    # ------------------------------------------------------------------

    def preview_remove(self, bin_id: str, group_or_contigs: str | list[str]) -> dict:
        cur = set(self.ws.bin_to_contigs.get(bin_id, set()))
        if not cur:
            return {"error": f"Unknown bin: {bin_id}"}
        rem = self._resolve_group_or_contigs(group_or_contigs) & cur
        remaining = cur - rem
        return {
            "bin_id": bin_id,
            "n_removed": len(rem),
            "bp_removed": int(self.ws.lengths[list(rem)].sum()) if rem else 0,
            "before": self.ws.compute_metrics(cur).to_compact_dict(),
            "after": self.ws.compute_metrics(remaining).to_compact_dict(),
        }

    def preview_split(self, bin_id: str, groups: list[str], drop_unassigned: bool = True) -> dict:
        cur = set(self.ws.bin_to_contigs.get(bin_id, set()))
        if not cur:
            return {"error": f"Unknown bin: {bin_id}"}
        claimed: set[int] = set()
        daughters = []
        for g in groups:
            gset = (self._resolve_group_or_contigs(g) & cur) - claimed
            if gset:
                claimed |= gset
                daughters.append({"group": g, "metrics": self.ws.compute_metrics(gset).to_compact_dict()})
        rem = cur - claimed
        if rem and not drop_unassigned:
            daughters.append({"group": "remainder", "metrics": self.ws.compute_metrics(rem).to_compact_dict()})
        return {
            "bin_id": bin_id,
            "before": self.ws.compute_metrics(cur).to_compact_dict(),
            "daughters": daughters,
            "unassigned_dropped": {
                "n_contigs": len(rem) if drop_unassigned else 0,
                "total_bp": int(self.ws.lengths[list(rem)].sum()) if (rem and drop_unassigned) else 0,
            },
        }

    def preview_merge(self, bin_ids: list[str]) -> dict:
        valid = [b for b in bin_ids if b in self.ws.bin_to_contigs]
        if len(valid) < 2:
            return {"error": f"Need >=2 valid bins, got {valid}"}
        union: set[int] = set()
        before = {}
        for b in valid:
            union |= self.ws.bin_to_contigs[b]
            before[b] = self.ws.compute_metrics(self.ws.bin_to_contigs[b]).to_compact_dict()
        return {
            "bin_ids": valid,
            "before": before,
            "after": self.ws.compute_metrics(union).to_compact_dict(),
        }

    def preview_recruit(self, bin_id: str, group_or_contigs: str | list[str]) -> dict:
        cur = set(self.ws.bin_to_contigs.get(bin_id, set()))
        if not cur:
            return {"error": f"Unknown bin: {bin_id}"}
        cands = self._resolve_group_or_contigs(group_or_contigs)
        eligible = {i for i in cands if i not in self.ws.contig_to_bin}
        return {
            "bin_id": bin_id,
            "n_recruited": len(eligible),
            "bp_recruited": int(self.ws.lengths[list(eligible)].sum()) if eligible else 0,
            "before": self.ws.compute_metrics(cur).to_compact_dict(),
            "after": self.ws.compute_metrics(cur | eligible).to_compact_dict(),
        }

    # ------------------------------------------------------------------
    # Transactional Mutation Tools (Explicitly Invoked by the LLM)
    # ------------------------------------------------------------------

    def remove_contigs(self, bin_id: str, group_or_contigs: str | list[str], reason: str) -> dict:
        idxs = self._resolve_group_or_contigs(group_or_contigs)
        res = self.ws.apply_remove(bin_id, idxs, reason=reason)
        self._bin_centroid_cache = None
        return res

    def split_bin(
        self,
        bin_id: str,
        groups: list[str],
        reason: str,
        drop_unassigned: bool = True,
    ) -> dict:
        resolved = [(g, self._resolve_group_or_contigs(g)) for g in groups]
        res = self.ws.apply_split(bin_id, resolved, drop_unassigned=drop_unassigned, reason=reason)
        self._bin_centroid_cache = None
        return res

    def merge_bins(self, bin_ids: list[str], reason: str) -> dict:
        res = self.ws.apply_merge(bin_ids, reason=reason)
        self._bin_centroid_cache = None
        return res

    def recruit_contigs(self, bin_id: str, group_or_contigs: str | list[str], reason: str) -> dict:
        idxs = self._resolve_group_or_contigs(group_or_contigs)
        res = self.ws.apply_recruit(bin_id, idxs, reason=reason)
        self._bin_centroid_cache = None
        return res

    def create_bin(self, new_bin_id: str, group_or_contigs: str | list[str], reason: str) -> dict:
        idxs = self._resolve_group_or_contigs(group_or_contigs)
        res = self.ws.apply_create_bin(new_bin_id, idxs, only_unbinned=True, reason=reason)
        self._bin_centroid_cache = None
        return res

    def check_candidate_overlap(self, group_or_contigs: str | list[str]) -> dict:
        """Check overlap of an unbinned candidate group against existing bins (by contigs, TNF, and markers)."""
        idxs = self._resolve_group_or_contigs(group_or_contigs)
        unbinned = {i for i in idxs if i not in self.ws.contig_to_bin}
        already = idxs - unbinned
        overlap_bins: dict[str, int] = defaultdict(int)
        for i in already:
            overlap_bins[self.ws.contig_to_bin[i]] += int(self.ws.lengths[i])

        cand_m = self.ws.compute_metrics(unbinned)
        # Also check nearest existing bins by TNF/GC/depth to catch duplicate strains or fragments
        self._ensure_bin_centroids()
        nearest = []
        if unbinned:
            u_arr = np.fromiter(unbinned, dtype=np.int32)
            w = self.ws.lengths[u_arr].astype(np.float64)
            c_norm = np.average(self.ws.tnf_norm[u_arr], axis=0, weights=w)
            cn = np.linalg.norm(c_norm)
            if cn > 0:
                c_norm = c_norm / cn
            gc_u = float(np.average(self.ws.gc[u_arr], weights=w))
            u_markers = self._marker_set(u_arr)
            for bid, info in (self._bin_centroid_cache or {}).items():
                if bid not in self.ws.bin_to_contigs:
                    continue
                cos = float(np.dot(c_norm, info["c_norm"]))
                if cos >= 0.94:
                    shared = len(u_markers & info["markers"])
                    nearest.append((cos, bid, info, shared))
            nearest.sort(key=lambda x: -x[0])

        return {
            "total_contigs": len(idxs),
            "unbinned_contigs": len(unbinned),
            "unbinned_bp": cand_m.total_bp,
            "already_binned_contigs": len(already),
            "already_binned_bp_by_bin": dict(sorted(overlap_bins.items(), key=lambda kv: -kv[1])[:5]),
            "unbinned_metrics": cand_m.to_compact_dict(),
            "nearest_existing_bins": [
                {
                    "bin_id": bid,
                    "tnf_cos": round(cos, 4),
                    "gc_diff": round(abs(gc_u - info["gc"]), 4),
                    "compl_existing": round(info["compl"], 2),
                    "contam_existing": round(info["contam"], 2),
                    "shared_markers": shared,
                    "genus_existing": info["genus"],
                }
                for cos, bid, info, shared in nearest[:5]
            ],
        }

    def rollback(self, snapshot_id: str) -> dict:
        ok = self.ws.rollback(snapshot_id)
        self._bin_centroid_cache = None
        return {"rolled_back": ok, "snapshot_id": snapshot_id}

    def finish(self, verdict: str, summary: str) -> dict:
        self.finished = True
        self.finish_payload = {"verdict": verdict, "summary": summary}
        return {"status": "finished", "verdict": verdict}

    # ------------------------------------------------------------------
    # Dispatcher & Anthropic Tool Schemas
    # ------------------------------------------------------------------

    def dispatch(self, name: str, args: dict[str, Any]) -> dict:
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name in ("dispatch", "get_anthropic_tools"):
            return {"error": f"Unknown tool: {name}"}
        try:
            return fn(**args)
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def get_anthropic_tools(self) -> list[dict]:
        """Return native Anthropic Messages API tool definitions for the active phase."""
        all_defs = _ANTHROPIC_TOOL_SCHEMAS
        if self.phase == "purify_split":
            names = [
                "inspect_bin",
                "analyze_bin_structure",
                "inspect_taxonomy_groups",
                "inspect_duplicated_markers",
                "find_outlier_contigs",
                "select_contigs",
                "refine_partition_by_centroid",
                "preview_remove",
                "preview_split",
                "remove_contigs",
                "split_bin",
                "rollback",
                "finish",
            ]
            if self.ws.binner_votes:
                names.insert(7, "inspect_binner_agreement")
        elif self.phase == "merge":
            names = [
                "inspect_bin",
                "find_merge_candidates",
                "preview_merge",
                "merge_bins",
                "rollback",
                "finish",
            ]
        elif self.phase == "recruit":
            names = [
                "inspect_bin",
                "find_recruitment_candidates",
                "preview_recruit",
                "recruit_contigs",
                "rollback",
                "finish",
            ]
        elif self.phase == "rescue":
            names = [
                "check_candidate_overlap",
                "inspect_bin",
                "create_bin",
                "preview_merge",
                "merge_bins",
                "rollback",
                "finish",
            ]
        else:
            names = list(all_defs.keys())
            if not self.ws.binner_votes and "inspect_binner_agreement" in names:
                names.remove("inspect_binner_agreement")

        tools = [dict(all_defs[n]) for n in names]
        # Add prompt caching breakpoint on the last tool definition
        if tools:
            tools[-1] = {**tools[-1], "cache_control": {"type": "ephemeral"}}
        return tools


# ---------------------------------------------------------------------------
# Native Anthropic Tool Schemas
# ---------------------------------------------------------------------------

_ANTHROPIC_TOOL_SCHEMAS: dict[str, dict] = {
    "inspect_bin": {
        "name": "inspect_bin",
        "description": "Inspect full observable metrics of a bin: CheckM completeness/contamination, duplicated markers, GC/TNF/depth coherence, taxonomic purity & top clades, diagnostic flags.",
        "input_schema": {
            "type": "object",
            "properties": {"bin_id": {"type": "string"}},
            "required": ["bin_id"],
        },
    },
    "analyze_bin_structure": {
        "name": "analyze_bin_structure",
        "description": "Unsupervised clustering inside a bin in 'joint' (TNF+GC+depth), 'tnf', 'depth', or 'gc_depth' space using 'gmm' (default, handles unequal cluster sizes & reports 1-vs-k BIC gain!) or 'kmeans'. Returns silhouette scores, BIC gain vs unimodal, per-cluster completeness/contamination/taxonomy/GC/depth, pairwise shared markers, and registers selectable group names (sub:...).",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "feature_space": {"type": "string", "enum": ["joint", "tnf", "depth", "gc_depth"], "default": "joint"},
                "method": {"type": "string", "enum": ["gmm", "kmeans"], "default": "gmm"},
                "k": {"type": "integer", "description": "Optional fixed k (2..6). Omit to auto-select best silhouette."},
                "max_k": {"type": "integer", "default": 4},
            },
            "required": ["bin_id"],
        },
    },
    "inspect_taxonomy_groups": {
        "name": "inspect_taxonomy_groups",
        "description": "Break down a bin by Kraken2 taxonomy at phylum/class/order/family/genus/species. For each taxon, reports bp, CheckM completeness/contamination, GC diff, depth log2 diff, TNF z-score vs dominant taxon, and shared markers. Registers selectable group names (tax:...).",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "rank": {"type": "string", "enum": ["phylum", "class", "order", "family", "genus", "species"], "default": "genus"},
                "top_n": {"type": "integer", "default": 12},
            },
            "required": ["bin_id"],
        },
    },
    "inspect_duplicated_markers": {
        "name": "inspect_duplicated_markers",
        "description": "List duplicated CheckM single-copy markers in a bin and compare their carrier contigs (length, GC, depth, TNF z-score, taxonomy).",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["bin_id"],
        },
    },
    "find_outlier_contigs": {
        "name": "find_outlier_contigs",
        "description": "Rank anomalous contigs inside a bin by robust z-score ('joint', 'tnf', 'gc', or 'depth'). Reports score quantiles and registers outlier groups at z>=2.5 and z>=3.5.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "metric": {"type": "string", "enum": ["joint", "tnf", "gc", "depth"], "default": "joint"},
                "top_n": {"type": "integer", "default": 25},
            },
            "required": ["bin_id"],
        },
    },
    "select_contigs": {
        "name": "select_contigs",
        "description": "Compose a named contig selection (sel:<group_name> and sel:<group_name>:complement) inside a bin by combining groups and/or quantitative thresholds (TNF z-score, GC, depth, length, taxonomy). Returns full metrics of both selection and complement.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "group_name": {"type": "string"},
                "base_group": {"type": "string"},
                "union_groups": {"type": "array", "items": {"type": "string"}},
                "subtract_groups": {"type": "array", "items": {"type": "string"}},
                "min_tnf_z": {"type": "number"},
                "max_tnf_z": {"type": "number"},
                "min_gc": {"type": "number"},
                "max_gc": {"type": "number"},
                "min_depth": {"type": "number"},
                "max_depth": {"type": "number"},
                "min_depth_log2_dev": {"type": "number"},
                "min_len": {"type": "integer"},
                "max_len": {"type": "integer"},
                "taxonomy_rank": {"type": "string", "enum": ["domain", "phylum", "class", "order", "family", "genus", "species"], "default": "family"},
                "include_taxa": {"type": "array", "items": {"type": "string"}},
                "exclude_taxa": {"type": "array", "items": {"type": "string"}},
                "exclude_unclassified": {"type": "boolean", "default": False},
                "only_if_marker_conflicts_with_complement": {"type": "boolean", "default": False},
            },
            "required": ["bin_id", "group_name"],
        },
    },
    "refine_partition_by_centroid": {
        "name": "refine_partition_by_centroid",
        "description": "Given 2+ seed groups (e.g. two taxa or subclusters), assign ALL contigs in the bin (including unclassified ones!) to their nearest length-weighted TNF+GC+depth centroid. Registers part:0, part:1, ... and part:unassigned with exact completeness/contamination.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "seed_groups": {"type": "array", "items": {"type": "string"}},
                "use_depth": {"type": "boolean", "default": True},
                "max_assign_z": {"type": "number", "description": "Optional max z-distance to nearest seed; farther contigs go to part:unassigned."},
                "min_margin": {"type": "number", "default": 0.0, "description": "Optional min distance margin between best and 2nd-best seed."},
            },
            "required": ["bin_id", "seed_groups"],
        },
    },
    "inspect_binner_agreement": {
        "name": "inspect_binner_agreement",
        "description": "Compare how other binning algorithms partitioned the contigs of this bin (ensemble mode only). Registers selectable binner:<tool>:<bin_id> groups.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "top_n": {"type": "integer", "default": 8},
            },
            "required": ["bin_id"],
        },
    },
    "preview_remove": {
        "name": "preview_remove",
        "description": "Dry-run removing a named group or contig list from bin_id, returning exact before/after metrics.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "group_or_contigs": {
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]
                },
            },
            "required": ["bin_id", "group_or_contigs"],
        },
    },
    "preview_split": {
        "name": "preview_split",
        "description": "Dry-run splitting bin_id into 2+ named groups, returning exact metrics of every daughter bin.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "groups": {"type": "array", "items": {"type": "string"}},
                "drop_unassigned": {"type": "boolean", "default": True},
            },
            "required": ["bin_id", "groups"],
        },
    },
    "remove_contigs": {
        "name": "remove_contigs",
        "description": "Commit removal of a named group or contig list from bin_id (moves them to unbinned pool). Returns before/after metrics and a snapshot_id for rollback.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "group_or_contigs": {
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]
                },
                "reason": {"type": "string"},
            },
            "required": ["bin_id", "group_or_contigs", "reason"],
        },
    },
    "split_bin": {
        "name": "split_bin",
        "description": "Commit splitting bin_id into 2+ clean daughter bins. Returns daughter bin IDs, metrics, and a snapshot_id for rollback.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "groups": {"type": "array", "items": {"type": "string"}},
                "drop_unassigned": {"type": "boolean", "default": True},
                "reason": {"type": "string"},
            },
            "required": ["bin_id", "groups", "reason"],
        },
    },
    "find_merge_candidates": {
        "name": "find_merge_candidates",
        "description": "Find other bins that may be over-split fragments of the same genome, with TNF similarity, GC/depth diffs, taxonomy match, marker overlap, and exact predicted post-merge completeness & contamination.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "top_n": {"type": "integer", "default": 8},
            },
            "required": ["bin_id"],
        },
    },
    "preview_merge": {
        "name": "preview_merge",
        "description": "Dry-run merging 2+ bins, returning exact before and after metrics.",
        "input_schema": {
            "type": "object",
            "properties": {"bin_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["bin_ids"],
        },
    },
    "merge_bins": {
        "name": "merge_bins",
        "description": "Commit merging 2+ bins into a single bin. Returns merged metrics and a snapshot_id for rollback.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_ids": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string"},
            },
            "required": ["bin_ids", "reason"],
        },
    },
    "find_recruitment_candidates": {
        "name": "find_recruitment_candidates",
        "description": "Scan unbinned contigs for close matches to bin_id's TNF, GC, depth, taxonomy, and missing CheckM markers. Registers recruit:missing_markers, recruit:strict, recruit:moderate, recruit:binner_supported.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "top_n": {"type": "integer", "default": 50},
                "max_tnf_z": {"type": "number", "default": 2.0},
                "max_gc_diff": {"type": "number", "default": 0.04},
                "max_depth_log2_dev": {"type": "number", "default": 0.8},
                "min_contig_len": {"type": "integer", "default": 1500},
            },
            "required": ["bin_id"],
        },
    },
    "preview_recruit": {
        "name": "preview_recruit",
        "description": "Dry-run recruiting unbinned contigs (group name or list of contig IDs) into bin_id.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "group_or_contigs": {
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]
                },
            },
            "required": ["bin_id", "group_or_contigs"],
        },
    },
    "recruit_contigs": {
        "name": "recruit_contigs",
        "description": "Commit recruiting unbinned contigs into bin_id. Returns before/after metrics and snapshot_id.",
        "input_schema": {
            "type": "object",
            "properties": {
                "bin_id": {"type": "string"},
                "group_or_contigs": {
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]
                },
                "reason": {"type": "string"},
            },
            "required": ["bin_id", "group_or_contigs", "reason"],
        },
    },
    "create_bin": {
        "name": "create_bin",
        "description": "Create a new MAG bin from unbinned contigs in a candidate group. Returns new bin metrics and snapshot_id.",
        "input_schema": {
            "type": "object",
            "properties": {
                "new_bin_id": {"type": "string"},
                "group_or_contigs": {
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]
                },
                "reason": {"type": "string"},
            },
            "required": ["new_bin_id", "group_or_contigs", "reason"],
        },
    },
    "check_candidate_overlap": {
        "name": "check_candidate_overlap",
        "description": "Inspect an unbinned candidate genome's quality (completeness, contamination, purity, coherence) and check overlap/similarity against all existing bins.",
        "input_schema": {
            "type": "object",
            "properties": {
                "group_or_contigs": {
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]
                },
            },
            "required": ["group_or_contigs"],
        },
    },
    "rollback": {
        "name": "rollback",
        "description": "Undo a previous committed edit back to snapshot_id if verification shows degraded quality.",
        "input_schema": {
            "type": "object",
            "properties": {"snapshot_id": {"type": "string"}},
            "required": ["snapshot_id"],
        },
    },
    "finish": {
        "name": "finish",
        "description": "End the refinement session for this target and record your final verdict and concise summary.",
        "input_schema": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["clean_keep", "decontaminated", "split", "merged", "recruited", "no_safe_action"],
                },
                "summary": {"type": "string"},
            },
            "required": ["verdict", "summary"],
        },
    },
}
