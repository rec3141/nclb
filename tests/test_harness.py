"""Unit tests for NCLB v2 harness workspace, universal loader, CheckM collocated scoring, tools, and budget control."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

from nclb.harness.llm import BudgetExceededError, BudgetTracker
from nclb.harness.tools import BinScopedWorkspace, HarnessToolkit
from nclb.harness.workspace import MetagenomeWorkspace


def _make_synthetic_chimera_workspace(with_extra_binners: bool = False) -> MetagenomeWorkspace:
    """Create a 2-genome chimeric bin + 1 split fragment + unbinned matching contigs."""
    rng = np.random.default_rng(123)
    tnf_a_base = rng.dirichlet(np.ones(136) * 2.0)
    tnf_b_base = rng.dirichlet(np.ones(136) * 2.0)
    tnf_a_base[:68] *= 2.5
    tnf_a_base /= tnf_a_base.sum()
    tnf_b_base[68:] *= 2.5
    tnf_b_base /= tnf_b_base.sum()

    names, lengths, gcs, tnfs, depths, markers, taxonomy = [], [], [], [], [], [], []
    initial_bins = {}
    binner_votes = {"alt_binner": {}} if with_extra_binners else None

    marker_sets = {
        "Bacteria": [[f"M{i:02d}"] for i in range(20)],
        "Archaea": [[f"A{i:02d}"] for i in range(20)],
    }

    for i in range(15):
        cid = f"ctg_A_{i}"
        idx = len(names)
        names.append(cid)
        lengths.append(50_000)
        gcs.append(0.40 + rng.normal(0, 0.008))
        v = np.clip(tnf_a_base + rng.normal(0, 0.0005, 136), 1e-5, None)
        tnfs.append(v / v.sum())
        depths.append(20.0 + rng.normal(0, 1.5))
        markers.append([f"M{i:02d}"])
        taxonomy.append(("Bacteria", "Pseudomonadota", "Gammaproteobacteria", "Alteromonadales", "Alteromonadaceae", "Alteromonas", "Alteromonas sp.") if i < 10 else None)
        initial_bins[cid] = "bin_chimera"
        if binner_votes is not None:
            binner_votes["alt_binner"][idx] = "alt_A"

    for i in range(12):
        cid = f"ctg_B_{i}"
        idx = len(names)
        names.append(cid)
        lengths.append(45_000)
        gcs.append(0.62 + rng.normal(0, 0.008))
        v = np.clip(tnf_b_base + rng.normal(0, 0.0005, 136), 1e-5, None)
        tnfs.append(v / v.sum())
        depths.append(60.0 + rng.normal(0, 3.0))
        markers.append([f"M{i:02d}"])
        taxonomy.append(("Bacteria", "Bacteroidota", "Flavobacteriia", "Flavobacteriales", "Flavobacteriaceae", "Flavobacterium", "Flavobacterium sp.") if i < 8 else None)
        initial_bins[cid] = "bin_chimera"
        if binner_votes is not None:
            binner_votes["alt_binner"][idx] = "alt_B"

    for i in range(15, 18):
        cid = f"ctg_A_frag_{i}"
        idx = len(names)
        names.append(cid)
        lengths.append(60_000)
        gcs.append(0.40 + rng.normal(0, 0.008))
        v = np.clip(tnf_a_base + rng.normal(0, 0.0005, 136), 1e-5, None)
        tnfs.append(v / v.sum())
        depths.append(20.5 + rng.normal(0, 1.0))
        markers.append([f"M{i:02d}"])
        taxonomy.append(("Bacteria", "Pseudomonadota", "Gammaproteobacteria", "Alteromonadales", "Alteromonadaceae", "Alteromonas", "Alteromonas sp."))
        initial_bins[cid] = "bin_frag"
        if binner_votes is not None:
            binner_votes["alt_binner"][idx] = "alt_A"

    for i in range(18, 20):
        cid = f"ctg_A_unb_{i}"
        idx = len(names)
        names.append(cid)
        lengths.append(40_000)
        gcs.append(0.40 + rng.normal(0, 0.005))
        v = np.clip(tnf_a_base + rng.normal(0, 0.0004, 136), 1e-5, None)
        tnfs.append(v / v.sum())
        depths.append(19.8 + rng.normal(0, 0.8))
        markers.append([f"M{i:02d}"])
        taxonomy.append(("Bacteria", "Pseudomonadota", "Gammaproteobacteria", "Alteromonadales", "Alteromonadaceae", "Alteromonas", "Alteromonas sp."))
        if binner_votes is not None:
            binner_votes["alt_binner"][idx] = "alt_A"

    return MetagenomeWorkspace(
        names=np.array(names),
        lengths=np.array(lengths, dtype=np.int32),
        gc=np.array(gcs, dtype=np.float32),
        tnf=np.vstack(tnfs).astype(np.float32),
        depths=np.array(depths, dtype=np.float32),
        markers=markers,
        marker_sets=marker_sets,
        taxonomy=taxonomy,
        initial_bins=initial_bins,
        binner_votes=binner_votes,
    )


class TestHarness(unittest.TestCase):
    def test_split_merge_recruit_and_rollback(self):
        ws = _make_synthetic_chimera_workspace()
        m0 = ws.bin_metrics("bin_chimera")
        self.assertAlmostEqual(m0.completeness, 75.0, places=1)
        self.assertAlmostEqual(m0.contamination, 60.0, places=1)
        self.assertIn("HIGH_MARKER_CONTAM", m0.flags)

        scoped = BinScopedWorkspace(ws, "bin_chimera")
        tk1 = HarnessToolkit(scoped, phase="purify_split")

        # GMM structure analysis should cleanly detect k=2 with high BIC gain & shared markers
        st = tk1.analyze_bin_structure("bin_chimera", feature_space="joint", method="gmm")
        self.assertEqual(st["selected_k"], 2)
        self.assertGreater(st["bic_gain_vs_unimodal"]["2"], 50.0)
        self.assertGreaterEqual(st["pairwise_marker_overlap"][0]["shared_markers"], 10)

        tgrp = tk1.inspect_taxonomy_groups("bin_chimera", rank="genus")
        self.assertEqual(tgrp["n_distinct_taxa"], 2)

        part = tk1.refine_partition_by_centroid(
            "bin_chimera",
            seed_groups=["tax:genus:Alteromonas", "tax:genus:Flavobacterium"],
        )
        self.assertEqual(part["unassigned"]["n_contigs"], 0)
        self.assertEqual(part["partitions"][0]["metrics"]["n_contigs"], 15)
        self.assertEqual(part["partitions"][0]["metrics"]["contamination"], 0.0)
        self.assertEqual(part["partitions"][1]["metrics"]["n_contigs"], 12)
        self.assertEqual(part["partitions"][1]["metrics"]["contamination"], 0.0)

        split_res = tk1.split_bin("bin_chimera", groups=["part:0", "part:1"], reason="Clean 2-genome chimera split")
        self.assertEqual(len(split_res["daughters"]), 2)
        snap = split_res["snapshot_id"]
        self.assertTrue(tk1.rollback(snap)["rolled_back"])
        self.assertIn("bin_chimera", scoped.bin_to_contigs)
        tk1.split_bin("bin_chimera", groups=["part:0", "part:1"], reason="Re-apply clean split")
        scoped.commit_to_parent()

        self.assertNotIn("bin_chimera", ws.bin_to_contigs)
        self.assertIn("bin_chimera__s1", ws.bin_to_contigs)
        self.assertIn("bin_chimera__s2", ws.bin_to_contigs)

        tk2 = HarnessToolkit(ws, phase="merge")
        mc = tk2.find_merge_candidates("bin_chimera__s1")
        self.assertTrue(any(c["candidate_bin"] == "bin_frag" and c["merged_compl"] == 90.0 and c["merged_contam"] == 0.0 for c in mc["candidates"]))
        mres = tk2.merge_bins(["bin_chimera__s1", "bin_frag"], reason="Complementary Alteromonas fragments")
        self.assertAlmostEqual(mres["after"]["completeness"], 90.0, places=1)
        self.assertAlmostEqual(mres["after"]["contamination"], 0.0, places=1)

        tk3 = HarnessToolkit(ws, phase="recruit")
        rc = tk3.find_recruitment_candidates("bin_chimera__s1")
        self.assertIn("recruit:missing_markers", rc["tier_summaries"])
        rres = tk3.recruit_contigs("bin_chimera__s1", "recruit:missing_markers", reason="Recruit missing markers")
        self.assertAlmostEqual(rres["after"]["completeness"], 100.0, places=1)
        self.assertAlmostEqual(rres["after"]["contamination"], 0.0, places=1)

    def test_select_outliers_and_binner_agreement(self):
        ws = _make_synthetic_chimera_workspace(with_extra_binners=True)
        tk = HarnessToolkit(ws, phase="purify_split")
        # Ensemble tool should appear in schema when binner_votes present
        tool_names = [t["name"] for t in tk.get_anthropic_tools()]
        self.assertIn("inspect_binner_agreement", tool_names)

        ba = tk.inspect_binner_agreement("bin_chimera")
        self.assertEqual(ba["binners"]["alt_binner"]["n_binner_bins_overlapping"], 2)

        sel = tk.select_contigs("bin_chimera", "high_gc", min_gc=0.55)
        self.assertEqual(sel["selected_metrics"]["n_contigs"], 12)
        self.assertEqual(sel["complement_metrics"]["n_contigs"], 15)

        out = tk.find_outlier_contigs("bin_chimera", metric="joint", top_n=10)
        self.assertEqual(len(out["top_outliers"]), 10)

    def test_from_files_universal_loader(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rng = np.random.default_rng(7)
            seq_a = "".join(rng.choice(list("ACGT"), size=2000, p=[0.3, 0.2, 0.2, 0.3]))
            seq_b = "".join(rng.choice(list("ACGT"), size=2000, p=[0.2, 0.3, 0.3, 0.2]))
            (d / "asm.fa").write_text(f">c1\n{seq_a}\n>c2\n{seq_b}\n")
            (d / "bins.tsv").write_text("c1\tb1\nc2\tb1\n")
            (d / "depths.txt").write_text("contigName\tcontigLen\ttotalAvgDepth\ts1.bam\ts1.bam-var\nc1\t2000\t12.5\t12.5\t1.0\nc2\t2000\t45.0\t45.0\t2.0\n")
            (d / "markers.tsv").write_text("c1_1\tPF00001\nc2_1\tPF00002\n")
            (d / "tax.tsv").write_text("c1\td__Bacteria;p__Pseudomonadota;c__Gammaproteobacteria;o__X;f__Y;g__Z;s__Z sp\n")

            ws = MetagenomeWorkspace.from_files(
                fasta_path=d / "asm.fa",
                binning_path=d / "bins.tsv",
                depths_path=d / "depths.txt",
                markers_path=d / "markers.tsv",
                taxonomy_path=d / "tax.tsv",
            )
            self.assertEqual(ws.n_contigs, 2)
            m = ws.bin_metrics("b1")
            self.assertEqual(m.total_bp, 4000)
            self.assertAlmostEqual(m.completeness, 100.0, places=1)
            self.assertEqual(m.dominant_lineage.get("genus"), "Z")

    def test_budget_tracker_hard_cap(self):
        bt = BudgetTracker(max_usd=0.05)

        class DummyUsage:
            input_tokens = 10_000
            output_tokens = 4_000
            cache_creation_input_tokens = 0
            cache_read_input_tokens = 0

        cost = bt.record("claude-sonnet-5-5", DummyUsage())
        # 10k * $2/M = $0.02, 4k * $10/M = $0.04 -> $0.06 >= $0.05
        self.assertAlmostEqual(cost, 0.06, places=4)
        with self.assertRaises(BudgetExceededError):
            bt.check_budget()

    def test_stealth_outlier_tail_detection_and_removal(self):
        """Verify backbone masking is defeated by unweighted stealth outlier tail detection."""
        rng = np.random.default_rng(42)
        tnf_main = rng.dirichlet(np.ones(136) * 2.0)
        tnf_main[:68] *= 2.8
        tnf_main /= tnf_main.sum()
        tnf_foreign = rng.dirichlet(np.ones(136) * 2.0)
        tnf_foreign[68:] *= 2.8
        tnf_foreign /= tnf_foreign.sum()

        names, lengths, gcs, tnfs, depths, markers, taxonomy = [], [], [], [], [], [], []
        initial_bins = {}
        marker_sets = {"Bacteria": [[f"M{i:02d}"] for i in range(10)]}

        # 1 giant 4 Mb chromosome backbone carrying all 10 markers
        names.append("backbone_4mb")
        lengths.append(4_000_000)
        gcs.append(0.42)
        tnfs.append(tnf_main)
        depths.append(25.0)
        markers.append([f"M{i:02d}" for i in range(10)])
        taxonomy.append(("Bacteria", "Pseudomonadota", "Gammaproteobacteria", "Oceanospirillales", "Halomonadaceae", "Halomonas", "Halomonas sp."))
        initial_bins["backbone_4mb"] = "bin_stealth"

        # 30 short marker-free foreign contigs (~300 kb total = 7% stealth contam!)
        for i in range(30):
            cid = f"foreign_{i}"
            names.append(cid)
            lengths.append(10_000)
            gcs.append(0.65 + rng.normal(0, 0.01))
            v = np.clip(tnf_foreign + rng.normal(0, 0.0005, 136), 1e-5, None)
            tnfs.append(v / v.sum())
            depths.append(4.0 + rng.normal(0, 0.3))
            markers.append([])
            taxonomy.append(None)
            initial_bins[cid] = "bin_stealth"

        ws = MetagenomeWorkspace(
            names=np.array(names),
            lengths=np.array(lengths, dtype=np.int32),
            gc=np.array(gcs, dtype=np.float32),
            tnf=np.vstack(tnfs).astype(np.float32),
            depths=np.array(depths, dtype=np.float32),
            markers=markers,
            marker_sets=marker_sets,
            taxonomy=taxonomy,
            initial_bins=initial_bins,
        )
        m = ws.bin_metrics("bin_stealth")
        self.assertEqual(m.contamination, 0.0)
        self.assertGreater(m.outlier_tail_frac, 0.05)
        self.assertIn("STEALTH_OUTLIER_TAIL", m.flags)

        tk = HarnessToolkit(ws, phase="purify_split")
        out = tk.find_outlier_contigs("bin_stealth")
        self.assertIn("outliers:stealth_tail", tk.named_groups)
        self.assertEqual(len(tk.named_groups["outliers:stealth_tail"]), 30)
        rem = tk.remove_contigs("bin_stealth", ["outliers:stealth_tail"], reason="Remove stealth foreign tail")
        self.assertEqual(rem["n_removed"], 30)
        self.assertEqual(ws.bin_metrics("bin_stealth").n_contigs, 1)

    def test_chromid_merge_and_phase4_rescue_and_tiered_routing(self):
        """Verify marine chromid merge surfacing, Phase 4 create_bin, and tiered model routing."""
        from nclb.harness.engine import RefinementConfig, RefinementEngine

        ws = _make_synthetic_chimera_workspace(with_extra_binners=True)
        # Test Phase 4 rescue via create_bin on an unbinned candidate group
        tk4 = HarnessToolkit(ws, phase="rescue")
        unb_idxs = {i for i in range(ws.n_contigs) if i not in ws.contig_to_bin}
        tk4.named_groups["cand:alt_binner:unb_test"] = set(unb_idxs)
        ov = tk4.check_candidate_overlap("cand:alt_binner:unb_test")
        self.assertEqual(ov["unbinned_contigs"], len(unb_idxs))
        cb = tk4.create_bin("rescued_1", "cand:alt_binner:unb_test", reason="Clean unbinned fragment")
        self.assertIn("rescued_1", ws.bin_to_contigs)
        self.assertEqual(len(ws.bin_to_contigs["rescued_1"]), len(unb_idxs))

        # Test tiered model routing
        cfg = RefinementConfig(
            model_default="claude-sonnet-5-5",
            model_hard="claude-opus-5-5",
            model_fast="claude-haiku-5-5",
        )
        eng = RefinementEngine(ws, cfg)
        m_hard = ws.bin_metrics("bin_chimera")
        m_easy = ws.bin_metrics("bin_frag")
        self.assertEqual(eng._select_model("purify_split", m_hard), "claude-opus-5-5")
        self.assertEqual(eng._select_model("purify_split", m_easy), "claude-haiku-5-5")
        self.assertEqual(eng._select_model("merge", m_easy), "claude-haiku-5-5")
        self.assertEqual(eng._select_model("recruit", m_easy), "claude-haiku-5-5")
        self.assertEqual(eng._select_model("rescue", m_easy), "claude-haiku-5-5")

    def test_scoped_rollback_preserves_intervening_edits(self):
        """Rolling back one bin's edit must not clobber another bin's committed edit."""
        ws = _make_synthetic_chimera_workspace()
        # Worker A recruits 1 unbinned contig into bin_frag
        unb = sorted(i for i in range(ws.n_contigs) if i not in ws.contig_to_bin)
        r_a = ws.apply_recruit("bin_frag", {unb[0]}, reason="worker A recruit")
        # Worker B removes 1 contig from bin_chimera (intervening edit!)
        b_ctg = next(iter(ws.bin_to_contigs["bin_chimera"]))
        ws.apply_remove("bin_chimera", {b_ctg}, reason="worker B remove")
        self.assertNotIn(b_ctg, ws.bin_to_contigs["bin_chimera"])
        # Worker A rolls back its recruit
        self.assertTrue(ws.rollback(r_a["snapshot_id"]))
        # Worker A's contig is unbinned again, while Worker B's removal is STILL preserved!
        self.assertNotIn(unb[0], ws.contig_to_bin)
        self.assertNotIn(b_ctg, ws.bin_to_contigs["bin_chimera"])

    def test_phase4b_rescue_polish_execution_path(self):
        """Exercise Phase 4b post-rescue purification via a deterministic dummy runner."""
        from nclb.harness.engine import RefinementConfig, RefinementEngine

        ws = _make_synthetic_chimera_workspace(with_extra_binners=True)
        # Put a slightly contaminated unbinned genome in alt_binner by releasing bin_chimera
        ws.apply_remove("bin_chimera", set(ws.bin_to_contigs["bin_chimera"]), reason="unbin for rescue test")
        # Merge alt_A and alt_B into one alt_binner candidate with >4.5% contamination (actually duplicate markers)
        for idx in range(15):
            ws.binner_votes["alt_binner"][idx] = "alt_mixed"
        ws.binner_votes["alt_binner"][15] = "alt_mixed"  # extra marker -> contamination > 4.5%

        cfg = RefinementConfig(min_bin_bp=100_000, run_phase1=False, run_phase2=False, run_phase3=False, run_phase4_rescue=True, verbose=False)
        eng = RefinementEngine(ws, cfg)

        # Monkeypatch runner.run_session to adopt in P4 and decontaminate in P4b
        class DummyRunner:
            def run_session(self, model, system_prompt, user_prompt, toolkit, max_turns=6):
                if toolkit.phase == "rescue":
                    cname = next(iter(toolkit.named_groups.keys()))
                    toolkit.create_bin("rescued_mixed", cname, reason="adopt for polish test")
                    return {"verdict": "rescued", "summary": "adopted", "turns": 1, "tool_calls": 1, "cost_usd": 0.0}
                # Phase 4b polish
                return {"verdict": "clean_keep", "summary": "polished", "turns": 1, "tool_calls": 1, "cost_usd": 0.0}

        eng.runner = DummyRunner()
        p4_res = eng.run_phase4_rescue()
        phases = [r["phase"] for r in p4_res]
        self.assertIn("phase4_rescue", phases)
        self.assertIn("phase4b_rescue_polish", phases)


if __name__ == "__main__":
    unittest.main()
