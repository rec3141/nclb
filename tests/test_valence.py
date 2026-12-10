#!/usr/bin/env python3
"""Smoke test: fit score computation on real legacy danaSeq data."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "lib"))

RESULTS = Path("/data/danav2/nclb/results")


class TestLegacyValenceSmoke(unittest.TestCase):
    @unittest.skipUnless((RESULTS / "assembly" / "tnf.tsv").exists(), "Legacy danaSeq fixture not present")
    def test_valence_smoke(self):
        from nclb.graph import graph_connectivity
        from nclb.identity import build_identities, load_gfa_graph
        from nclb.valence import community_metrics, coverage_coherence, tnf_coherence

        identities, communities = build_identities(
            tnf_path=RESULTS / "assembly" / "tnf.tsv",
            depths_path=RESULTS / "mapping" / "depths.txt",
            assembly_info_path=RESULTS / "assembly" / "assembly_info.txt",
            gfa_path=RESULTS / "assembly" / "assembly_graph.gfa",
            binner_paths={
                "semibin": RESULTS / "binning" / "semibin" / "contig_bins.tsv",
                "metabat": RESULTS / "binning" / "metabat" / "contig_bins.tsv",
                "maxbin": RESULTS / "binning" / "maxbin" / "contig_bins.tsv",
                "lorbin": RESULTS / "binning" / "lorbin" / "contig_bins.tsv",
                "comebin": RESULTS / "binning" / "comebin" / "contig_bins.tsv",
            },
            consensus_path=RESULTS / "binning" / "dastool" / "contig2bin.tsv",
            summary_path=RESULTS / "binning" / "dastool" / "summary.tsv",
            checkm2_path=RESULTS / "binning" / "checkm2" / "quality_report.tsv",
        )
        adjacency = load_gfa_graph(RESULTS / "assembly" / "assembly_graph.gfa")
        for comm in sorted(communities.values(), key=lambda c: -c.completeness)[:5]:
            members = [identities[n] for n in comm.members if n in identities]
            comm.tnf_coherence, comm.tnf_sim_stdev = tnf_coherence(members)
            comm.coverage_correlation = coverage_coherence(members)
            comm.graph_connectivity = graph_connectivity(comm.members, adjacency)
            metrics = community_metrics(comm, identities, adjacency)
            self.assertIn("mean_fit", metrics)


if __name__ == "__main__":
    unittest.main()
