#!/usr/bin/env python3
"""Smoke test: load real legacy danaSeq pipeline data and build identity cards."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "lib"))

RESULTS = Path("/data/danav2/nclb/results")


class TestLegacyIdentitySmoke(unittest.TestCase):
    @unittest.skipUnless((RESULTS / "assembly" / "tnf.tsv").exists(), "Legacy danaSeq fixture not present")
    def test_build_identities_smoke(self):
        from nclb.identity import build_identities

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
        self.assertGreater(len(identities), 0)
        self.assertGreater(len(communities), 0)


if __name__ == "__main__":
    unittest.main()
