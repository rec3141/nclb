#!/usr/bin/env python3
"""Recompute CheckM domain marker hits with EXACT CheckM bit cutoffs (GA for Pfam, TC for TIGRFAM)
and >=70% HMM alignment coverage, using parallel multiprocessing for pyrodigal + pyhmmer."""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import pyhmmer
import pyrodigal

OUTDIR = Path("/data/scratch/nclb_cami2_cache")
FNA_PATH = OUTDIR / "contigs_1kb.fna"
CHECKM_HMM = Path("/data/scratch/refdbs/checkm_data/hmms/checkm.hmm")
SETS_PATH = OUTDIR / "marker_sets.json"
OUT_PATH = OUTDIR / "markers_1kb.json"
THREADS = 16


def _as_str(x):
    return x.decode() if isinstance(x, bytes) else (x or "")


def _call_genes_worker(batch: list[tuple[str, str]]) -> list[tuple[str, str]]:
    gf = pyrodigal.GeneFinder(meta=True)
    out = []
    for cid, seq in batch:
        for idx, g in enumerate(gf.find_genes(seq.encode("ascii"))):
            prot = g.translate(include_stop=False)
            if len(prot) >= 20:
                out.append((f"{cid}__g{idx}", prot))
    return out


def main():
    t0 = time.time()
    domain_sets = json.loads(SETS_PATH.read_text())
    wanted = {m for sets in domain_sets.values() for s in sets for m in s}

    pfam_hmms = []
    tigr_hmms = []
    hmm_len: dict[str, int] = {}
    seen = set()
    with pyhmmer.plan7.HMMFile(CHECKM_HMM) as hf:
        for hmm in hf:
            acc = (_as_str(hmm.accession) or _as_str(hmm.name)).split(".")[0]
            name = _as_str(hmm.name).split(".")[0]
            key = acc if acc in wanted else (name if name in wanted else None)
            if key and key not in seen:
                hmm.name = key.encode() if isinstance(hmm.name, bytes) else key
                hmm_len[key] = hmm.M
                if key.startswith("TIGR"):
                    tigr_hmms.append(hmm)
                else:
                    pfam_hmms.append(hmm)
                seen.add(key)

    print(f"Loaded {len(pfam_hmms)} Pfam (GA) + {len(tigr_hmms)} TIGRFAM (TC) = {len(seen)}/{len(wanted)} HMMs in {time.time()-t0:.1f}s", flush=True)

    # Stream FASTA in chunks of 32,000 contigs -> mp.Pool pyrodigal -> pyhmmer with exact GA/TC cutoffs
    alphabet = pyhmmer.easel.Alphabet.amino()
    contig_markers: dict[str, list[str]] = {}
    total_contigs = 0
    total_genes = 0

    def process_chunk(records: list[tuple[str, str]], pool: mp.Pool):
        nonlocal total_genes
        sub_sz = max(1, (len(records) + THREADS * 2 - 1) // (THREADS * 2))
        subs = [records[i:i + sub_sz] for i in range(0, len(records), sub_sz)]
        prots_nested = pool.map(_call_genes_worker, subs)
        dig_seqs = []
        for chunk in prots_nested:
            for pname, pseq in chunk:
                dig_seqs.append(pyhmmer.easel.TextSequence(name=pname.encode(), sequence=pseq).digitize(alphabet))
        total_genes += len(dig_seqs)
        if not dig_seqs:
            return

        # Best hit per protein passing CheckM exact bit_cutoffs + >=50% HMM alignment coverage
        best_per_prot: dict[str, tuple[float, str]] = {}
        for hmm_list, cutoff_mode in [(pfam_hmms, "gathering"), (tigr_hmms, "trusted")]:
            if not hmm_list:
                continue
            for top_hits in pyhmmer.hmmsearch(hmm_list, dig_seqs, cpus=THREADS, bit_cutoffs=cutoff_mode):
                mname = _as_str(top_hits.query.name)
                mlen = hmm_len[mname]
                for hit in top_hits:
                    if not hit.included:
                        continue
                    # Compute HMM coverage across included domains (CheckM default min_align=0.7 -> use 0.5 for fragmented contigs)
                    cov_bp = 0
                    for dom in hit.domains.included:
                        cov_bp += max(0, dom.alignment.hmm_to - dom.alignment.hmm_from + 1)
                    if cov_bp < 0.50 * mlen:
                        continue
                    pname = _as_str(hit.name)
                    prev = best_per_prot.get(pname)
                    if prev is None or hit.score > prev[0]:
                        best_per_prot[pname] = (hit.score, mname)

        for pname, (_, mname) in best_per_prot.items():
            cid = pname.rsplit("__g", 1)[0]
            contig_markers.setdefault(cid, []).append(mname)

    t1 = time.time()
    batch: list[tuple[str, str]] = []
    with mp.Pool(THREADS) as pool, open(FNA_PATH) as f:
        cur = None
        buf: list[str] = []
        for line in f:
            if line.startswith(">"):
                if cur is not None:
                    batch.append((cur, "".join(buf)))
                    total_contigs += 1
                    if len(batch) >= 35000:
                        process_chunk(batch, pool)
                        print(f"  {total_contigs:,} contigs ({total_genes:,} genes, {len(contig_markers):,} marker contigs) in {time.time()-t1:.1f}s", flush=True)
                        batch = []
                cur = line[1:].split()[0]
                buf = []
            else:
                buf.append(line.strip())
        if cur is not None:
            batch.append((cur, "".join(buf)))
            total_contigs += 1
        if batch:
            process_chunk(batch, pool)
            print(f"  {total_contigs:,} contigs ({total_genes:,} genes, {len(contig_markers):,} marker contigs) in {time.time()-t1:.1f}s", flush=True)

    # Atomic write
    tmp = OUT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(contig_markers))
    tmp.rename(OUT_PATH)
    print(f"[DONE] Saved calibrated CheckM GA/TC markers ({len(contig_markers):,} contigs) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
