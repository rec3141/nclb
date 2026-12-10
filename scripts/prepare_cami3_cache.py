#!/usr/bin/env python3
"""Build leak-free CAMI III Human Gut Toy (gsa_short) feature cache (TNF, GC, 20-sample depths,
calibrated CheckM GA/TC markers, 7-rank Kraken2 taxonomy) and evaluate all 7 raw binners offline."""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import shutil
import time
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pyhmmer
import pyrodigal

SRC_DIR = Path("/data/scratch/nclb_cami3_short")
CACHE_DIR = Path("/data/scratch/nclb_cami3_short_cache")
CHECKM_HMM = Path("/data/scratch/refdbs/checkm_data/hmms/checkm.hmm")
CAMI2_SETS = Path("/data/scratch/nclb_cami2_cache/marker_sets.json")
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


def build_tnf_and_depths() -> dict[str, int]:
    t0 = time.time()
    bases = "ACGT"
    rc_map = str.maketrans("ACGT", "TGCA")
    canonical = sorted({min("".join(c), "".join(c).translate(rc_map)[::-1]) for c in product(bases, repeat=4)})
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
        if len(seq) < 1000:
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

    with gzip.open(SRC_DIR / "contigs_1kb.fna.gz", "rt") as f:
        cur, buf = None, []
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
    print(f"[1/4] Computed TNF/GC for {n:,} contigs ({sum(lengths)/1e9:.2f} Gb) in {time.time()-t0:.1f}s", flush=True)

    # Parse 20-sample JGI depths_1kb.txt.gz (columns 3, 5, 7, ... are per-sample depths; skip -var columns)
    t1 = time.time()
    with gzip.open(SRC_DIR / "depths_1kb.txt.gz", "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
        sample_cols = [i for i in range(3, len(header), 2)]
        depths = np.zeros((n, len(sample_cols)), dtype=np.float32)
        matched = 0
        for line in f:
            parts = line.rstrip("\n").split("\t")
            idx = name_to_idx.get(parts[0])
            if idx is None:
                continue
            depths[idx] = [float(parts[c]) for c in sample_cols]
            matched += 1

    np.savez_compressed(
        CACHE_DIR / "tnf_1kb.npz",
        names=np.array(names),
        lengths=np.array(lengths, dtype=np.int32),
        gc=np.array(gcs, dtype=np.float32),
        tnf=np.vstack(tnfs).astype(np.float32),
        depths=depths,
    )
    print(f"[2/4] Saved {len(sample_cols)}-sample depths ({matched:,}/{n:,} matched) to tnf_1kb.npz in {time.time()-t1:.1f}s", flush=True)
    return name_to_idx


def build_taxonomy() -> None:
    t0 = time.time()
    rank_prefixes = ("d__", "p__", "c__", "o__", "f__", "g__", "s__")
    n_tot = n_cls = 0
    with gzip.open(SRC_DIR / "kraken2_1kb.tsv.gz", "rt") as fin, open(CACHE_DIR / "taxonomy_1kb.tsv", "w") as fout:
        fout.write("contig\ttaxid\tdomain\tphylum\tclass\torder\tfamily\tgenus\tspecies\n")
        _hdr = fin.readline()
        for line in fin:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            n_tot += 1
            cid, status, taxid, _, lineage = parts[0], parts[1], parts[2], parts[3], parts[4]
            if status != "C" or lineage == "Unclassified":
                continue
            ranks = [""] * 7
            for tok in lineage.split(";"):
                tok = tok.strip()
                for ri, pref in enumerate(rank_prefixes):
                    if tok.startswith(pref):
                        ranks[ri] = tok[len(pref):]
                        break
            if any(ranks):
                n_cls += 1
                fout.write(f"{cid}\t{taxid}\t" + "\t".join(ranks) + "\n")
    print(f"[3/4] Parsed Kraken2 7-rank taxonomy: {n_cls:,}/{n_tot:,} classified ({100*n_cls/max(n_tot,1):.1f}%) in {time.time()-t0:.1f}s", flush=True)


def build_calibrated_markers() -> None:
    t0 = time.time()
    shutil.copy2(CAMI2_SETS, CACHE_DIR / "marker_sets.json")
    domain_sets = json.loads((CACHE_DIR / "marker_sets.json").read_text())
    wanted = {m for sets in domain_sets.values() for s in sets for m in s}

    pfam_hmms, tigr_hmms, hmm_len, seen = [], [], {}, set()
    with pyhmmer.plan7.HMMFile(CHECKM_HMM) as hf:
        for hmm in hf:
            acc = (_as_str(hmm.accession) or _as_str(hmm.name)).split(".")[0]
            name = _as_str(hmm.name).split(".")[0]
            key = acc if acc in wanted else (name if name in wanted else None)
            if key and key not in seen:
                hmm.name = key.encode() if isinstance(hmm.name, bytes) else key
                hmm_len[key] = hmm.M
                (tigr_hmms if key.startswith("TIGR") else pfam_hmms).append(hmm)
                seen.add(key)

    alphabet = pyhmmer.easel.Alphabet.amino()
    contig_markers: dict[str, list[str]] = {}
    total_contigs = total_genes = 0

    def process_chunk(records: list[tuple[str, str]], pool: mp.Pool):
        nonlocal total_genes
        sub_sz = max(1, (len(records) + THREADS * 2 - 1) // (THREADS * 2))
        subs = [records[i:i + sub_sz] for i in range(0, len(records), sub_sz)]
        prots_nested = pool.map(_call_genes_worker, subs)
        dig_seqs = [
            pyhmmer.easel.TextSequence(name=pn.encode(), sequence=ps).digitize(alphabet)
            for chunk in prots_nested for pn, ps in chunk
        ]
        total_genes += len(dig_seqs)
        if not dig_seqs:
            return
        best_per_prot: dict[str, tuple[float, str]] = {}
        for hmm_list, cutoff_mode in [(pfam_hmms, "gathering"), (tigr_hmms, "trusted")]:
            for top_hits in pyhmmer.hmmsearch(hmm_list, dig_seqs, cpus=THREADS, bit_cutoffs=cutoff_mode):
                mname = _as_str(top_hits.query.name)
                mlen = hmm_len[mname]
                for hit in top_hits:
                    if not hit.included:
                        continue
                    cov_bp = sum(max(0, d.alignment.hmm_to - d.alignment.hmm_from + 1) for d in hit.domains.included)
                    if cov_bp < 0.50 * mlen:
                        continue
                    pname = _as_str(hit.name)
                    prev = best_per_prot.get(pname)
                    if prev is None or hit.score > prev[0]:
                        best_per_prot[pname] = (hit.score, mname)
        for pname, (_, mname) in best_per_prot.items():
            cid = pname.rsplit("__g", 1)[0]
            contig_markers.setdefault(cid, []).append(mname)

    batch: list[tuple[str, str]] = []
    with mp.Pool(THREADS) as pool, gzip.open(SRC_DIR / "contigs_1kb.fna.gz", "rt") as f:
        cur, buf = None, []
        for line in f:
            if line.startswith(">"):
                if cur is not None:
                    batch.append((cur, "".join(buf)))
                    total_contigs += 1
                    if len(batch) >= 35000:
                        process_chunk(batch, pool)
                        print(f"  [markers] {total_contigs:,} contigs ({total_genes:,} genes, {len(contig_markers):,} marker contigs) in {time.time()-t0:.1f}s", flush=True)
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

    tmp = CACHE_DIR / "markers_1kb.json.tmp"
    tmp.write_text(json.dumps(contig_markers))
    tmp.rename(CACHE_DIR / "markers_1kb.json")
    print(f"[4/4] Saved calibrated CheckM GA/TC markers ({len(contig_markers):,} contigs, {total_genes:,} genes) in {time.time()-t0:.1f}s", flush=True)


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    build_tnf_and_depths()
    build_taxonomy()
    build_calibrated_markers()


if __name__ == "__main__":
    main()
