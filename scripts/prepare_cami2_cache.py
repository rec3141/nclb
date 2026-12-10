#!/usr/bin/env python3
"""Prepare leak-free observable features for the CAMI II Marine benchmark.

Outputs into OUTDIR (default: /data/scratch/nclb_cami2_cache):
  - contigs_1kb.fna      All contigs >= min_len bp from anonymous_gsa_pooled.fasta.gz
  - tnf_1kb.npz          names, lengths, gc, tnf (N x 136 float32), pooled_depth (N float32)
  - marker_sets.json     CheckM Bacteria (104/58 sets) & Archaea (150/108 sets) collocated marker sets
  - markers_1kb.json     {contig: [marker_id, ...]} via pyrodigal + pyhmmer (domain HMMs)
  - taxonomy_1kb.tsv     Kraken2 standard_16gb per-contig taxonomy with resolved lineages

ZERO ground-truth genome_id or taxid information is used for any feature.
Pooled depth is computed strictly as (number_reads * 150.0 / contig_length) per contig.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

CAMI_DIR = Path("/data/scratch/metapanclust_data/cami2_marine")
FASTA_GZ = CAMI_DIR / "simulation_short_read" / "anonymous_gsa_pooled.fasta.gz"
MAPPING_GZ = CAMI_DIR / "simulation_short_read" / "gsa_pooled_mapping.tsv.gz"
CHECKM_SETS = Path("/data/scratch/refdbs/checkm_data/taxon_marker_sets.tsv")
CHECKM_HMM = Path("/data/scratch/refdbs/checkm_data/hmms/checkm.hmm")
KRAKEN2_BIN = Path("/data/dev/danaSeq/mag_analysis/conda-envs/dana-mag-classify/bin/kraken2")
KRAKEN2_DB = Path("/data/scratch/refdbs/krakendb/standard_16gb")
BINNY_PYTHON = Path("/data/scratch/grid-envs/conda/binny-modern/bin/python")


# ---------------------------------------------------------------------------
# Fast vectorized canonical TNF computation (136 canonical 4-mers)
# ---------------------------------------------------------------------------

def _build_kmer_tables():
    bases = "ACGT"
    rc_map = str.maketrans("ACGT", "TGCA")
    canonical_list = sorted({
        min("".join(c), "".join(c).translate(rc_map)[::-1])
        for c in product(bases, repeat=4)
    })
    kmer_to_idx = {k: i for i, k in enumerate(canonical_list)}

    # Lookup table for 256 possible 4-mers encoded as base4 (A=0, C=1, G=2, T=3)
    lut = np.zeros(256, dtype=np.int32)
    for i, combo in enumerate(product(bases, repeat=4)):
        kmer = "".join(combo)
        rc = kmer.translate(rc_map)[::-1]
        lut[i] = kmer_to_idx[min(kmer, rc)]

    # ASCII -> 0..3, invalid -> -1
    ascii_lut = np.full(256, -1, dtype=np.int8)
    ascii_lut[ord("A")] = ascii_lut[ord("a")] = 0
    ascii_lut[ord("C")] = ascii_lut[ord("c")] = 1
    ascii_lut[ord("G")] = ascii_lut[ord("g")] = 2
    ascii_lut[ord("T")] = ascii_lut[ord("t")] = 3
    return canonical_list, lut, ascii_lut


CANONICAL_TETRAMERS, KMER_LUT, ASCII_LUT = _build_kmer_tables()


def _compute_tnf_chunk(records: list[tuple[str, str]]) -> list[tuple[str, int, float, np.ndarray]]:
    out = []
    for name, seq in records:
        arr = ASCII_LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
        n = len(arr)
        valid = arr >= 0
        gc_count = int(np.sum((arr == 1) | (arr == 2)))
        valid_bases = int(np.sum(valid))
        gc = gc_count / valid_bases if valid_bases > 0 else 0.0

        if n >= 4:
            v4 = valid[:-3] & valid[1:-2] & valid[2:-1] & valid[3:]
            codes = (
                (arr[:-3].astype(np.int32) << 6)
                | (arr[1:-2].astype(np.int32) << 4)
                | (arr[2:-1].astype(np.int32) << 2)
                | arr[3:].astype(np.int32)
            )
            idx = KMER_LUT[codes[v4]]
            counts = np.bincount(idx, minlength=136).astype(np.float32)
            # Small pseudocount (1.0) to avoid zeros like MetaBAT/VAMB
            counts += 1.0
            freqs = counts / counts.sum()
        else:
            freqs = np.full(136, 1.0 / 136.0, dtype=np.float32)

        out.append((name, n, gc, freqs))
    return out


def step1_extract_fasta_and_tnf(outdir: Path, min_len: int, threads: int):
    fna_path = outdir / "contigs_1kb.fna"
    npz_path = outdir / "tnf_1kb.npz"
    if fna_path.exists() and npz_path.exists():
        print(f"[SKIP] {fna_path} and {npz_path} already exist", flush=True)
        return

    t0 = time.time()
    print(f"[1/4] Reading {FASTA_GZ} (min_len={min_len})...", flush=True)
    records: list[tuple[str, str]] = []
    with gzip.open(FASTA_GZ, "rt") as fin, open(fna_path, "w") as fout:
        cur = None
        buf: list[str] = []
        for line in fin:
            if line.startswith(">"):
                if cur is not None:
                    seq = "".join(buf)
                    if len(seq) >= min_len:
                        records.append((cur, seq))
                        fout.write(f">{cur}\n{seq}\n")
                cur = line[1:].split()[0]
                buf = []
            else:
                buf.append(line.strip())
        if cur is not None:
            seq = "".join(buf)
            if len(seq) >= min_len:
                records.append((cur, seq))
                fout.write(f">{cur}\n{seq}\n")

    print(f"  Extracted {len(records):,} contigs >= {min_len}bp in {time.time()-t0:.1f}s", flush=True)

    # Load observable pooled read counts from gsa_pooled_mapping.tsv.gz
    print(f"  Loading observable pooled read counts from {MAPPING_GZ}...", flush=True)
    contig_set = {r[0] for r in records}
    read_counts: dict[str, int] = {}
    with gzip.open(MAPPING_GZ, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            cid = parts[0]
            if cid in contig_set:
                read_counts[cid] = int(parts[4])

    # Compute TNF in parallel
    t1 = time.time()
    chunk_size = max(1, (len(records) + threads * 4 - 1) // (threads * 4))
    chunks = [records[i:i + chunk_size] for i in range(0, len(records), chunk_size)]
    print(f"  Computing 136-dim TNF across {threads} workers ({len(chunks)} chunks)...", flush=True)
    with mp.Pool(threads) as pool:
        results = pool.map(_compute_tnf_chunk, chunks)

    names = []
    lengths = []
    gcs = []
    tnfs = []
    depths = []
    for chunk_res in results:
        for name, length, gc, freqs in chunk_res:
            names.append(name)
            lengths.append(length)
            gcs.append(gc)
            tnfs.append(freqs)
            nr = read_counts.get(name, 0)
            depths.append(nr * 150.0 / max(length, 1))

    np.savez_compressed(
        npz_path,
        names=np.array(names),
        lengths=np.array(lengths, dtype=np.int32),
        gc=np.array(gcs, dtype=np.float32),
        tnf=np.vstack(tnfs).astype(np.float32),
        pooled_depth=np.array(depths, dtype=np.float32),
    )
    print(f"  Saved {npz_path} ({len(names):,} contigs) in {time.time()-t1:.1f}s", flush=True)


def step2_extract_domain_markers(outdir: Path, threads: int):
    sets_path = outdir / "marker_sets.json"
    markers_path = outdir / "markers_1kb.json"
    if sets_path.exists() and markers_path.exists():
        print(f"[SKIP] {sets_path} and {markers_path} already exist", flush=True)
        return

    t0 = time.time()
    print("[2/4] Extracting CheckM Bacteria & Archaea domain marker sets...", flush=True)
    domain_sets: dict[str, list[list[str]]] = {}
    all_markers: set[str] = set()
    with open(CHECKM_SETS) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts[0] == "domain" and parts[1] in ("Bacteria", "Archaea"):
                # Parse Python2-style "[set(['PF0001.1', ...]), ...]"
                raw = parts[6].replace("set([", "[").replace("])", "]")
                sets = ast.literal_eval(raw)
                # Strip Pfam version suffixes for stable matching (e.g., PF00177.16 -> PF00177)
                cleaned = []
                for s in sets:
                    cset = sorted(m.split(".")[0] for m in s)
                    cleaned.append(cset)
                    all_markers.update(cset)
                domain_sets[parts[1]] = cleaned

    sets_path.write_text(json.dumps(domain_sets, indent=2))
    print(
        f"  Bacteria: {sum(len(s) for s in domain_sets['Bacteria'])} markers in {len(domain_sets['Bacteria'])} sets; "
        f"Archaea: {sum(len(s) for s in domain_sets['Archaea'])} markers in {len(domain_sets['Archaea'])} sets; "
        f"unique={len(all_markers)}",
        flush=True,
    )

    # Run pyrodigal + pyhmmer inside binny-modern python env
    worker_script = outdir / "_run_markers.py"
    worker_script.write_text(f"""
import json, sys, time
from pathlib import Path
import pyrodigal, pyhmmer

fna_path = Path({str(outdir / "contigs_1kb.fna")!r})
checkm_hmm = Path({str(CHECKM_HMM)!r})
sets_path = Path({str(sets_path)!r})
out_path = Path({str(markers_path)!r})
threads = {threads}

domain_sets = json.loads(sets_path.read_text())
wanted = set(m for sets in domain_sets.values() for s in sets for m in s)

t0 = time.time()
def _as_str(x):
    return x.decode() if isinstance(x, bytes) else (x or "")

# Filter checkm.hmm to only the ~207 domain marker HMMs
hmms = []
seen = set()
with pyhmmer.plan7.HMMFile(checkm_hmm) as hf:
    for hmm in hf:
        acc = (_as_str(hmm.accession) or _as_str(hmm.name)).split('.')[0]
        name = _as_str(hmm.name).split('.')[0]
        key = acc if acc in wanted else (name if name in wanted else None)
        if key and key not in seen:
            hmm.name = key.encode() if isinstance(hmm.name, bytes) else key
            hmms.append(hmm)
            seen.add(key)
print(f"  Loaded {{len(hmms)}}/{{len(wanted)}} domain HMMs in {{time.time()-t0:.1f}}s", flush=True)

# Stream contigs in batches -> pyrodigal -> pyhmmer
import concurrent.futures

def call_genes_batch(batch):
    gf = pyrodigal.GeneFinder(meta=True)
    seqs = []
    for cid, seq in batch:
        genes = gf.find_genes(seq.encode('ascii'))
        for idx, g in enumerate(genes):
            prot = g.translate(include_stop=False)
            if len(prot) >= 20:
                seqs.append((f"{{cid}}__g{{idx}}", prot))
    return seqs

t1 = time.time()
contig_markers = {{}}
batch_size = 10000
batch = []
total_contigs = 0
total_genes = 0
alphabet = pyhmmer.easel.Alphabet.amino()

def process_batch(records):
    global total_genes
    sub_size = max(1, (len(records) + threads - 1) // threads)
    subs = [records[i:i+sub_size] for i in range(0, len(records), sub_size)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        all_prots = list(ex.map(call_genes_batch, subs))
    dig_seqs = []
    for chunk in all_prots:
        for pname, pseq in chunk:
            dig_seqs.append(pyhmmer.easel.TextSequence(name=pname.encode(), sequence=pseq).digitize(alphabet))
    total_genes += len(dig_seqs)
    if not dig_seqs:
        return
    # Best hit per protein per HMM (CheckM domain markers: E <= 1e-10, domE <= 1e-10)
    best_per_prot = {{}}  # prot_name -> (score, marker_name)
    for top_hits in pyhmmer.hmmsearch(hmms, dig_seqs, cpus=threads, E=1e-10, domE=1e-10):
        mname = _as_str(top_hits.query.name)
        for hit in top_hits:
            if not hit.included:
                continue
            pname = _as_str(hit.name)
            prev = best_per_prot.get(pname)
            if prev is None or hit.score > prev[0]:
                best_per_prot[pname] = (hit.score, mname)
    for pname, (_, mname) in best_per_prot.items():
        cid = pname.rsplit('__g', 1)[0]
        contig_markers.setdefault(cid, []).append(mname)

with open(fna_path) as f:
    cur = None
    buf = []
    for line in f:
        if line.startswith('>'):
            if cur is not None:
                batch.append((cur, ''.join(buf)))
                total_contigs += 1
                if len(batch) >= batch_size:
                    process_batch(batch)
                    print(f"  Processed {{total_contigs:,}} contigs ({{total_genes:,}} genes, {{len(contig_markers):,}} marker-bearing) in {{time.time()-t1:.1f}}s", flush=True)
                    batch = []
            cur = line[1:].split()[0]
            buf = []
        else:
            buf.append(line.strip())
    if cur is not None:
        batch.append((cur, ''.join(buf)))
        total_contigs += 1
    if batch:
        process_batch(batch)

# Keep list (preserving duplicates on same contig if any!)
out_path.write_text(json.dumps(contig_markers))
print(f"  Saved {{out_path}} ({{len(contig_markers):,}} marker contigs, {{total_genes:,}} genes) in {{time.time()-t0:.1f}}s", flush=True)
""")
    subprocess.run([str(BINNY_PYTHON), str(worker_script)], check=True)


def step3_kraken2_taxonomy(outdir: Path, threads: int):
    tax_tsv = outdir / "taxonomy_1kb.tsv"
    if tax_tsv.exists():
        print(f"[SKIP] {tax_tsv} already exists", flush=True)
        return

    t0 = time.time()
    fna_path = outdir / "contigs_1kb.fna"
    k2_out = outdir / "kraken2_1kb.out"
    if not k2_out.exists():
        print(f"[3/4] Running Kraken2 on {fna_path} ({threads} threads)...", flush=True)
        subprocess.run([
            str(KRAKEN2_BIN),
            "--db", str(KRAKEN2_DB),
            "--threads", str(threads),
            "--output", str(k2_out),
            "--report", str(outdir / "kraken2_1kb.report"),
            str(fna_path),
        ], check=True)
        print(f"  Kraken2 finished in {time.time()-t0:.1f}s", flush=True)

    # Resolve taxids using ktaxonomy.tsv
    print("  Resolving Kraken2 taxids to 7-rank lineages...", flush=True)
    parent: dict[int, int] = {}
    rank: dict[int, str] = {}
    name: dict[int, str] = {}
    with open(KRAKEN2_DB / "ktaxonomy.tsv") as f:
        for line in f:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 5:
                tid = int(parts[0])
                parent[tid] = int(parts[1])
                rank[tid] = parts[2]
                name[tid] = parts[4]

    rank_map = {"D": 0, "P": 1, "C": 2, "O": 3, "F": 4, "G": 5, "S": 6}
    lineage_cache: dict[int, list[str]] = {}

    def get_lineage(tid: int) -> list[str]:
        if tid in lineage_cache:
            return lineage_cache[tid]
        res = ["", "", "", "", "", "", ""]
        cur = tid
        seen = set()
        while cur and cur != 1 and cur not in seen:
            seen.add(cur)
            r = rank.get(cur, "")
            if r in rank_map:
                res[rank_map[r]] = name.get(cur, "")
            cur = parent.get(cur, 0)
        lineage_cache[tid] = res
        return res

    n_classified = 0
    n_total = 0
    with open(k2_out) as fin, open(tax_tsv, "w") as fout:
        fout.write("contig\ttaxid\tdomain\tphylum\tclass\torder\tfamily\tgenus\tspecies\n")
        for line in fin:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            n_total += 1
            if parts[0] != "C":
                continue
            tid = int(parts[2])
            if tid == 0:
                continue
            lin = get_lineage(tid)
            if any(lin):
                n_classified += 1
                fout.write(f"{parts[1]}\t{tid}\t" + "\t".join(lin) + "\n")

    print(f"  Saved {tax_tsv}: {n_classified:,}/{n_total:,} classified ({100*n_classified/max(n_total,1):.1f}%) in {time.time()-t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("/data/scratch/nclb_cami2_cache"))
    parser.add_argument("--min-len", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    step1_extract_fasta_and_tnf(args.outdir, args.min_len, args.threads)
    step2_extract_domain_markers(args.outdir, args.threads)
    step3_kraken2_taxonomy(args.outdir, args.threads)
    print("[DONE] CAMI II Marine leak-free feature cache complete!", flush=True)


if __name__ == "__main__":
    main()
