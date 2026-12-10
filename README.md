# No Contig Left Behind (NCLB)

**LLM-only metagenome-assembled genome (MAG) refinement harness.**

NCLB pairs frontier and fast tool-calling LLMs (Claude 5.5 Opus, Sonnet, Haiku) with a fast, leak-free NumPy/scikit-learn metagenomics workbench so the **LLM itself** inspects every flagged bin, diagnoses chimeras and stealth contamination, splits multi-genome mixtures, merges over-split fragments and secondary chromosomes/chromids, recruits missing unbinned contigs, and rescues unbinned genomes—with dry-run previews and transactional rollback on every edit.

![CAMI II Marine Benchmark Summary](docs/cami2_benchmark_summary.png)

## Headline Results — CAMI II Marine (AMBER-Exact, ≥200 kb, Zero Data Leakage)

Evaluated across **all 350,238 contigs (2.08 Gbp, ≥1 kb)** of the CAMI II Marine short-read pooled gold-standard assembly using strictly observable features (136-dim canonical TNF, GC%, pooled read depth, calibrated CheckM domain-level collocated markers via `pyrodigal` + `pyhmmer`, and Kraken2 taxonomy). Ground-truth genome labels are never exposed to the harness.

| Mode / Binner | Model | Raw HQ → +NCLB HQ | Δ HQ | Raw MQ → +NCLB MQ | Δ MQ | F1 Before → After | Purity After | Gained / Lost HQ | API Spend |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LLM Ensemble (CONCOCT + 6)** | Tiered + Opus | 79 → **338** | **+259 (+328%)** | 137 → **467** | **+330** | 0.670 → **0.876** | 91.0% | +261 / -2 | $24.55 |
| **CONCOCT** *(single-binner)* | Sonnet 5.5 | 79 → **330** | **+251 (+318%)** | 137 → **462** | **+325** | 0.670 → **0.878** | 90.0% | +252 / -1 | $22.63 |
| **CONCOCT** *(single-binner)* | Haiku 5.5 | 79 → **308** | **+229 (+290%)** | 137 → **438** | **+301** | 0.670 → **0.861** | 87.7% | +231 / -2 | **$2.27** |
| **UltraBinner** *(single-binner)* | Sonnet 5.5 | 261 → **315** | **+54 (+21%)** | 389 → **455** | **+66** | 0.872 → **0.891** | 92.7% | +55 / -1 | $25.05 |
| **VAMB** *(single-binner)* | Opus 5.5 | 260 → **314** | **+54 (+21%)** | 353 → **432** | **+79** | 0.883 → **0.929** | **97.9%** | +59 / -5 | $24.11 |
| **MetaBinner** *(single-binner)* | Haiku 5.5 | 239 → **312** | **+73 (+31%)** | 353 → **450** | **+97** | 0.802 → **0.838** | 88.0% | +77 / -4 | **$3.00** |
| **VAMB** *(single-binner)* | Sonnet 5.5 | 260 → **305** | **+45 (+17%)** | 353 → **415** | **+62** | 0.883 → **0.928** | 97.8% | +50 / -5 | $16.35 |
| **VAMB** *(single-binner)* | Haiku 5.5 | 260 → **300** | **+40 (+15%)** | 353 → **409** | **+56** | 0.883 → **0.916** | 95.5% | +43 / -3 | **$1.23** |
| **MaxBin2** *(single-binner)* | Sonnet 5.5 | 176 → **236** | **+60 (+34%)** | 267 → **359** | **+92** | 0.818 → **0.850** | 88.9% | **+60 / -0** | $23.31 |
| **Binny** *(single-binner)* | Haiku 5.5 | 215 → **228** | **+13 (+6%)** | 341 → **356** | **+15** | 0.938 → **0.942** | **98.2%** | +14 / -1 | **$0.63** |
| **MetaBAT2** *(single-binner)* | Sonnet 5.5 | 130 → **206** | **+76 (+58%)** | 162 → **257** | **+95** | 0.849 → **0.927** | 96.6% | +77 / -1 | $11.40 |
| *8-Binner Theoretical Oracle Union* | *—* | *338 HQ* | *—* | *474 MQ* | *—* | *—* | *—* | *—* | *—* |

- **Matches the 8-binner theoretical oracle union (338 HQ MAGs)** via LLM-only multi-binner synthesis, starting from CONCOCT (79 HQ).
- **Sub-cent genome recovery with Haiku 5.5**: lifts CONCOCT from 79 → 308 HQ for **$2.27 total ($0.0099 per new HQ MAG)** and VAMB from 260 → 300 HQ for **$1.23 total ($0.031 per new HQ MAG)**.
- **Strictly monotonic frontier scaling**: on full VAMB, HQ MAGs scale `260 (raw) → 300 (Haiku) → 305 (Sonnet) → 314 (Opus)` and MQ scales `353 → 409 → 415 → 432`.
- **Strong gains on novel taxa**: on single-binner CONCOCT, novel (non-`known_strain`) HQ MAGs jump **3.35×** (`17 → 57`), including `new_strain` (`11 → 32`), `new_species` (`3 → 18`), `new_genus` (`0 → 1`), `new_family` (`2 → 3`), and `new_order` (`1 → 3`).

See [BENCHMARK_CAMI2.md](BENCHMARK_CAMI2.md) for the complete scientific benchmark report, ablations, error analysis, and cost/caching telemetry.

---

## Architecture

Every bin edit (`remove_contigs`, `split_bin`, `merge_bins`, `recruit_contigs`, `create_bin`, `rollback`) is invoked exclusively by the LLM via native Anthropic tool calls with 3-point prompt caching (>99.9% cache-read vs uncached input ratio).

```
                     ┌─────────────────────────────────────────┐
  Metagenome Inputs  │        MetagenomeWorkspace              │
  • Contigs FASTA    │  • L2-norm & CLR 136-dim TNF, GC%       │
  • Depth table      │  • Single/multi-sample log2 depth       │
  • CheckM markers   │  • Calibrated CheckM collocated scoring │
  • Taxonomy TSV     │  • 7-rank taxonomy + stealth tail score │
  • Initial bins     │  • Transactional snapshots & rollback   │
  • [Extra binners]  └────────────────────┬────────────────────┘
                                          │
      ┌───────────────────────────────────┼───────────────────────────────────┐
      ▼                                   ▼                                   ▼
 Phase 1: Purify & Split          Phase 2: Global Merge             Phase 3: Recruitment
 (Parallel BinScopedWorkspace,    (Synchronized workers;            (Synchronized workers;
  recursive --p1-rounds)           chromid/megaplasmid surfacing)    near-HQ priority queue)
      │                                                                       │
      └──────────────────────────────► Phase 4: Unbinned Rescue + Phase 4b Polish
                                       (Ensemble mode: strain-aware adoption + purification)
```

### Workbench Tools (`lib/nclb/harness/tools.py`)

| Phase | Tools Exposed to the LLM |
|---|---|
| **Phase 1 (Purify/Split)** | `inspect_bin`, `analyze_bin_structure` (GMM with 1-vs-k BIC gain & KMeans up to k=10), `inspect_taxonomy_groups`, `inspect_duplicated_markers`, `find_outlier_contigs` (with unweighted `outliers:stealth_tail`), `select_contigs`, `refine_partition_by_centroid`, `inspect_binner_agreement` *(ensemble only)*, `preview_remove`, `preview_split`, `remove_contigs`, `split_bin`, `rollback`, `finish` |
| **Phase 2 (Merge)** | `find_merge_candidates` (with marine chromid/megaplasmid detection), `preview_merge`, `merge_bins`, `rollback`, `finish` |
| **Phase 3 (Recruit)** | `find_recruitment_candidates` (`recruit:missing_markers`, `recruit:strict`, `recruit:tax_confirmed`, `recruit:binner_supported`), `preview_recruit`, `recruit_contigs`, `rollback`, `finish` |
| **Phase 4 (Rescue)** | `check_candidate_overlap`, `create_bin`, `finish` *(followed by automatic Phase 4b purification on rescued bins with residual contamination)* |

---

## Installation

Requires Python 3.10+ and an `ANTHROPIC_API_KEY` (read from environment or `.env`).

```bash
git clone https://github.com/rec3141/nclb.git
cd nclb
pip install -e .

# Optional: marker computation (pyrodigal + pyhmmer) & benchmark plotting
pip install -e ".[markers,plots]"

# Set API key (never commit .env!)
echo "ANTHROPIC_API_KEY=<your-anthropic-api-key>" > .env && chmod 600 .env
```

---

## Usage

### 1. Any Metagenome Assembly (Universal Mode)

```bash
python3 bin/nclb_refine.py \
  --fasta assembly.fasta.gz \
  --binner initial_contig2bin.tsv \
  --depths jgi_depths.txt \
  --markers markers.tsv \
  --taxonomy kraken2_taxonomy.tsv \
  --model claude-sonnet-5-5 \
  --model-fast claude-haiku-5-5 \
  --budget 15.0 \
  --workers 8 \
  --outdir results/refined
```

Supported formats:
- **`--binner` / `--extra-binners`**: 2-column `contig_id<TAB>bin_id` TSV or CAMI `.binning` format.
- **`--depths`**: MetaBAT2/JGI `jgi_summarize_bam_contig_depths` format, CoverM TSV, or plain `contig_id<TAB>depth1...` TSV.
- **`--markers`**: JSON `{contig_id: [marker, ...]}` or 2-column `contig_id<TAB>marker` (or `contig_id_orf<TAB>marker`) TSV; optional `--marker-sets` CheckM collocated JSON.
- **`--taxonomy`**: 9-column Kraken2 resolved lineage TSV or 2-column GTDB-style `d__...;p__...;...` TSV.

### 2. Multi-Binner Ensemble Synthesis + Tiered Model Routing

```bash
python3 bin/nclb_refine.py \
  --fasta assembly.fasta.gz \
  --binner concoct.tsv \
  --extra-binners vamb.tsv,metabat2.tsv,maxbin2.tsv,binny.tsv \
  --p1-rounds 3 \
  --run-rescue \
  --model claude-sonnet-5-5 \
  --model-hard claude-opus-5-5 \
  --model-fast claude-haiku-5-5 \
  --budget 20.0 \
  --outdir results/ensemble_refined
```

### 3. Ultra-Low-Cost Mode (~$1–$3 for Full Metagenome)

```bash
python3 bin/nclb_refine.py \
  --fasta assembly.fasta.gz \
  --binner vamb.tsv \
  --depths depths.txt \
  --markers markers.json \
  --taxonomy taxonomy.tsv \
  --model claude-haiku-5-5 \
  --budget 5.0 \
  --outdir results/haiku_refined
```

### 4. Reproducing CAMI II Marine Benchmarks

```bash
# 1. Build leak-free feature cache (observable features only; zero ground truth)
python3 scripts/prepare_cami2_cache.py
python3 scripts/recompute_markers_calibrated.py

# 2. Run NCLB v3 refinement + AMBER-exact ground-truth evaluation
python3 bin/nclb_refine.py \
  --binner vamb \
  --p1-rounds 2 \
  --model claude-sonnet-5-5 \
  --budget 20.0 --workers 8 \
  --outdir /data/scratch/nclb_runs/vamb_sonnet \
  --eval-cami2

# 3. Aggregate all runs and regenerate plots
python3 scripts/summarize_benchmarks.py
```

---

## Repository Structure

```
nclb/
├── bin/
│   ├── nclb_refine.py              # Primary NCLB v3 LLM-only MAG refinement CLI
│   ├── nclb_gather.py              # Legacy danaSeq Gathering 1 (animist pipeline)
│   ├── nclb_converse.py            # Legacy danaSeq Gathering 2
│   ├── nclb_integrate.py           # Legacy danaSeq Gathering 3
│   └── nclb_elders.py              # Legacy phylogenetic Elder tools
├── lib/nclb/
│   ├── harness/
│   │   ├── workspace.py            # Vectorized MetagenomeWorkspace & calibrated CheckM scoring
│   │   ├── tools.py                # BinScopedWorkspace & HarnessToolkit (Anthropic tool schemas)
│   │   ├── llm.py                  # Anthropic Messages API runner, 3-point caching, BudgetTracker
│   │   ├── prompts.py              # Biology-first system & task prompts for Phases 1–4
│   │   └── engine.py               # Parallel multi-phase RefinementEngine & tiered model router
│   ├── benchmark/
│   │   └── cami2.py                # Strictly isolated AMBER-exact CAMI II Marine evaluator
│   └── ...                         # Legacy animist modules (identity, valence, graph, llm)
├── scripts/
│   ├── prepare_cami2_cache.py      # Leak-free CAMI II Marine TNF/GC/depth/taxonomy builder
│   ├── recompute_markers_calibrated.py  # Exact CheckM Pfam GA + TIGRFAM TC HMM marker caller
│   ├── build_dev_set.py            # Stratified 50-bin dev-set generator
│   ├── eval_cami2.py               # Standalone AMBER-exact evaluator CLI
│   └── summarize_benchmarks.py     # Benchmark aggregator & publication plot generator
├── tests/
│   ├── test_harness.py             # Unit tests for workspace, tools, stealth tails, rescue, routing, budget
│   ├── test_identity.py            # Legacy danaSeq smoke test (auto-skipped if fixture absent)
│   └── test_valence.py             # Legacy danaSeq smoke test (auto-skipped if fixture absent)
├── docs/
│   └── cami2_benchmark_summary.png # 3-panel CAMI II Marine benchmark summary figure
└── BENCHMARK_CAMI2.md              # Full CAMI II Marine scientific benchmark report
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT
