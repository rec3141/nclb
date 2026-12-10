# NCLB v3 — Frozen Out-of-Sample Benchmark on CAMI III Human Gut Toy

All CAMI III runs were executed strictly **frozen at commit `148bc05`** with zero prompt, threshold, or heuristic modifications after CAMI II Marine development.

## Dataset & Leak-Free Cache

- **Assembly**: CAMI III Human Gut Toy short-read pooled gold-standard assembly (`gsa_short`; 6,140,132 total contigs, 3.92 Gb total, of which 2.90 Gb belong to 2,077 microbial genomes and 1.02 Gb to human host `TAXID 9606`).
- **Indexed workspace (≥1 kb)**: 240,001 contigs (2,088,085,622 bp).
- **Differential coverage**: Independent 20-sample short-read mapping (`minimap2 -x sr` + `jgi_summarize_bam_contig_depths`).
- **Markers**: Pyrodigal + PyHMMER against CheckM Bacteria/Archaea HMMs with exact Pfam `GA` and TIGRFAM `TC` cutoffs and ≥50% HMM alignment coverage (14,820 marker contigs across 2,056,257 predicted genes).
- **Taxonomy**: Kraken 2 classified 160,477 / 240,001 contigs ≥1 kb (66.9%) across domain–species ranks.
- **Offline evaluation**: `lib/nclb/benchmark/cami3.py` (≥200 kb bins, excluding human host `TAXID 9606`/`hASV*` from microbial MAG counts while penalizing host DNA inside microbial bins as contamination).

## Results (≥200 kb bins)

| Method | Model / Mode | Taxonomy | Tracked USD | Bins | HQ (90/5) | Q70 (70/10) | MQ (50/10) | Purity | F1 | Correct DNA | Split |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MaxBin 2 (raw) | — | — | — | 233 | 26 | 39 | 45 | 61.5% | 60.5% | 15.3% | 33 |
| **MaxBin 2 + NCLB** | Haiku 5.5 | Kraken 2 | **$1.32** | 255 | **40 (+14)** | **70 (+31)** | **80 (+35)** | 68.9% | 62.3% | 15.9% | 39 |
| LorBin (raw) | — | — | — | 863 | 138 | 222 | 248 | 83.6% | 67.1% | 49.2% | 170 |
| VAMB (raw) | — | — | — | 398 | 140 | 184 | 194 | 61.7% | 73.9% | 38.4% | 48 |
| DAS Tool (5-binner) | — | — | — | 311 | 145 | 222 | 230 | 93.1% | 89.8% | 31.2% | 8 |
| SemiBin2 (raw) | — | — | — | 717 | 151 | 225 | 245 | 76.8% | 69.8% | 49.1% | 124 |
| MetaBAT 2 (raw) | — | — | — | 454 | 152 | 213 | 230 | 66.7% | 75.8% | 40.7% | 68 |
| Binette (CheckM2 5-binner) | — | — | — | 311 | 180 | 247 | 264 | 96.5% | 91.3% | 31.8% | 2 |
| **VAMB + NCLB (`--no-taxonomy`)** | Tiered 5.5 | **None** | **$7.75** | 474 | **178 (+38)** | **249 (+65)** | **265 (+71)** | 73.8% | 79.7% | 43.9% | 63 |
| **VAMB + NCLB (+Kraken 2)** | Tiered 5.5 | Kraken 2 | **$8.94** | 450 | **181 (+41)** | **252 (+68)** | **265 (+71)** | 74.3% | 80.8% | 43.4% | 53 |
| **Binette + NCLB** | Tiered 5.5 | Kraken 2 | **$1.74** | 311 | **181 (+1)** | **255 (+8)** | **266 (+2)** | 96.6% | 91.4% | 32.0% | 2 |
| **Binette Ensemble + NCLB** | Tiered 5.5 | Kraken 2 | **$2.86** | 314 | **181 (+1)** | **255 (+8)** | **266 (+2)** | 96.3% | 91.1% | 32.4% | 1 |
| **Pure 5-Binner LLM Ensemble** (VAMB + 4 raw) | Opus/Sonnet/Haiku | Kraken 2 | **$23.87** | 510 | **196 (+56)** | **278 (+94)** | **298 (+104)** | 76.6% | 80.9% | **47.2%** | 78 |
| *5-Raw-Single-Binner Oracle Union* | *(non-constructive)* | — | — | — | *223* | — | *311* | — | — | — | — |

## Key Findings

1. **Taxonomy-disabled ablation (`--no-taxonomy`)**: Removing Kraken 2 completely on VAMB still captured **92.7% of the HQ gain (+38 of +41)** and **100% of the MQ gain (+71 of +71)** for $7.75 using TNF, GC, 20-sample JGI depths, and calibrated CheckM markers alone. Adding Kraken 2 (66.9% classified) added +3 HQ and cut Q5 regressions from 59 → 43 and HQ losses from 3 → 1.
2. **Single-binner VAMB + NCLB beat CheckM2-based Binette**: 181 HQ / 252 Q70 / 265 MQ ($8.94) vs Binette's 180 HQ / 247 Q70 / 264 MQ without seeing any other binner.
3. **Pure 5-Binner LLM Ensemble beat both DAS Tool and Binette**: Combining VAMB with votes from SemiBin2, LorBin, MetaBAT 2, and MaxBin 2 (zero CheckM2, zero DAS Tool, zero Binette) reached **196 HQ / 278 Q70 / 298 MQ** (+51 HQ over DAS Tool, +16 HQ / +34 MQ over Binette; 58 gained HQ, 2 lost HQ; 8 HQ and 7 MQ genomes absent from every raw single binner) and recovered **47.2%** of microbial truth DNA (vs 31.8% for Binette).
4. **Total CAMI III Spend**: **$46.48 / $50.00** across all 7 runs (9,297 API calls; 79,340,664 cache-read tokens = 77.7% of 102,078,375 total input tokens; 4,052,016 output tokens).

## Assembly-Wide `fastsne` Embeddings

![CAMI III Human Gut fastsne grid](docs/cami3_fastsne_grid.png)
![CAMI II Marine fastsne grid](docs/cami2_fastsne_grid.png)
