"""Parallel multi-phase LLM-only MAG refinement engine.

Orchestrates:
  Phase 1 (Purify & Split): Parallel per-bin agents (isolated BinScopedWorkspace per worker,
      committed atomically after each bin finishes).
  Phase 2 (Merge): Global fragment-merging over incomplete bins (synchronized so merged bins
      don't collide).
  Phase 3 (Recruit): Global unbinned-contig rescue into incomplete / near-HQ bins.
  Optional Multi-Cycle: Repeat Phase 1 on newly merged/split bins if needed.

Every bin edit is decided exclusively by the LLM via HarnessToolkit tool calls.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .llm import AnthropicAgentRunner, BudgetExceededError, BudgetTracker
from .prompts import (
    MERGE_SYSTEM,
    PURIFY_SPLIT_SYSTEM,
    RECRUIT_SYSTEM,
    RESCUE_SYSTEM,
    build_merge_prompt,
    build_purify_split_prompt,
    build_recruit_prompt,
    build_rescue_prompt,
)
from .tools import BinScopedWorkspace, HarnessToolkit
from .workspace import BinMetrics, MetagenomeWorkspace


@dataclass
class RefinementConfig:
    """Configuration for an LLM-only MAG refinement run."""

    # Models (supports single model or tiered routing!)
    model_default: str = "claude-sonnet-5-5"
    model_hard: Optional[str] = None      # e.g. claude-opus-5-5 for high-contam chimeras
    model_fast: Optional[str] = None      # e.g. claude-haiku-5-5 for merge/recruit or easy bins

    # Budget & execution
    max_budget_usd: float = 20.0
    max_workers: int = 8
    max_turns_p1: int = 12
    max_turns_p2: int = 6
    max_turns_p3: int = 6
    max_p1_rounds: int = 2                # Recursive Phase 1 pass on still-contaminated split daughters!

    # Scope & triage (purely observable thresholds — zero ground truth!)
    min_bin_bp: int = 200_000
    run_phase1: bool = True
    run_phase2: bool = True
    run_phase3: bool = True
    run_phase4_rescue: bool = False       # Only used in multi-binner ensemble mode
    max_bins_p4: Optional[int] = None
    only_flagged_phase1: bool = True      # Skip bins that are obviously clean by observable metrics
    phase1_contam_threshold: float = 3.0  # Trigger P1 if CheckM contam >= this
    phase1_purity_threshold: float = 0.88 # Trigger P1 if classified >=15% and family/phylum purity < this
    phase1_gc_std_threshold: float = 0.045
    phase1_depth_mad_threshold: float = 0.65
    phase2_max_compl: float = 92.0        # Only check merges for bins with CheckM compl < this
    phase2_min_bp: int = 150_000
    phase3_max_compl: float = 95.0        # Only recruit into bins with CheckM compl < this
    phase3_max_contam: float = 6.0        # Only recruit into clean/nearly-clean bins
    max_bins_p1: Optional[int] = None
    max_bins_p2: Optional[int] = None
    max_bins_p3: Optional[int] = None
    target_bin_ids: Optional[list[str]] = None  # Optional explicit bin subset (for dev-set tests)

    # Checkpointing
    outdir: Optional[Path] = None
    verbose: bool = True


class RefinementEngine:
    """Coordinates parallel LLM-only MAG refinement on a MetagenomeWorkspace."""

    def __init__(self, ws: MetagenomeWorkspace, config: RefinementConfig):
        self.ws = ws
        self.config = config
        self.budget = BudgetTracker(max_usd=config.max_budget_usd)
        self.runner = AnthropicAgentRunner(budget=self.budget)
        self.sessions_log: list[dict] = []

    def _log(self, msg: str) -> None:
        if self.config.verbose:
            print(msg, file=sys.stderr, flush=True)

    def _append_jsonl(self, record: dict) -> None:
        if self.config.outdir:
            self.config.outdir.mkdir(parents=True, exist_ok=True)
            with open(self.config.outdir / "sessions.jsonl", "a") as f:
                f.write(json.dumps(record, default=str) + "\n")

    def _select_model(self, phase: str, m: BinMetrics) -> str:
        cfg = self.config
        if phase == "purify_split":
            if cfg.model_hard and (m.contamination >= 10.0 or "PHYLUM_CHIMERA" in m.flags or "OVERSIZED_CHIMERA_CANDIDATE" in m.flags):
                return cfg.model_hard
            if cfg.model_fast and m.contamination < 5.0 and not any(f in m.flags for f in ("PHYLUM_CHIMERA", "FAMILY_CHIMERA")):
                return cfg.model_fast
            return cfg.model_default
        if phase in ("merge", "recruit", "rescue"):
            return cfg.model_fast or cfg.model_default
        return cfg.model_default

    def _needs_phase1(self, m: BinMetrics) -> bool:
        if not self.config.only_flagged_phase1:
            return True
        if m.contamination >= self.config.phase1_contam_threshold:
            return True
        if m.outlier_tail_frac >= 0.035:
            return True
        if m.classified_bp_frac >= 0.15:
            if m.purity_by_rank.get("phylum", 1.0) < 0.92:
                return True
            if m.purity_by_rank.get("family", 1.0) < self.config.phase1_purity_threshold:
                return True
            if m.purity_by_rank.get("genus", 1.0) < 0.72 and m.classified_bp_frac >= 0.30:
                return True
        if m.gc_std >= self.config.phase1_gc_std_threshold:
            return True
        if m.depth_log2_mad >= self.config.phase1_depth_mad_threshold:
            return True
        if m.total_bp > 7_500_000:
            return True
        return False

    # ------------------------------------------------------------------
    # Phase 1: Parallel Purify & Split
    # ------------------------------------------------------------------

    def run_phase1(self) -> list[dict]:
        t0 = time.time()
        all_bins = (
            [b for b in self.config.target_bin_ids if b in self.ws.bin_to_contigs]
            if self.config.target_bin_ids is not None
            else sorted(self.ws.bin_to_contigs.keys())
        )

        # Compute initial observable metrics & prioritize highest-impact suspects first
        candidates: list[tuple[float, str, BinMetrics]] = []
        n_skipped_clean = 0
        for bid in all_bins:
            m = self.ws.bin_metrics(bid)
            if m.total_bp < self.config.min_bin_bp:
                continue
            if not self._needs_phase1(m):
                n_skipped_clean += 1
                continue
            # Prioritize high-completeness contaminated bins & clear chimeras first!
            priority = (
                m.contamination * 2.0
                + (50.0 if m.completeness >= 70.0 and m.contamination >= 5.0 else 0.0)
                + (30.0 if "PHYLUM_CHIMERA" in m.flags else 0.0)
                + (20.0 if "FAMILY_CHIMERA" in m.flags else 0.0)
                + m.completeness * 0.3
            )
            candidates.append((priority, bid, m))

        candidates.sort(key=lambda x: -x[0])
        if self.config.max_bins_p1 is not None:
            candidates = candidates[: self.config.max_bins_p1]

        self._log(
            f"[Phase 1: Purify/Split] {len(candidates)} bins selected "
            f"(skipped {n_skipped_clean} clean bins >= {self.config.min_bin_bp:,}bp), "
            f"workers={self.config.max_workers}, budget=${self.budget.max_usd:.2f}"
        )

        def _worker(item: tuple[float, str, BinMetrics]) -> tuple[BinScopedWorkspace, dict]:
            _, bid, m = item
            scoped = BinScopedWorkspace(self.ws, bid)
            toolkit = HarnessToolkit(scoped, phase="purify_split")
            model = self._select_model("purify_split", m)
            init_card = toolkit.inspect_bin(bid)
            prompt = build_purify_split_prompt(
                bid, init_card, has_extra_binners=bool(self.ws.binner_votes)
            )
            res = self.runner.run_session(
                model=model,
                system_prompt=PURIFY_SPLIT_SYSTEM,
                user_prompt=prompt,
                toolkit=toolkit,
                max_turns=self.config.max_turns_p1,
            )
            res["phase"] = "phase1_purify_split"
            res["bin_id"] = bid
            res["before"] = m.to_compact_dict()
            res["final_local_bins"] = {
                fb: scoped.bin_metrics(fb).to_compact_dict()
                for fb in scoped.bin_to_contigs
            }
            res["ops"] = [
                {k: v for k, v in op.items() if k not in ("before", "after")}
                for op in scoped.audit_log
            ]
            return scoped, res

        results = []
        round_candidates = candidates
        for p1_round in range(1, self.config.max_p1_rounds + 1):
            if not round_candidates:
                break
            if p1_round > 1:
                self._log(f"[Phase 1 Round {p1_round}: Recursive Split/Purify] {len(round_candidates)} newly split contaminated daughters")
            done = 0
            next_round_bins: list[str] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.config.max_workers) as ex:
                futures = {ex.submit(_worker, item): item[1] for item in round_candidates}
                for fut in concurrent.futures.as_completed(futures):
                    bid = futures[fut]
                    done += 1
                    try:
                        scoped, res = fut.result()
                        commit_info = scoped.commit_to_parent()
                        res["p1_round"] = p1_round
                        results.append(res)
                        self.sessions_log.append(res)
                        self._append_jsonl(res)
                        # Queue any newly split daughters that are still contaminated for next round!
                        if len(commit_info["final_bins"]) > 1:
                            for fb in commit_info["final_bins"]:
                                if fb in self.ws.bin_to_contigs:
                                    fm = self.ws.bin_metrics(fb)
                                    if fm.total_bp >= self.config.min_bin_bp and fm.contamination >= 6.0:
                                        next_round_bins.append(fb)
                        b = res["before"]
                        after_str = ", ".join(
                            f"{fb}(C={fm['completeness']:.0f}% X={fm['contamination']:.1f}%)"
                            for fb, fm in res["final_local_bins"].items()
                        )
                        self._log(
                            f"  [P1r{p1_round} {done:3d}/{len(round_candidates)}] {bid:35s} | "
                            f"before C={b['completeness']:5.1f}% X={b['contamination']:5.1f}% -> "
                            f"{res['verdict']:14s} [{after_str[:70]}] "
                            f"({res['turns']}t/{res['tool_calls']}tc ${res['cost_usd']:.4f} | total ${self.budget.spent_usd:.2f})"
                        )
                    except BudgetExceededError:
                        self._log(f"  [P1] Budget cap reached at ${self.budget.spent_usd:.2f}; stopping Phase 1.")
                        next_round_bins = []
                        break
                    except Exception as e:
                        self._log(f"  [P1 ERROR] {bid}: {type(e).__name__}: {e}")

            round_candidates = []
            for fb in sorted(set(next_round_bins)):
                if fb in self.ws.bin_to_contigs:
                    fm = self.ws.bin_metrics(fb)
                    round_candidates.append((fm.contamination * 2.0 + fm.completeness * 0.3, fb, fm))
            round_candidates.sort(key=lambda x: -x[0])

        self._log(f"[Phase 1 DONE] {len(results)} sessions across up to {self.config.max_p1_rounds} rounds in {time.time()-t0:.1f}s | spend=${self.budget.spent_usd:.2f}")
        return results

    # ------------------------------------------------------------------
    # Phase 2: Global Merge of Over-Split Fragments
    # ------------------------------------------------------------------

    def run_phase2(self) -> list[dict]:
        t0 = time.time()
        # Pre-filter to bins that actually have a plausible merge partner in TNF/GC/marker space
        # (Zero LLM waste on singleton bins with no close neighbor!)
        probe_tk = HarnessToolkit(self.ws, phase="merge")
        probe_tk._ensure_bin_centroids()

        active_bins = sorted(self.ws.bin_to_contigs.keys())
        if self.config.target_bin_ids is not None:
            # Allow original target bins + any split daughters created from them!
            prefixes = tuple(self.config.target_bin_ids)
            active_bins = [
                b for b in active_bins
                if b in self.config.target_bin_ids or any(b.startswith(p + "__s") for p in prefixes)
            ]

        candidates: list[tuple[float, str, BinMetrics]] = []
        for bid in active_bins:
            m = self.ws.bin_metrics(bid)
            if m.total_bp < self.config.phase2_min_bp:
                continue
            if m.completeness >= self.config.phase2_max_compl or m.contamination > 6.0:
                continue
            # Quick check if any candidate passes minimal geometric plausibility
            mc = probe_tk.find_merge_candidates(bid, top_n=3)
            plausible = [
                c for c in mc.get("candidates", [])
                if c["merged_contam"] <= 6.0
                and c["depth_log2_diff"] <= 1.0
                and (
                    (
                        c["tnf_cos"] >= 0.970
                        and c["gc_diff"] <= 0.030
                        and (
                            c["compl_gain_vs_best"] >= 2.0
                            or (c["tnf_cos"] >= 0.985 and c["gc_diff"] <= 0.02 and c["depth_log2_diff"] <= 0.45 and c["bp_b"] >= 150_000 and c["shared_markers"] == 0)
                        )
                    )
                    or (
                        c.get("chromid_or_plasmid_match")
                        and c["depth_log2_diff"] <= 0.18
                        and c["same_genus"]
                        and c["shared_markers"] == 0
                    )
                )
            ]
            if plausible:
                best_gain = max(c["compl_gain_vs_best"] for c in plausible)
                candidates.append((best_gain + (20.0 if any(c["merged_compl"] >= 90.0 for c in plausible) else 0.0), bid, m))

        candidates.sort(key=lambda x: -x[0])
        if self.config.max_bins_p2 is not None:
            candidates = candidates[: self.config.max_bins_p2]

        p2_workers = min(self.config.max_workers, 6)
        self._log(f"[Phase 2: Merge] {len(candidates)} incomplete bins have plausible merge partners (workers={p2_workers})")

        ws_lock = threading.Lock()

        class _LockedP2Toolkit:
            def __init__(self, inner: HarnessToolkit):
                self._inner = inner

            def __getattr__(self, name: str):
                return getattr(self._inner, name)

            @property
            def finished(self) -> bool:
                return self._inner.finished

            @property
            def finish_payload(self):
                return self._inner.finish_payload

            def dispatch(self, name: str, args: dict) -> dict:
                with ws_lock:
                    return self._inner.dispatch(name, args)

        def _p2_worker(item: tuple[float, str, BinMetrics]) -> Optional[dict]:
            _, bid, _ = item
            with ws_lock:
                if bid not in self.ws.bin_to_contigs:
                    return None
                m = self.ws.bin_metrics(bid)
                if m.completeness >= self.config.phase2_max_compl:
                    return None
                toolkit = _LockedP2Toolkit(HarnessToolkit(self.ws, phase="merge"))
            model = self._select_model("merge", m)
            prompt = build_merge_prompt(bid, m.to_compact_dict())
            res = self.runner.run_session(
                model=model,
                system_prompt=MERGE_SYSTEM,
                user_prompt=prompt,
                toolkit=toolkit,
                max_turns=self.config.max_turns_p2,
            )
            with ws_lock:
                after_m = self.ws.bin_metrics(bid).to_compact_dict() if bid in self.ws.bin_to_contigs else None
            res["phase"] = "phase2_merge"
            res["bin_id"] = bid
            res["before"] = m.to_compact_dict()
            res["after"] = after_m
            return res

        results = []
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=p2_workers) as ex:
            futures = {ex.submit(_p2_worker, item): item[1] for item in candidates}
            for fut in concurrent.futures.as_completed(futures):
                bid = futures[fut]
                done += 1
                try:
                    res = fut.result()
                    if res is None:
                        continue
                    results.append(res)
                    self.sessions_log.append(res)
                    self._append_jsonl(res)
                    self._log(
                        f"  [P2 {done:3d}/{len(candidates)}] {bid:35s} -> {res['verdict']:14s} "
                        f"({res['turns']}t/{res['tool_calls']}tc ${res['cost_usd']:.4f} | total ${self.budget.spent_usd:.2f})"
                    )
                except BudgetExceededError:
                    self._log(f"  [P2] Budget cap reached at ${self.budget.spent_usd:.2f}; stopping Phase 2.")
                    break
                except Exception as e:
                    self._log(f"  [P2 ERROR] {bid}: {type(e).__name__}: {e}")

        self._log(f"[Phase 2 DONE] {len(results)} merge checks in {time.time()-t0:.1f}s | spend=${self.budget.spent_usd:.2f}")
        return results

    # ------------------------------------------------------------------
    # Phase 3: Global Recruitment of Unbinned Contigs
    # ------------------------------------------------------------------

    def run_phase3(self) -> list[dict]:
        t0 = time.time()
        active_bins = sorted(self.ws.bin_to_contigs.keys())
        if self.config.target_bin_ids is not None:
            prefixes = tuple(self.config.target_bin_ids)
            active_bins = [
                b for b in active_bins
                if b in self.config.target_bin_ids or any(b.startswith(p + "__s") for p in prefixes)
            ]

        # Prioritize incomplete clean bins (especially 60-90% complete near-HQ bins!)
        probe_tk = HarnessToolkit(self.ws, phase="recruit")
        candidates: list[tuple[float, str, BinMetrics]] = []
        for bid in active_bins:
            m = self.ws.bin_metrics(bid)
            if m.total_bp < self.config.min_bin_bp:
                continue
            if m.completeness >= self.config.phase3_max_compl or m.contamination > self.config.phase3_max_contam:
                continue
            # Quick check if there are any unbinned contigs with missing markers or strict matches
            rc = probe_tk.find_recruitment_candidates(bid, top_n=10)
            tiers = rc.get("tier_summaries", {})
            if not tiers:
                continue
            max_gain = max((t["compl_gain"] for t in tiers.values()), default=0.0)
            max_bp = max((t["bp"] for t in tiers.values()), default=0)
            if max_gain >= 1.5 or max_bp >= 50_000:
                hq_bonus = 80.0 if 70.0 <= m.completeness < 92.0 else 0.0
                mq_bonus = 40.0 if 35.0 <= m.completeness < 50.0 else 0.0
                prio = max_gain * 5.0 + hq_bonus + mq_bonus + min(max_bp / 100_000.0, 20.0)
                candidates.append((prio, bid, m))

        candidates.sort(key=lambda x: -x[0])
        if self.config.max_bins_p3 is not None:
            candidates = candidates[: self.config.max_bins_p3]

        self._log(f"[Phase 3: Recruit] {len(candidates)} clean incomplete bins have unbinned recruitment candidates (workers={min(self.config.max_workers, 6)})")

        ws_lock = threading.Lock()

        class _LockedToolkit:
            """Serializes millisecond workspace access across parallel Phase 3 workers."""
            def __init__(self, inner: HarnessToolkit):
                self._inner = inner

            def __getattr__(self, name: str):
                return getattr(self._inner, name)

            @property
            def finished(self) -> bool:
                return self._inner.finished

            @property
            def finish_payload(self):
                return self._inner.finish_payload

            def dispatch(self, name: str, args: dict) -> dict:
                with ws_lock:
                    return self._inner.dispatch(name, args)

        def _p3_worker(item: tuple[float, str, BinMetrics]) -> Optional[dict]:
            _, bid, _ = item
            with ws_lock:
                if bid not in self.ws.bin_to_contigs:
                    return None
                m = self.ws.bin_metrics(bid)
                toolkit = _LockedToolkit(HarnessToolkit(self.ws, phase="recruit"))
            model = self._select_model("recruit", m)
            prompt = build_recruit_prompt(bid, m.to_compact_dict())
            res = self.runner.run_session(
                model=model,
                system_prompt=RECRUIT_SYSTEM,
                user_prompt=prompt,
                toolkit=toolkit,
                max_turns=self.config.max_turns_p3,
            )
            with ws_lock:
                after_m = self.ws.bin_metrics(bid).to_compact_dict() if bid in self.ws.bin_to_contigs else m.to_compact_dict()
            res["phase"] = "phase3_recruit"
            res["bin_id"] = bid
            res["before"] = m.to_compact_dict()
            res["after"] = after_m
            return res

        results = []
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(self.config.max_workers, 6)) as ex:
            futures = {ex.submit(_p3_worker, item): item[1] for item in candidates}
            for fut in concurrent.futures.as_completed(futures):
                bid = futures[fut]
                done += 1
                try:
                    res = fut.result()
                    if res is None:
                        continue
                    results.append(res)
                    self.sessions_log.append(res)
                    self._append_jsonl(res)
                    b = res["before"]
                    a = res["after"]
                    self._log(
                        f"  [P3 {done:3d}/{len(candidates)}] {bid:35s} | "
                        f"C={b['completeness']:5.1f}%->{a['completeness']:5.1f}% "
                        f"X={b['contamination']:4.1f}%->{a['contamination']:4.1f}% | "
                        f"{res['verdict']:14s} (${res['cost_usd']:.4f} | total ${self.budget.spent_usd:.2f})"
                    )
                except BudgetExceededError:
                    self._log(f"  [P3] Budget cap reached at ${self.budget.spent_usd:.2f}; stopping Phase 3.")
                    break
                except Exception as e:
                    self._log(f"  [P3 ERROR] {bid}: {type(e).__name__}: {e}")

        self._log(f"[Phase 3 DONE] {len(results)} recruitment sessions in {time.time()-t0:.1f}s | spend=${self.budget.spent_usd:.2f}")
        return results

    # ------------------------------------------------------------------
    # Phase 4: LLM Unbinned Genome Rescue (Ensemble Mode)
    # ------------------------------------------------------------------

    def run_phase4_rescue(self) -> list[dict]:
        if not self.ws.binner_votes:
            return []
        t0 = time.time()
        # Collect candidate bins from extra binners whose contigs are largely unbinned
        from collections import defaultdict
        raw_cands: list[tuple[float, str, str, set[int]]] = []
        for bname, votes in self.ws.binner_votes.items():
            by_bin: dict[str, set[int]] = defaultdict(set)
            for idx, bid in votes.items():
                by_bin[bid].add(idx)
            for bid, idxs in by_bin.items():
                unb = {i for i in idxs if i not in self.ws.contig_to_bin}
                if not unb:
                    continue
                unb_bp = int(self.ws.lengths[list(unb)].sum())
                tot_bp = int(self.ws.lengths[list(idxs)].sum())
                if unb_bp < self.config.min_bin_bp or unb_bp / max(tot_bp, 1) < 0.60:
                    continue
                ms = self.ws.score_markers(unb)
                if ms["completeness"] < 45.0 or ms["contamination"] > 10.0:
                    continue
                q5 = ms["completeness"] - 5.0 * ms["contamination"]
                raw_cands.append((q5, bname, f"cand:{bname}:{bid}", idxs))

        # Order highest quality first so if multiple extra binners found the same genome,
        # the cleanest one gets adopted first and later duplicates naturally overlap >40% and get skipped!
        raw_cands.sort(key=lambda x: -x[0])
        if self.config.max_bins_p4 is not None:
            raw_cands = raw_cands[: self.config.max_bins_p4]

        self._log(f"[Phase 4: Unbinned Rescue] {len(raw_cands)} high-quality unbinned ensemble candidates")
        bins_before_p4 = set(self.ws.bin_to_contigs.keys())
        results = []
        for i, (_, bname, cname, idxs) in enumerate(raw_cands, 1):
            # Re-check unbinned fraction dynamically (earlier rescues may have claimed these contigs!)
            unb = {idx for idx in idxs if idx not in self.ws.contig_to_bin}
            unb_bp = int(self.ws.lengths[list(unb)].sum()) if unb else 0
            tot_bp = int(self.ws.lengths[list(idxs)].sum())
            if unb_bp < self.config.min_bin_bp or unb_bp / max(tot_bp, 1) < 0.60:
                continue
            try:
                self.budget.check_budget()
            except BudgetExceededError:
                self._log(f"  [P4] Budget cap reached at ${self.budget.spent_usd:.2f}; stopping Phase 4.")
                break

            m = self.ws.compute_metrics(unb)
            toolkit = HarnessToolkit(self.ws, phase="rescue")
            toolkit.named_groups[cname] = set(idxs)
            model = self._select_model("rescue", m)
            prompt = build_rescue_prompt(cname, bname, m.to_compact_dict())
            res = self.runner.run_session(
                model=model,
                system_prompt=RESCUE_SYSTEM,
                user_prompt=prompt,
                toolkit=toolkit,
                max_turns=5,
            )
            res["phase"] = "phase4_rescue"
            res["candidate"] = cname
            results.append(res)
            self.sessions_log.append(res)
            self._append_jsonl(res)
            self._log(
                f"  [P4 {i:3d}/{len(raw_cands)}] {cname:40s} C={m.completeness:5.1f}% X={m.contamination:4.1f}% -> "
                f"{res['verdict']:14s} (${res['cost_usd']:.4f} | total ${self.budget.spent_usd:.2f})"
            )

        self._log(f"[Phase 4 DONE] {len(results)} rescue evaluations in {time.time()-t0:.1f}s | spend=${self.budget.spent_usd:.2f}")

        # Phase 4b: Polish any newly rescued bins that have residual contamination or stealth tails
        newly_rescued = sorted(set(self.ws.bin_to_contigs.keys()) - bins_before_p4)
        polish_targets = []
        for bid in newly_rescued:
            fm = self.ws.bin_metrics(bid)
            if fm.total_bp >= self.config.min_bin_bp and (
                fm.contamination >= 4.5 or fm.outlier_tail_frac >= 0.08 or len(fm.flags) > 0
            ):
                polish_targets.append((fm.contamination * 2.0 + fm.completeness * 0.3, bid, fm))
        if polish_targets:
            polish_targets.sort(key=lambda x: -x[0])
            self._log(f"[Phase 4b: Rescue Polish] {len(polish_targets)} rescued bins flagged for purification")
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(self.config.max_workers, 6)) as ex:
                futures = {ex.submit(self._run_phase1_bin, bid, m): bid for _, bid, m in polish_targets}
                for fut in concurrent.futures.as_completed(futures):
                    bid = futures[fut]
                    try:
                        res, commit_info = fut.result()
                        if commit_info["mutated"]:
                            self.ws.commit_local_edits(bid, commit_info["final_local_bins"], commit_info["removed_contigs"])
                        res["phase"] = "phase4b_rescue_polish"
                        results.append(res)
                        self.sessions_log.append(res)
                        self._append_jsonl(res)
                        b = res["before"]
                        after_str = ", ".join(
                            f"{fb}(C={fm['completeness']:.0f}% X={fm['contamination']:.1f}%)"
                            for fb, fm in res["final_local_bins"].items()
                        )
                        self._log(
                            f"  [P4b] {bid:35s} | before C={b['completeness']:5.1f}% X={b['contamination']:5.1f}% -> "
                            f"{res['verdict']:14s} [{after_str[:70]}] (${res['cost_usd']:.4f} | total ${self.budget.spent_usd:.2f})"
                        )
                    except BudgetExceededError:
                        self._log(f"  [P4b] Budget cap reached at ${self.budget.spent_usd:.2f}; stopping polish.")
                        break
                    except Exception as e:
                        self._log(f"  [P4b ERROR] {bid}: {type(e).__name__}: {e}")

        return results

    def run_all(self) -> dict:
        t0 = time.time()
        p1 = self.run_phase1() if self.config.run_phase1 else []
        p2 = self.run_phase2() if self.config.run_phase2 else []
        p3 = self.run_phase3() if self.config.run_phase3 else []
        p4 = self.run_phase4_rescue() if self.config.run_phase4_rescue else []

        summary = {
            "elapsed_sec": round(time.time() - t0, 1),
            "budget": self.budget.summary(),
            "phase1_sessions": len(p1),
            "phase2_sessions": len(p2),
            "phase3_sessions": len(p3),
            "phase4_sessions": len(p4),
            "verdict_counts": _count_verdicts(self.sessions_log),
            "n_audit_ops": len(self.ws.audit_log),
        }
        if self.config.outdir:
            self.config.outdir.mkdir(parents=True, exist_ok=True)
            self.ws.export_tsv(self.config.outdir / "refined_contig2bin.tsv")
            (self.config.outdir / "run_summary.json").write_text(json.dumps(summary, indent=2))
        return summary


def _count_verdicts(sessions: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in sessions:
        key = f"{s.get('phase', '?')}:{s.get('verdict', '?')}"
        out[key] = out.get(key, 0) + 1
    return out
