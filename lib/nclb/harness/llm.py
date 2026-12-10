"""Native Anthropic Messages API runtime with prompt caching and strict USD budget control."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import anthropic

# Pricing in USD per 1M tokens: (input, output, cache_write_5m, cache_read)
MODEL_PRICING: dict[str, tuple[float, float, float, float]] = {
    "claude-haiku-5-5":          (0.10, 0.50, 0.125, 0.01),
    "claude-sonnet-5-5":         (2.00, 10.00, 2.50, 0.20),
    "claude-opus-5-5":           (4.00, 20.00, 5.00, 0.40),
    "claude-haiku-4-5-20251001": (1.00, 5.00, 1.25, 0.10),
    "claude-sonnet-4-6":         (3.00, 15.00, 3.75, 0.30),
    "claude-opus-4-6":           (5.00, 25.00, 6.25, 0.50),
    "claude-opus-4-7":           (5.00, 25.00, 6.25, 0.50),
    "claude-opus-4-8":           (5.00, 25.00, 6.25, 0.50),
}


class BudgetExceededError(RuntimeError):
    """Raised when cumulative API spend reaches the configured USD cap."""


def load_anthropic_api_key(env_paths: Optional[list[Path]] = None) -> str:
    """Resolve ANTHROPIC_API_KEY from environment or local .env file."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    paths = env_paths or [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[3] / ".env",
    ]
    for p in paths:
        if p.exists():
            for line in p.read_text().splitlines():
                line = line.strip()
                if line.startswith("ANTHROPIC_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        os.environ["ANTHROPIC_API_KEY"] = val
                        return val
    raise RuntimeError("ANTHROPIC_API_KEY not found in environment or .env")


@dataclass
class BudgetTracker:
    """Thread-safe token & USD spend tracker with a hard budget cap."""

    max_usd: float = 20.0
    spent_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_write_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_calls: int = 0
    by_model: dict[str, dict[str, float]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def check_budget(self) -> None:
        with self._lock:
            if self.spent_usd >= self.max_usd:
                raise BudgetExceededError(
                    f"Budget cap reached: ${self.spent_usd:.4f} >= ${self.max_usd:.2f}"
                )

    def record(self, model: str, usage: Any) -> float:
        inp = int(getattr(usage, "input_tokens", 0) or 0)
        out = int(getattr(usage, "output_tokens", 0) or 0)
        cw = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        cr = int(getattr(usage, "cache_read_input_tokens", 0) or 0)

        p_in, p_out, p_cw, p_cr = MODEL_PRICING.get(model, (3.00, 15.00, 3.75, 0.30))
        cost = (inp * p_in + out * p_out + cw * p_cw + cr * p_cr) / 1_000_000.0

        with self._lock:
            self.spent_usd += cost
            self.total_input_tokens += inp
            self.total_output_tokens += out
            self.total_cache_write_tokens += cw
            self.total_cache_read_tokens += cr
            self.total_calls += 1
            m = self.by_model.setdefault(
                model, {"calls": 0, "input": 0, "output": 0, "cache_write": 0, "cache_read": 0, "usd": 0.0}
            )
            m["calls"] += 1
            m["input"] += inp
            m["output"] += out
            m["cache_write"] += cw
            m["cache_read"] += cr
            m["usd"] += cost
        return cost

    def summary(self) -> dict:
        with self._lock:
            return {
                "max_usd": round(self.max_usd, 4),
                "spent_usd": round(self.spent_usd, 4),
                "remaining_usd": round(max(0.0, self.max_usd - self.spent_usd), 4),
                "total_calls": self.total_calls,
                "input_tokens": self.total_input_tokens,
                "output_tokens": self.total_output_tokens,
                "cache_write_tokens": self.total_cache_write_tokens,
                "cache_read_tokens": self.total_cache_read_tokens,
                "by_model": {
                    k: {kk: round(vv, 5) if kk == "usd" else int(vv) for kk, vv in v.items()}
                    for k, v in self.by_model.items()
                },
            }


class AnthropicAgentRunner:
    """Runs multi-turn tool-use refinement sessions against the Anthropic Messages API."""

    def __init__(
        self,
        budget: BudgetTracker,
        api_key: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: Optional[float] = None,
    ):
        self.api_key = api_key or load_anthropic_api_key()
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.budget = budget
        self.max_tokens = max_tokens
        self.temperature = temperature

    def _call_with_retry(self, model: str, **kwargs):
        self.budget.check_budget()
        delay = 1.5
        for attempt in range(6):
            try:
                resp = self.client.messages.create(model=model, **kwargs)
                cost = self.budget.record(model, resp.usage)
                return resp, cost
            except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError) as e:
                if attempt == 5:
                    raise
                time.sleep(delay)
                delay = min(delay * 2.0, 30.0)
            except anthropic.APIStatusError as e:
                if e.status_code in (429, 500, 502, 503, 529) and attempt < 5:
                    time.sleep(delay)
                    delay = min(delay * 2.0, 30.0)
                else:
                    raise

    def run_session(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        toolkit: Any,
        max_turns: int = 12,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> dict:
        """Execute a complete tool-use refinement session until finish() or max_turns."""
        tools = toolkit.get_anthropic_tools()
        system_blocks = [
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        messages: list[dict] = [{"role": "user", "content": user_prompt}]

        session_cost = 0.0
        n_tool_calls = 0
        trace: list[dict] = []
        seen_calls: set[str] = set()

        for turn in range(max_turns):
            # Mark the latest user message with cache_control for prefix caching across turns
            req_messages = _with_ephemeral_cache_on_last_user(messages)

            try:
                req_kwargs = dict(
                    model=model,
                    max_tokens=self.max_tokens,
                    system=system_blocks,
                    tools=tools,
                    messages=req_messages,
                )
                if self.temperature is not None:
                    req_kwargs["temperature"] = self.temperature
                resp, cost = self._call_with_retry(**req_kwargs)
            except BudgetExceededError:
                return {
                    "status": "budget_exceeded",
                    "model": model,
                    "turns": turn,
                    "tool_calls": n_tool_calls,
                    "cost_usd": round(session_cost, 6),
                    "verdict": "no_safe_action",
                    "summary": "Stopped due to budget limit.",
                    "trace": trace,
                }

            session_cost += cost

            # Serialize assistant content blocks cleanly
            assistant_blocks = []
            tool_uses = []
            text_parts = []
            for block in resp.content:
                if block.type == "text":
                    assistant_blocks.append({"type": "text", "text": block.text})
                    text_parts.append(block.text)
                elif block.type == "tool_use":
                    assistant_blocks.append({
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    })
                    tool_uses.append(block)

            messages.append({"role": "assistant", "content": assistant_blocks})

            if not tool_uses:
                # Model stopped without calling finish()
                return {
                    "status": "completed_text",
                    "model": model,
                    "turns": turn + 1,
                    "tool_calls": n_tool_calls,
                    "cost_usd": round(session_cost, 6),
                    "verdict": toolkit.finish_payload["verdict"] if toolkit.finish_payload else "clean_keep",
                    "summary": (toolkit.finish_payload["summary"] if toolkit.finish_payload else " ".join(text_parts)[:400]),
                    "trace": trace,
                }

            tool_results = []
            for tu in tool_uses:
                n_tool_calls += 1
                sig = f"{tu.name}:{json.dumps(tu.input, sort_keys=True)}"
                if tu.name not in ("inspect_bin", "remove_contigs", "split_bin", "merge_bins", "recruit_contigs", "rollback", "finish") and sig in seen_calls:
                    res = {"warning": "Identical read-only call already executed earlier in this session; reuse prior output."}
                else:
                    seen_calls.add(sig)
                    res = toolkit.dispatch(tu.name, tu.input)

                res_str = json.dumps(res, separators=(",", ":"), default=str)
                # Guard against unexpectedly huge tool outputs
                if len(res_str) > 16000:
                    res_str = res_str[:15950] + '..."_truncated":true}'

                trace.append({
                    "turn": turn + 1,
                    "tool": tu.name,
                    "input": tu.input,
                    "result_len": len(res_str),
                    "had_error": "error" in res,
                })
                if log_fn:
                    log_fn(f"    t{turn+1} {tu.name}({json.dumps(tu.input)[:90]}) -> {res_str[:120]}")

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": res_str,
                })

            # Nudge if nearing max_turns and not yet finished
            if not toolkit.finished and turn == max_turns - 2:
                tool_results.append({
                    "type": "text",
                    "text": "FINAL TURN NEXT: Commit any verified edit or call finish() now.",
                })

            messages.append({"role": "user", "content": tool_results})

            if toolkit.finished:
                return {
                    "status": "finished",
                    "model": model,
                    "turns": turn + 1,
                    "tool_calls": n_tool_calls,
                    "cost_usd": round(session_cost, 6),
                    "verdict": toolkit.finish_payload["verdict"],
                    "summary": toolkit.finish_payload["summary"],
                    "trace": trace,
                }

        return {
            "status": "max_turns",
            "model": model,
            "turns": max_turns,
            "tool_calls": n_tool_calls,
            "cost_usd": round(session_cost, 6),
            "verdict": toolkit.finish_payload["verdict"] if toolkit.finish_payload else "no_safe_action",
            "summary": toolkit.finish_payload["summary"] if toolkit.finish_payload else "Reached max turns.",
            "trace": trace,
        }


def _with_ephemeral_cache_on_last_user(messages: list[dict]) -> list[dict]:
    """Return a shallow copy of messages with cache_control placed on the last user message."""
    out = [dict(m) for m in messages]
    for i in range(len(out) - 1, -1, -1):
        if out[i]["role"] == "user":
            content = out[i]["content"]
            if isinstance(content, str):
                out[i]["content"] = [
                    {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
                ]
            elif isinstance(content, list) and content:
                new_list = [dict(b) for b in content]
                new_list[-1] = {**new_list[-1], "cache_control": {"type": "ephemeral"}}
                out[i]["content"] = new_list
            break
    return out
