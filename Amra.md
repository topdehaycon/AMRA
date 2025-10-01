$ uvicorn amra:app --reload

Test (manual):
  curl -X POST http://127.0.0.1:8000/amra/reply \
    -H 'Content-Type: application/json' \
    -d '{"text":"Explain the latency spike at 12:30 UTC from this chart.",
         "artifacts":[{"type":"image","url":"https://example.com/grafana.png"}],
         "audience":"engineer"}'
"""

from __future__ import annotations
import asyncio
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------

class Settings(BaseModel):
    # Artificial toggles and budgets
    DAILY_USD_CAP: float = float(os.getenv("AMRA_DAILY_USD_CAP", "400"))
    P95_LATENCY_S: float = float(os.getenv("AMRA_P95_LATENCY_S", "2.5"))
    ROUTE_FAST_MS: int = int(os.getenv("AMRA_ROUTE_FAST_MS", "300"))
    ROUTE_BALANCED_MS: int = int(os.getenv("AMRA_ROUTE_BALANCED_MS", "2000"))
    ROUTE_ROBUST_MS: int = int(os.getenv("AMRA_ROUTE_ROBUST_MS", "4000"))

    # Model endpoints / keys (stubs)
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    ANTHROPIC_API_KEY: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
    GOOGLE_API_KEY: Optional[str] = os.getenv("GOOGLE_API_KEY")

settings = Settings()

# ---------------------------------------------------------------------
# Domain models (requests / responses)
# ---------------------------------------------------------------------

class Artifact(BaseModel):
    type: str
    url: Optional[str] = None
    text: Optional[str] = None

class ReplyRequest(BaseModel):
    text: str
    artifacts: List[Artifact] = Field(default_factory=list)
    audience: str = "general"  # "engineer" | "exec" | "general"
    latency_ms: Optional[int] = None
    max_cost_cents: Optional[int] = None

class EvidenceNode(BaseModel):
    type: str
    id: Optional[str] = None
    url: Optional[str] = None
    text: Optional[str] = None
    window: Optional[str] = None
    ts: Optional[str] = None

class AmraReply(BaseModel):
    answer: str
    confidence: float
    evidence: List[EvidenceNode]
    next_steps: List[str] = Field(default_factory=list)
    route: str
    audit_id: str
    latency_ms: int
    cost_cents: int

# ---------------------------------------------------------------------
# Prompt templates (minimal examples)
# ---------------------------------------------------------------------

SPIKE_EXPLAINER_PROMPT = (
    "You are Amra, a synthesis layer.\n"
    "Task: Explain the observed issue clearly with evidence.\n"
    "Input includes: user text, optional artifacts (images/logs/docs), and any retrieved facts.\n"
    "Output JSON keys: observed_shift, correlated_events, likely_cause, probability, evidence, next_steps.\n"
    "Rules: do not include PII. If certainty < 0.55, say 'uncertain' and request two further checks.\n"
)

VERIFY_AND_SHORTEN_PROMPT = (
    "Verify factual claims, enforce citations, and tighten language.\n"
    "If any claim lacks evidence, mark as 'insufficient context' and reduce confidence.\n"
)

# ---------------------------------------------------------------------
# LLM client interfaces (stubs). Replace with vendor SDK usage.
# ---------------------------------------------------------------------

class BaseLLM:
    name: str
    per_ktok_cents: float

    async def generate(self, prompt: str, **kwargs) -> str:
        raise NotImplementedError

class GPT45Client(BaseLLM):
    name = "gpt-4.5"
    per_ktok_cents = 1.2  # placeholder

    async def generate(self, prompt: str, **kwargs) -> str:
        # Replace with actual OpenAI call
        await asyncio.sleep(0.3)
        return (
            "{\"observed_shift\":\"p95 latency up after 12:30 UTC\","
            "\"correlated_events\": [\"deploy d-421 at 12:20\"],"
            "\"likely_cause\":\"db connection timeouts\","
            "\"probability\":0.78,"
            "\"evidence\":[\"metric:p95-latency\",\"log:SQLSTATE[HY000][2002]\"],"
            "\"next_steps\":[\"rollback d-421\",\"increase pool\"]}"
        )

class ClaudeClient(BaseLLM):
    name = "claude-3.x"
    per_ktok_cents = 1.0

    async def generate(self, prompt: str, **kwargs) -> str:
        await asyncio.sleep(0.15)
        # Return a verified and tightened summary; here we just pass through
        return "Verified. Confidence adjusted: 0.76."

class GeminiClient(BaseLLM):
    name = "gemini-2.5-pro"
    per_ktok_cents = 0.8

    async def generate(self, prompt: str, **kwargs) -> str:
        await asyncio.sleep(0.2)
        return "Retrieved 3 runbook snippets and schema notes."

class GrokClient(BaseLLM):
    name = "grok-3"
    per_ktok_cents = 0.6

    async def generate(self, prompt: str, **kwargs) -> str:
        await asyncio.sleep(0.1)
        return "Final outward-facing summary produced."

class DeepSeekClient(BaseLLM):
    name = "deepseek-r1"
    per_ktok_cents = 0.2

    async def generate(self, prompt: str, **kwargs) -> str:
        await asyncio.sleep(0.08)
        return "Clusters built and cheap draft produced."

# ---------------------------------------------------------------------
# Retrieval and parsing stubs
# ---------------------------------------------------------------------

async def retrieve_documents(query: str, artifacts: List[Artifact]) -> List[EvidenceNode]:
    # In production, plug your vector store, wiki, runbooks, logs, etc.
    nodes: List[EvidenceNode] = []
    for a in artifacts:
        if a.type == "image" and a.url:
            nodes.append(EvidenceNode(type="metric", id="p95-latency", window="12:30–12:40", url=a.url))
        if a.type == "log_snippet" and a.text and "SQLSTATE[HY000][2002]" in a.text:
            nodes.append(EvidenceNode(type="log", text="SQLSTATE[HY000][2002]"))
    # Add a deploy event as a plausible correlation stub
    nodes.append(EvidenceNode(type="deploy", id="d-421", ts="12:20"))
    return nodes

# ---------------------------------------------------------------------
# Router and policy
# ---------------------------------------------------------------------

@dataclass
class RouteDecision:
    name: str
    target_latency_ms: int
    cost_ceiling_cents: int

class Router:
    def __init__(self):
        self.gpt = GPT45Client()
        self.claude = ClaudeClient()
        self.gemini = GeminiClient()
        self.grok = GrokClient()
        self.deepseek = DeepSeekClient()

    def decide(self, req: ReplyRequest) -> RouteDecision:
        # Simple policy: choose route by requested latency and complexity
        text_len = len(req.text)
        latency_budget = req.latency_ms or settings.ROUTE_BALANCED_MS
        cost_cap = req.max_cost_cents or 10

        if latency_budget <= settings.ROUTE_FAST_MS and text_len < 180:
            return RouteDecision("fast", settings.ROUTE_FAST_MS, min(cost_cap, 3))
        if latency_budget <= settings.ROUTE_BALANCED_MS:
            return RouteDecision("balanced", settings.ROUTE_BALANCED_MS, min(cost_cap, 6))
        return RouteDecision("robust", settings.ROUTE_ROBUST_MS, min(cost_cap, 12))

    async def run(self, req: ReplyRequest) -> Tuple[AmraReply, int, int]:
        decision = self.decide(req)
        t0 = time.perf_counter()
        cost = 0

        # 1) Cheap structure and draft
        draft = await self.deepseek.generate(prompt=f"Draft: {req.text}")
        cost += 1

        # 2) Grounding
        evidence = await retrieve_documents(req.text, req.artifacts)
        grounding = await self.gemini.generate(prompt=f"Ground with evidence: {req.text}")
        c