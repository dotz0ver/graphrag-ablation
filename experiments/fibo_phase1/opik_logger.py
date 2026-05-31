"""
Opik experiment logger for fibo-phase1 vector-vs-graph evaluation.

Every trace logged through this module carries exactly 4 mandatory tags:
  model:<name>      — e.g. model:gpt-4o-mini
  arm:<condition>   — arm:non-ontology | arm:small | arm:medium | arm:large
  slice:<name>      — e.g. slice:S1_FIN_COMP
  prompt:<hash8>    — 8-char SHA-256 prefix of the prompt template string

Constructing ExperimentTags with an invalid arm or slice raises ValueError
immediately, so malformed runs are caught before any API calls are made.
"""

from __future__ import annotations

import hashlib
import os
import random
import struct
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _uuid7() -> str:
    """Generate a UUID version 7 (time-ordered). Available natively in Python 3.14+;
    this shim covers 3.8-3.13."""
    ms = int(time.time() * 1000)
    rand_a = random.getrandbits(12)
    rand_b = random.getrandbits(62)
    hi = (ms << 16) | (0x7 << 12) | rand_a
    lo = (0b10 << 62) | rand_b
    return str(uuid.UUID(int=(hi << 64) | lo))

VALID_ARMS: frozenset[str] = frozenset({
    "non-ontology", "small", "medium", "large",
    "vector",   # pure vector retrieval (no graph)
})
VALID_SLICES: frozenset[str] = frozenset({
    "S1_FIN_COMP",
    "S2_FIN_NONQUANT_MULTI",
    "S3_CO_COMP",
    "S4_CO_MULTI_NONQUANT",
    "S5_FN_MULTI",
    "S6_BASELINE_SINGLE",
})
VALID_MODES: frozenset[str] = frozenset({"vector", "graph", "hybrid"})


def prompt_hash(prompt_text: str) -> str:
    """Return 8-char SHA-256 hex prefix for a prompt template string."""
    return hashlib.sha256(prompt_text.encode()).hexdigest()[:8]


@dataclass
class ExperimentTags:
    """The 4 mandatory tags + optional mode tag for fibo-phase1 Opik traces.

    Mandatory: model, arm, slice_id, prompt_h
    Optional:  mode (vector | graph | hybrid) — 5th tag, added in eval phase
    """
    model: str
    arm: str        # non-ontology | small | medium | large | vector
    slice_id: str   # S1_FIN_COMP .. S6_BASELINE_SINGLE
    prompt_h: str   # 8-char hex from prompt_hash()
    mode: str = "" # eval retrieval mode: vector | graph | hybrid

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model must not be empty")
        if self.arm not in VALID_ARMS:
            raise ValueError(
                f"arm {self.arm!r} is not valid. Choose from: {sorted(VALID_ARMS)}"
            )
        if self.mode and self.mode not in VALID_MODES:
            raise ValueError(
                f"mode {self.mode!r} is not valid. Choose from: {sorted(VALID_MODES)}"
            )
        if self.slice_id not in VALID_SLICES:
            raise ValueError(
                f"slice_id {self.slice_id!r} is not valid. Choose from: {sorted(VALID_SLICES)}"
            )
        if len(self.prompt_h) != 8 or not all(c in "0123456789abcdef" for c in self.prompt_h):
            raise ValueError(
                f"prompt_h must be an 8-char hex string (use prompt_hash()). Got: {self.prompt_h!r}"
            )

    def as_tag_list(self) -> List[str]:
        """Return Opik-compatible tag list in canonical format.
        4 mandatory tags; mode tag appended when set."""
        tags = [
            f"model:{self.model}",
            f"arm:{self.arm}",
            f"slice:{self.slice_id}",
            f"prompt:{self.prompt_h}",
        ]
        if self.mode:
            tags.append(f"mode:{self.mode}")
        return tags

    def as_metadata(self) -> Dict[str, str]:
        """Return flat metadata dict for Opik trace metadata field."""
        meta: Dict[str, str] = {
            "model": self.model,
            "ontology_arm": self.arm,
            "slice": self.slice_id,
            "prompt_hash": self.prompt_h,
        }
        if self.mode:
            meta["mode"] = self.mode
        return meta


class FiboPhase1Logger:
    """Opik trace logger for the fibo-phase1 experiment.

    Usage::

        logger = FiboPhase1Logger()
        tags = ExperimentTags(
            model="gpt-4o-mini",
            arm="small",
            slice_id="S1_FIN_COMP",
            prompt_h=prompt_hash(RETRIEVAL_PROMPT),
        )
        logger.log_eval_trace(
            case_id="b703f322",
            tags=tags,
            query="Revenue growth for CRWD FY22-FY24?",
            retrieved_context="...",
            generated_answer="...",
            score=0.85,
            score_rationale="Correct trend direction, missing exact figures",
            latency_ms=1234.5,
        )
        logger.flush()
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        project_name: Optional[str] = None,
    ) -> None:
        import opik  # noqa: PLC0415

        _api_key = api_key or os.environ.get("OPIK_API_KEY", "")
        _workspace = workspace or os.environ.get("OPIK_WORKSPACE", "")
        _project = project_name or os.environ.get("OPIK_PROJECT_NAME", "soyeon-0530")

        if not _api_key:
            raise RuntimeError("OPIK_API_KEY is not set. Cannot initialise FiboPhase1Logger.")

        self._client = opik.Opik(
            api_key=_api_key,
            workspace=_workspace,
            project_name=_project,
        )
        self._rest = self._client.rest_client
        self._project = _project

    def log_eval_trace(
        self,
        *,
        case_id: str,
        tags: ExperimentTags,
        query: str,
        retrieved_context: str,
        generated_answer: str,
        score: float,
        score_rationale: str,
        latency_ms: float,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Log one evaluation case as an Opik trace with all 4 mandatory tags.

        Uses the REST API directly to avoid SDK batching race conditions that
        can silently drop name/tags/metadata when trace.end() is called too
        quickly after trace creation.

        Args:
            case_id: Dataset _id value (e.g. "b703f322").
            tags: ExperimentTags — must be fully constructed before calling.
            query: The question text (query column from dataset).
            retrieved_context: Text returned by the retrieval step (truncated to 4000 chars).
            generated_answer: LLM-generated answer string.
            score: Float score from the evaluator (0.0-1.0).
            score_rationale: Short explanation of the score.
            latency_ms: Wall-clock time for the full retrieval+generation step.
            extra_metadata: Optional additional key-value pairs appended to metadata.
        """
        metadata: Dict[str, Any] = {
            **tags.as_metadata(),
            "case_id": case_id,
            "score": round(score, 4),
            "latency_ms": round(latency_ms, 1),
            "score_rationale": score_rationale,
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        now = datetime.now(timezone.utc)
        self._rest.traces.create_trace(
            id=_uuid7(),
            project_name=self._project,
            name=f"eval/{tags.slice_id}/{case_id}",
            start_time=now,
            end_time=now,
            input={
                "query": query,
                "retrieved_context": retrieved_context[:4000],
            },
            output={"generated_answer": generated_answer},
            metadata=metadata,
            tags=tags.as_tag_list(),
        )

    def log_extraction_trace(
        self,
        *,
        case_id: str,
        tags: ExperimentTags,
        text_snippet: str,
        ontology_block: str,
        nodes_extracted: int,
        rels_extracted: int,
        nodes_ingested: int,
        rels_ingested: int,
        latency_ms: float,
        error: Optional[str] = None,
    ) -> None:
        """Log one graph-extraction + ingestion step to Opik.

        This covers the 'build graph' phase (before evaluation).
        The 4 mandatory tags are still applied identically to eval traces
        so both phases are queryable side-by-side in the Opik UI.

        Args:
            case_id: Dataset _id value.
            tags: ExperimentTags with arm/slice/model/prompt_hash.
            text_snippet: First 500 chars of references_joined.
            ontology_block: Compact ontology JSON passed to the prompt.
            nodes_extracted: How many nodes the LLM returned.
            rels_extracted: How many relationships the LLM returned.
            nodes_ingested: How many nodes were written to Neo4j.
            rels_ingested: How many rels were written to Neo4j.
            latency_ms: Total LLM + Neo4j wall-clock time.
            error: Non-None string if extraction or ingestion failed.
        """
        metadata: Dict[str, Any] = {
            **tags.as_metadata(),
            "case_id": case_id,
            "phase": "extraction",
            "nodes_extracted": nodes_extracted,
            "rels_extracted": rels_extracted,
            "nodes_ingested": nodes_ingested,
            "rels_ingested": rels_ingested,
            "latency_ms": round(latency_ms, 1),
        }
        if error:
            metadata["error"] = error

        now = datetime.now(timezone.utc)
        self._rest.traces.create_trace(
            id=_uuid7(),
            project_name=self._project,
            name=f"extract/{tags.slice_id}/{case_id}",
            start_time=now,
            end_time=now,
            input={
                "text_snippet": text_snippet[:500],
                "ontology": ontology_block[:1000],
            },
            output={
                "nodes_extracted": nodes_extracted,
                "rels_extracted": rels_extracted,
                "nodes_ingested": nodes_ingested,
                "rels_ingested": rels_ingested,
            },
            metadata=metadata,
            tags=tags.as_tag_list(),
        )

    def flush(self) -> None:
        """No-op: REST calls are synchronous; kept for API compatibility."""
