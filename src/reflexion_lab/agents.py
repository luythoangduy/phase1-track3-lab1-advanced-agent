"""
Reflexion Agent — Level 3 Implementation

Extensions implemented:
- structured_evaluator: Detailed failure categorization
- reflection_memory: Sliding window + formatted memory
- adaptive_max_attempts: Smart stopping on loop detection
- mini_lats_branching: K=3 candidate generation (LATS-inspired)
- plan_then_execute: Question decomposition (SiGIR-inspired)
- memory_compression: Summarize long reflection histories

Papers referenced:
- Reflexion (Shinn 2023, NeurIPS) — core loop
- SiGIR (Chu 2025, ACL Findings) — self-critique + decomposition
- MAR (Ozer 2025) — multi-persona reflection
- LATS (Zhou 2024, ICML) — tree search branching
- Self-Refine (Madaan 2023) — iterative refinement
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from dotenv import load_dotenv

from .schemas import AttemptTrace, QAExample, ReflectionEntry, RunRecord

# Load environment variables from .env file FIRST
load_dotenv()

# ─── Runtime selection ───────────────────────────────────────
# Use LLM runtime if GEMINI_API_KEY is set and valid, otherwise fall back to mock
# We also check that it's not the placeholder string
api_key = os.getenv("GEMINI_API_KEY", "")
_USE_LLM = bool(api_key and api_key != "your_gemini_api_key_here")

if _USE_LLM:
    from .llm_runtime import (
        FAILURE_MODE_BY_QID,
        actor_answer,
        actor_answer_branching,
        compress_memory,
        decompose_question,
        evaluator,
        get_last_call_stats,
        reflector,
    )
else:
    from .mock_runtime import FAILURE_MODE_BY_QID, actor_answer, evaluator, reflector

    # Stubs for mock mode
    def actor_answer_branching(*a, **kw):  # type: ignore
        return [actor_answer(*a[:4])]

    def decompose_question(*a, **kw):  # type: ignore
        return []

    def compress_memory(*a, **kw):  # type: ignore
        return ""

    def get_last_call_stats():  # type: ignore
        return 0, 0


# ─── Extension flags ─────────────────────────────────────────
ENABLE_LATS_BRANCHING = os.getenv("ENABLE_LATS", "1") == "1"
ENABLE_PLAN_EXECUTE = os.getenv("ENABLE_PLAN", "1") == "1"
ENABLE_MEMORY_COMPRESSION = os.getenv("ENABLE_COMPRESS", "1") == "1"
ENABLE_ADAPTIVE_ATTEMPTS = os.getenv("ENABLE_ADAPTIVE", "1") == "1"
LATS_K = int(os.getenv("LATS_K", "3"))


@dataclass
class BaseAgent:
    agent_type: Literal["react", "reflexion"]
    max_attempts: int = 1
    # Track which extensions are active for reporting
    active_extensions: list[str] = field(default_factory=list)

    def run(self, example: QAExample) -> RunRecord:
        reflection_memory: list[str] = []
        reflections: list[ReflectionEntry] = []
        traces: list[AttemptTrace] = []
        final_answer = ""
        final_score = 0
        sub_questions: list[str] = []
        prev_answers: list[str] = []  # For loop detection

        # ─── Extension: plan_then_execute ────────────────
        # Decompose question before first attempt (SiGIR pattern)
        if (
            self.agent_type == "reflexion"
            and ENABLE_PLAN_EXECUTE
            and _USE_LLM
        ):
            try:
                sub_questions = decompose_question(example)
            except Exception:
                sub_questions = []

        for attempt_id in range(1, self.max_attempts + 1):
            # ─── Extension: mini_lats_branching ──────────
            # Generate K candidates and pick best (LATS-inspired)
            if (
                self.agent_type == "reflexion"
                and ENABLE_LATS_BRANCHING
                and _USE_LLM
                and attempt_id == 1  # Branch only on first attempt to save tokens
            ):
                try:
                    candidates = actor_answer_branching(
                        example, attempt_id, self.agent_type,
                        reflection_memory, k=LATS_K,
                        sub_questions=sub_questions if sub_questions else None,
                    )
                    # Score each candidate and pick best
                    best_answer = candidates[0]
                    best_score = -1
                    for cand in candidates:
                        cand_judge = evaluator(example, cand)
                        if cand_judge.score > best_score:
                            best_score = cand_judge.score
                            best_answer = cand
                        if cand_judge.score == 1:
                            break  # Found correct answer
                    answer = best_answer
                except Exception:
                    answer = actor_answer(
                        example, attempt_id, self.agent_type,
                        reflection_memory,
                    )
            else:
                if _USE_LLM:
                    answer = actor_answer(
                        example, attempt_id, self.agent_type,
                        reflection_memory,
                        sub_questions=sub_questions if sub_questions else None,
                    )
                else:
                    answer = actor_answer(
                        example, attempt_id, self.agent_type,
                        reflection_memory,
                    )

            judge = evaluator(example, answer)

            # ─── Get real token / latency stats ──────────
            if _USE_LLM:
                token_estimate, latency_ms = get_last_call_stats()
            else:
                token_estimate = 320 + (attempt_id * 65) + (
                    120 if self.agent_type == "reflexion" else 0
                )
                latency_ms = 160 + (attempt_id * 40) + (
                    90 if self.agent_type == "reflexion" else 0
                )

            trace = AttemptTrace(
                attempt_id=attempt_id,
                answer=answer,
                score=judge.score,
                reason=judge.reason,
                token_estimate=token_estimate,
                latency_ms=latency_ms,
            )
            final_answer = answer
            final_score = judge.score

            if judge.score == 1:
                traces.append(trace)
                break

            # ─── Extension: adaptive_max_attempts ────────
            # Detect looping: same answer repeated = stop early
            if ENABLE_ADAPTIVE_ATTEMPTS and self.agent_type == "reflexion":
                if answer in prev_answers:
                    # Degeneration-of-thought detected (MAR paper)
                    trace = AttemptTrace(
                        attempt_id=attempt_id,
                        answer=answer,
                        score=judge.score,
                        reason=judge.reason + " [LOOP DETECTED — stopping early]",
                        token_estimate=token_estimate,
                        latency_ms=latency_ms,
                    )
                    traces.append(trace)
                    break
                prev_answers.append(answer)

            # ─── Core Reflexion loop ─────────────────────
            if self.agent_type == "reflexion" and attempt_id < self.max_attempts:
                ref = reflector(example, attempt_id, judge)
                reflections.append(ref)

                # Update trace with reflection
                trace.reflection = ref

                # Build memory entry
                memory_entry = (
                    f"[Attempt {attempt_id}] "
                    f"Error: {ref.failure_reason}. "
                    f"Lesson: {ref.lesson}. "
                    f"Strategy: {ref.next_strategy}"
                )
                reflection_memory.append(memory_entry)

                # Use sub-questions from reflection for next attempt
                if ref.sub_questions:
                    sub_questions = ref.sub_questions

                # ─── Extension: memory_compression ───────
                # Compress memory when it gets too long (>3 entries)
                if (
                    ENABLE_MEMORY_COMPRESSION
                    and _USE_LLM
                    and len(reflection_memory) > 3
                ):
                    try:
                        compressed = compress_memory(reflection_memory)
                        reflection_memory = [
                            f"[COMPRESSED SUMMARY] {compressed}"
                        ]
                    except Exception:
                        # Keep last 3 entries if compression fails
                        reflection_memory = reflection_memory[-3:]

            traces.append(trace)

        total_tokens = sum(t.token_estimate for t in traces)
        total_latency = sum(t.latency_ms for t in traces)

        # Determine failure mode
        if final_score == 1:
            failure_mode = "none"
        elif answer in prev_answers and len(prev_answers) > 1:
            failure_mode = "looping"
        else:
            failure_mode = FAILURE_MODE_BY_QID.get(
                example.qid, "wrong_final_answer"
            )
            # Use structured evaluator's failure category if available
            if _USE_LLM and hasattr(judge, "failure_category") and judge.failure_category:
                category_map = {
                    "entity_drift": "entity_drift",
                    "incomplete_multi_hop": "incomplete_multi_hop",
                    "wrong_final_answer": "wrong_final_answer",
                    "hallucination": "wrong_final_answer",
                    "none": "none",
                }
                failure_mode = category_map.get(
                    judge.failure_category, "wrong_final_answer"
                )

        return RunRecord(
            qid=example.qid,
            question=example.question,
            gold_answer=example.gold_answer,
            agent_type=self.agent_type,
            predicted_answer=final_answer,
            is_correct=bool(final_score),
            attempts=len(traces),
            token_estimate=total_tokens,
            latency_ms=total_latency,
            failure_mode=failure_mode,
            reflections=reflections,
            traces=traces,
        )


class ReActAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(agent_type="react", max_attempts=1)


class ReflexionAgent(BaseAgent):
    def __init__(self, max_attempts: int = 3) -> None:
        super().__init__(
            agent_type="reflexion",
            max_attempts=max_attempts,
            active_extensions=[
                "structured_evaluator",
                "reflection_memory",
                "adaptive_max_attempts",
                "mini_lats_branching",
                "plan_then_execute",
                "memory_compression",
            ],
        )
