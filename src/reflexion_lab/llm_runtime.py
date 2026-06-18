"""
LLM Runtime using Google Gemini API.
Replaces mock_runtime.py with real LLM calls.

Inspired by:
- Reflexion (Shinn 2023) — actor/evaluator/reflector loop
- SiGIR (Chu 2025) — self-critique + question decomposition
- MAR (Ozer 2025) — structured multi-persona reflection
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Optional

import google.generativeai as genai
from dotenv import load_dotenv

from .prompts import (
    ACTOR_SYSTEM,
    DECOMPOSER_SYSTEM,
    EVALUATOR_SYSTEM,
    MEMORY_COMPRESSOR_SYSTEM,
    REFLECTOR_SYSTEM,
)
from .schemas import JudgeResult, QAExample, ReflectionEntry

load_dotenv()

# Configure Gemini
_API_KEY = os.getenv("GEMINI_API_KEY", "")
if _API_KEY:
    genai.configure(api_key=_API_KEY)

# Model selection — use flash for speed, pro for quality
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# Configure Local Model (Ollama/LM Studio/vLLM)
_LOCAL_URL = os.getenv("LOCAL_MODEL_URL", "")
_LOCAL_MODEL = os.getenv("LOCAL_MODEL_NAME", "")
if _LOCAL_URL and _LOCAL_MODEL:
    from openai import OpenAI
    local_client = OpenAI(base_url=_LOCAL_URL, api_key="local-no-key")
else:
    local_client = None

# Failure mode mapping for backward compatibility with reporting
FAILURE_MODE_BY_QID: dict[str, str] = {}


def _call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 1024,
) -> tuple[str, int, int]:
    """
    Call Local Model (via OpenAI API) or Gemini API and return (response_text, token_count, latency_ms).
    """
    if local_client:
        start = time.time()
        for attempt in range(3):
            try:
                response = local_client.chat.completions.create(
                    model=_LOCAL_MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=temperature,
                    max_completion_tokens=max_tokens,
                )
                text = response.choices[0].message.content or ""
                token_count = response.usage.total_tokens if response.usage else len(system_prompt + user_prompt + text) // 4
                latency_ms = int((time.time() - start) * 1000)
                return text, token_count, latency_ms
            except Exception as e:
                if attempt == 2:
                    raise e
                time.sleep(2)
                
    # Fallback to Gemini
    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        system_instruction=system_prompt,
    )
    start = time.time()
    for attempt in range(5):
        try:
            response = model.generate_content(
                user_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )
            break
        except Exception as e:
            if attempt == 4:
                raise e
            # If rate limited, sleep and retry
            if "429" in str(e) or "ResourceExhausted" in str(e) or "Quota" in str(e) or "quota" in str(e):
                time.sleep(15 * (attempt + 1))  # 15s, 30s, 45s, 60s
            else:
                raise e
    latency_ms = int((time.time() - start) * 1000)

    text = response.text if response.text else ""
    # Estimate tokens from usage metadata if available
    token_count = 0
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        token_count = (
            getattr(response.usage_metadata, "total_token_count", 0)
            or getattr(response.usage_metadata, "prompt_token_count", 0)
            + getattr(response.usage_metadata, "candidates_token_count", 0)
        )
    if token_count == 0:
        # Rough estimate: ~4 chars per token
        token_count = len(system_prompt + user_prompt + text) // 4

    return text, token_count, latency_ms


def _parse_json_response(text: str) -> dict:
    """Extract JSON from LLM response, handling markdown code fences."""
    # Strip markdown code fences if present
    text = text.strip()
    if text.startswith("```"):
        # Remove opening fence (```json or ```)
        text = re.sub(r"^```(?:json)?\s*\n?", "", text)
        # Remove closing fence
        text = re.sub(r"\n?```\s*$", "", text)
    
    # Try to find JSON object in text
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    
    # Fallback: try parsing the whole text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def _format_context(example: QAExample) -> str:
    """Format context passages for the prompt."""
    parts = []
    for i, ctx in enumerate(example.context, 1):
        parts.append(f"[Passage {i}: {ctx.title}]\n{ctx.text}")
    return "\n\n".join(parts)


# ─── Token / latency accumulators for per-attempt tracking ───
_last_tokens = 0
_last_latency = 0


def get_last_call_stats() -> tuple[int, int]:
    """Return (tokens, latency_ms) from the most recent LLM call chain."""
    return _last_tokens, _last_latency


# ─── Core Runtime Functions ──────────────────────────────────


def actor_answer(
    example: QAExample,
    attempt_id: int,
    agent_type: str,
    reflection_memory: list[str],
    sub_questions: Optional[list[str]] = None,
) -> str:
    """
    Generate an answer using Gemini.
    Uses reflection_memory from prior attempts (Reflexion pattern).
    Optionally uses sub_questions for plan-then-execute (SiGIR pattern).
    """
    global _last_tokens, _last_latency

    # Build reflection memory section
    if reflection_memory:
        memory_text = "\n".join(
            f"- {mem}" for mem in reflection_memory[-3:]  # Sliding window: keep last 3
        )
    else:
        memory_text = "(No previous reflections — this is the first attempt.)"

    system = ACTOR_SYSTEM.replace("{reflection_memory}", memory_text)

    # Build user prompt
    context_text = _format_context(example)
    user_prompt = f"Question: {example.question}\n\nContext:\n{context_text}"

    if sub_questions:
        sq_text = "\n".join(f"  {i}. {sq}" for i, sq in enumerate(sub_questions, 1))
        user_prompt += f"\n\nSuggested reasoning plan (sub-questions):\n{sq_text}"

    text, tokens, latency = _call_llm(system, user_prompt, temperature=0.2)
    _last_tokens = tokens
    _last_latency = latency

    # Clean up: take only the final answer (first non-empty line)
    answer = text.strip().split("\n")[0].strip()
    # Remove common prefixes
    for prefix in ["Answer:", "Final Answer:", "The answer is", "A:"]:
        if answer.lower().startswith(prefix.lower()):
            answer = answer[len(prefix):].strip()
    # Remove trailing period
    answer = answer.rstrip(".")
    return answer


def actor_answer_branching(
    example: QAExample,
    attempt_id: int,
    agent_type: str,
    reflection_memory: list[str],
    k: int = 3,
    sub_questions: Optional[list[str]] = None,
) -> list[str]:
    """
    LATS-inspired branching: generate K candidate answers.
    Uses higher temperature for diversity.
    """
    global _last_tokens, _last_latency
    candidates = []
    total_tokens = 0
    total_latency = 0

    for i in range(k):
        # Vary temperature for diversity
        temp = 0.2 + (i * 0.3)  # 0.2, 0.5, 0.8

        if reflection_memory:
            memory_text = "\n".join(
                f"- {mem}" for mem in reflection_memory[-3:]
            )
        else:
            memory_text = "(No previous reflections.)"

        system = ACTOR_SYSTEM.replace("{reflection_memory}", memory_text)
        context_text = _format_context(example)
        user_prompt = f"Question: {example.question}\n\nContext:\n{context_text}"

        if sub_questions:
            sq_text = "\n".join(
                f"  {j}. {sq}" for j, sq in enumerate(sub_questions, 1)
            )
            user_prompt += f"\n\nSuggested reasoning plan (sub-questions):\n{sq_text}"

        text, tokens, latency = _call_llm(system, user_prompt, temperature=temp)
        total_tokens += tokens
        total_latency += latency

        answer = text.strip().split("\n")[0].strip()
        for prefix in ["Answer:", "Final Answer:", "The answer is", "A:"]:
            if answer.lower().startswith(prefix.lower()):
                answer = answer[len(prefix):].strip()
        answer = answer.rstrip(".")
        candidates.append(answer)

    _last_tokens = total_tokens
    _last_latency = total_latency
    return candidates


def evaluator(example: QAExample, answer: str) -> JudgeResult:
    """
    Structured evaluation using Gemini (SiGIR self-critique inspired).
    Returns detailed failure analysis, not just correct/incorrect.
    """
    global _last_tokens, _last_latency

    user_prompt = (
        f"Question: {example.question}\n"
        f"Gold Answer: {example.gold_answer}\n"
        f"Predicted Answer: {answer}\n"
    )

    text, tokens, latency = _call_llm(EVALUATOR_SYSTEM, user_prompt, temperature=0.1)
    _last_tokens += tokens
    _last_latency += latency

    parsed = _parse_json_response(text)

    # Defensive casting for small models
    def safe_list(val):
        if isinstance(val, list): return [str(v) for v in val]
        if isinstance(val, str) and val: return [val]
        return []

    return JudgeResult(
        score=int(parsed.get("score", 0)) if str(parsed.get("score", 0)).isdigit() else 0,
        reason=str(parsed.get("reason", "Could not parse evaluation")),
        missing_evidence=safe_list(parsed.get("missing_evidence", [])),
        spurious_claims=safe_list(parsed.get("spurious_claims", [])),
        failure_category=str(parsed.get("failure_category", "wrong_final_answer")),
    )


def reflector(
    example: QAExample, attempt_id: int, judge: JudgeResult
) -> ReflectionEntry:
    """
    MAR-inspired multi-persona reflection:
    - Role 1 (Diagnostician): analyze what went wrong
    - Role 2 (Strategy Advisor): propose next strategy
    Also decomposes question into sub-questions (SiGIR pattern).
    """
    global _last_tokens, _last_latency

    context_text = _format_context(example)
    user_prompt = (
        f"Question: {example.question}\n\n"
        f"Context:\n{context_text}\n\n"
        f"Wrong Answer (attempt {attempt_id}): {judge.reason}\n"
        f"Missing Evidence: {json.dumps(judge.missing_evidence)}\n"
        f"Spurious Claims: {json.dumps(judge.spurious_claims)}\n"
    )

    text, tokens, latency = _call_llm(REFLECTOR_SYSTEM, user_prompt, temperature=0.3)
    _last_tokens += tokens
    _last_latency += latency

    parsed = _parse_json_response(text)

    # Defensive casting
    def safe_list(val):
        if isinstance(val, list): return [str(v) for v in val]
        if isinstance(val, str) and val: return [val]
        return []

    return ReflectionEntry(
        attempt_id=attempt_id,
        failure_reason=str(parsed.get("failure_reason", judge.reason)),
        lesson=str(parsed.get("lesson", "Review all context passages carefully.")),
        next_strategy=str(parsed.get("next_strategy", "Re-read each passage and trace the reasoning chain hop by hop.")),
        sub_questions=safe_list(parsed.get("sub_questions", [])),
    )


def decompose_question(example: QAExample) -> list[str]:
    """
    Plan-then-execute: decompose a multi-hop question into sub-questions.
    Inspired by SiGIR and IRCoT.
    """
    global _last_tokens, _last_latency

    context_text = _format_context(example)
    user_prompt = (
        f"Question: {example.question}\n\n"
        f"Available context passages:\n{context_text}"
    )

    text, tokens, latency = _call_llm(DECOMPOSER_SYSTEM, user_prompt, temperature=0.2)
    _last_tokens += tokens
    _last_latency += latency

    parsed = _parse_json_response(text)
    return parsed.get("sub_questions", [])


def compress_memory(reflections: list[str]) -> str:
    """
    Memory compression: summarize multiple reflections into a concise summary.
    Prevents context window overflow for many-attempt runs.
    """
    global _last_tokens, _last_latency

    user_prompt = "Previous reflections:\n" + "\n".join(
        f"- {r}" for r in reflections
    )

    text, tokens, latency = _call_llm(
        MEMORY_COMPRESSOR_SYSTEM, user_prompt, temperature=0.2, max_tokens=256
    )
    _last_tokens += tokens
    _last_latency += latency

    return text.strip()
