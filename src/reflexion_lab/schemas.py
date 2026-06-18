from __future__ import annotations
from typing import Literal, Optional, TypedDict
from pydantic import BaseModel, Field


class ContextChunk(BaseModel):
    title: str
    text: str


class QAExample(BaseModel):
    qid: str
    difficulty: Literal["easy", "medium", "hard"]
    question: str
    gold_answer: str
    context: list[ContextChunk]


class JudgeResult(BaseModel):
    """Structured evaluation result from the Evaluator."""
    score: int = Field(ge=0, le=1, description="1 if correct, 0 if wrong")
    reason: str = Field(description="Explanation of the judgment")
    missing_evidence: list[str] = Field(
        default_factory=list,
        description="Evidence gaps — what information the answer missed"
    )
    spurious_claims: list[str] = Field(
        default_factory=list,
        description="Incorrect or fabricated claims in the answer"
    )
    failure_category: Optional[str] = Field(
        default=None,
        description="Failure type: entity_drift | incomplete_multi_hop | wrong_final_answer | hallucination | none"
    )


class ReflectionEntry(BaseModel):
    """A single reflection entry capturing what went wrong and how to improve."""
    attempt_id: int = Field(description="Which attempt this reflection is for")
    failure_reason: str = Field(description="Specific reasoning error that occurred")
    lesson: str = Field(description="What was learned from this failure")
    next_strategy: str = Field(description="Concrete strategy for the next attempt")
    sub_questions: list[str] = Field(
        default_factory=list,
        description="Decomposed sub-questions for multi-hop reasoning"
    )


class AttemptTrace(BaseModel):
    attempt_id: int
    answer: str
    score: int
    reason: str
    reflection: Optional[ReflectionEntry] = None
    token_estimate: int = 0
    latency_ms: int = 0


class RunRecord(BaseModel):
    qid: str
    question: str
    gold_answer: str
    agent_type: Literal["react", "reflexion"]
    predicted_answer: str
    is_correct: bool
    attempts: int
    token_estimate: int
    latency_ms: int
    failure_mode: Literal[
        "none", "entity_drift", "incomplete_multi_hop",
        "wrong_final_answer", "looping", "reflection_overfit"
    ]
    reflections: list[ReflectionEntry] = Field(default_factory=list)
    traces: list[AttemptTrace] = Field(default_factory=list)


class ReportPayload(BaseModel):
    meta: dict
    summary: dict
    failure_modes: dict
    examples: list[dict]
    extensions: list[str]
    discussion: str


class ReflexionState(TypedDict):
    question: str
    context: list[str]
    trajectory: list[str]
    reflection_memory: list[str]
    attempt_count: int
    success: bool
    final_answer: str
