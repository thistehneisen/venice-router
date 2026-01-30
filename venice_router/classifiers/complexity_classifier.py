from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Set


ComplexityTier = Literal[
    "FAST",
    "BALANCED",
    "INTELLIGENT",
    "REASONING",
    "ROLEPLAY",
    "ROLEPLAY_NSFW",
    "UNCENSORED",
]


@dataclass(frozen=True)
class ComplexityClassification:
    tier: ComplexityTier
    score: float


def _contains_any(haystack: str, needles: Set[str]) -> bool:
    return any(n in haystack for n in needles)


class ComplexityClassifier:
    """
    Heuristic complexity classifier. Produces tiers compatible with the v3 schema.
    """

    def classify(
        self,
        *,
        prompt: str,
        messages: Optional[List[Dict[str, object]]] = None,
        task_type: str = "TEXT",
    ) -> ComplexityClassification:
        p = (prompt or "").strip()
        pl = p.lower()

        # Basic score from prompt length.
        score = min(1.0, len(p) / 1200.0)

        # "Reasoning" explicit triggers.
        if _contains_any(
            pl,
            {
                "think step by step",
                "step-by-step",
                "prove",
                "derivation",
                "show your work",
                "rigorously",
                "solve for",
            },
        ) or any(ch in p for ch in ["∑", "∫", "√", "≈", "≠", "≥", "≤"]):
            score = max(score, 0.9)

        # Code-ish: keep as intelligent unless explicitly reasoning.
        if task_type == "CODE" and score < 0.9:
            score = max(score, 0.7)

        # Conversation depth: keep tier from dropping too low.
        if messages:
            turns = min(20, len(messages))
            score = max(score, min(0.2, turns / 100.0))

        # Map to tiers.
        if score < 0.25:
            return ComplexityClassification("FAST", score)
        if score < 0.55:
            return ComplexityClassification("BALANCED", score)
        if score < 0.85:
            return ComplexityClassification("INTELLIGENT", score)
        return ComplexityClassification("REASONING", score)

