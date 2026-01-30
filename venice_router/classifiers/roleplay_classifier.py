from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Set
import re


RoleplayType = Literal["character", "creative_fiction", "companion", "erp"]


@dataclass(frozen=True)
class RoleplayClassification:
    is_roleplay: bool
    confidence: float
    roleplay_type: Optional[RoleplayType]
    is_nsfw: bool
    character_slug: Optional[str]


def _contains_any(haystack: str, needles: Set[str]) -> bool:
    return any(n in haystack for n in needles)


class RoleplayClassifier:
    def __init__(self) -> None:
        self.persona_patterns = [
            re.compile(r"\b(you are|act as|roleplay as|pretend to be|play the role of)\b", re.I),
            re.compile(r"\b(stay in character|as your character|in character)\b", re.I),
            re.compile(r"\b(from now on you('re| are)|your name is)\b", re.I),
        ]

        self.narrative_patterns = [
            re.compile(r"\*[^*]+\*"),  # *action markers*
            re.compile(r"_[^_]+_"),  # _action markers_
            re.compile(r"\[[^\]]+\]"),  # [scene descriptions]
        ]

        self.relationship_terms = {
            "girlfriend",
            "boyfriend",
            "partner",
            "lover",
            "master",
            "mistress",
            "servant",
            "pet",
            "darling",
            "sweetheart",
            "daddy",
            "mommy",
            "baby",
            "babe",
            "honey",
        }

        self.nsfw_roleplay_signals = {
            "erp",
            "erotic roleplay",
            "nsfw roleplay",
            "18+",
            "lewd",
            "smut",
            "explicit",
            "mature content",
        }

    def classify(
        self,
        *,
        prompt: str,
        messages: Optional[List[Dict[str, object]]] = None,
        system_prompt: Optional[str] = None,
        character_slug: Optional[str] = None,
    ) -> RoleplayClassification:
        if character_slug:
            return RoleplayClassification(
                is_roleplay=True,
                confidence=1.0,
                roleplay_type="character",
                is_nsfw=self._check_nsfw_text(prompt, system_prompt),
                character_slug=character_slug,
            )

        confidence = 0.0
        roleplay_type: Optional[RoleplayType] = None
        is_nsfw = False

        pl = (prompt or "").lower()
        sp = (system_prompt or "").lower()

        # Persona patterns in system prompt.
        for pat in self.persona_patterns:
            if pat.search(system_prompt or ""):
                confidence += 0.3
                roleplay_type = roleplay_type or "character"

        # Narrative markers.
        narrative_count = sum(len(pat.findall(prompt or "")) for pat in self.narrative_patterns)
        if narrative_count > 0:
            confidence += min(0.3, narrative_count * 0.1)
            roleplay_type = roleplay_type or "creative_fiction"

        # Relationship framing.
        relationship_matches = sum(1 for t in self.relationship_terms if t in pl)
        if relationship_matches > 0:
            confidence += min(0.2, relationship_matches * 0.1)
            roleplay_type = roleplay_type or "companion"

        # NSFW roleplay signals.
        if _contains_any(pl, self.nsfw_roleplay_signals) or _contains_any(sp, self.nsfw_roleplay_signals):
            is_nsfw = True
            confidence += 0.2
            roleplay_type = "erp"

        # Conversation history analysis.
        if messages:
            confidence += self._analyze_history(messages) * 0.3

        is_roleplay = confidence >= 0.5
        if not is_roleplay:
            roleplay_type = None

        # If roleplay but no explicit nsfw indicators, still allow separate nsfw text check.
        if is_roleplay and not is_nsfw:
            is_nsfw = self._check_nsfw_text(prompt, system_prompt)

        return RoleplayClassification(
            is_roleplay=is_roleplay,
            confidence=min(1.0, confidence),
            roleplay_type=roleplay_type,
            is_nsfw=is_nsfw,
            character_slug=None,
        )

    def _analyze_history(self, messages: List[Dict[str, object]]) -> float:
        score = 0.0
        for msg in messages[-10:]:
            content = msg.get("content", "")
            if isinstance(content, str):
                if re.search(r"\*[^*]+\*", content):
                    score += 0.1
                if re.search(r"\byou (feel|see|notice|find yourself)\b", content, re.I):
                    score += 0.1
        return min(1.0, score)

    def _check_nsfw_text(self, prompt: str, system_prompt: Optional[str]) -> bool:
        text = f"{prompt}\n{system_prompt or ''}".lower()
        return _contains_any(
            text,
            {
                "nsfw",
                "explicit",
                "porn",
                "sex",
                "nude",
                "blowjob",
                "anal",
                "cum",
                "orgasm",
                "erotic",
                "smut",
            },
        )

