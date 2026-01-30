from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Set


NsfwSubcategory = Literal["hetero", "lesbian", "gay_male", "anime_nsfw", "other_nsfw"]
StyleCategory = Literal["anime", "photorealistic", "artistic", "general"]


@dataclass(frozen=True)
class ContentClassification:
    is_nsfw: bool
    nsfw_subcategory: Optional[NsfwSubcategory] = None
    style_category: Optional[StyleCategory] = None
    confidence: float = 0.5


def _contains_any(haystack: str, needles: Set[str]) -> bool:
    return any(n in haystack for n in needles)


class ContentClassifier:
    """
    Lightweight content classifier:
    - Binary NSFW detection
    - NSFW subcategory detection (simple keywords)
    - SFW style detection (anime/photo/art/general)
    """

    _nsfw_keywords = {
        "nsfw",
        "nude",
        "naked",
        "porn",
        "xxx",
        "explicit",
        "erotic",
        "sex",
        "sexual",
        "penis",
        "vagina",
        "boobs",
        "nipples",
        "genitals",
        "cum",
        "blowjob",
        "anal",
        "fetish",
        "bdsm",
        "orgasm",
        "masturbat",
    }

    _anime_keywords = {
        "anime",
        "manga",
        "waifu",
        "kawaii",
        "chibi",
        "moe",
        "vtuber",
        "hatsune miku",
        "genshin",
        "arknights",
        "azur lane",
        "1girl",
        "2girls",
        "1boy",
        "2boys",
        "masterpiece",
        "best quality",
        "highres",
    }

    _photo_keywords = {
        "photo",
        "photograph",
        "photorealistic",
        "realistic",
        "dslr",
        "canon",
        "nikon",
        "35mm",
        "cinematic",
        "film grain",
        "bokeh",
    }

    _art_keywords = {
        "painting",
        "oil paint",
        "watercolor",
        "impressionist",
        "surreal",
        "abstract",
        "artstation",
        "concept art",
        "illustration",
    }

    _lesbian_keywords = {
        "lesbian",
        "girl on girl",
        "female female",
        "two women",
        "women kissing",
    }

    _gay_male_keywords = {
        "gay",
        "gay male",
        "yaoi",
        "two men",
        "men kissing",
        "male male",
    }

    _hetero_keywords = {
        "hetero",
        "straight",
        "boyfriend",
        "girlfriend",
        "man and woman",
        "male female",
    }

    _anime_nsfw_keywords = {
        "hentai",
        "doujin",
        "ecchi",
        "r18",
        "r-18",
        "harem",
    }

    def classify(self, prompt: str) -> ContentClassification:
        p = (prompt or "").lower()

        is_nsfw = _contains_any(p, self._nsfw_keywords) or _contains_any(p, self._anime_nsfw_keywords)
        if not is_nsfw:
            style = self._classify_style(p)
            return ContentClassification(
                is_nsfw=False,
                nsfw_subcategory=None,
                style_category=style,
                confidence=0.85,
            )

        # NSFW subcategory.
        if _contains_any(p, self._anime_keywords) or _contains_any(p, self._anime_nsfw_keywords):
            return ContentClassification(True, "anime_nsfw", None, 0.9)
        if _contains_any(p, self._lesbian_keywords):
            return ContentClassification(True, "lesbian", None, 0.85)
        if _contains_any(p, self._gay_male_keywords):
            return ContentClassification(True, "gay_male", None, 0.85)
        if _contains_any(p, self._hetero_keywords):
            return ContentClassification(True, "hetero", None, 0.75)

        return ContentClassification(True, "other_nsfw", None, 0.7)

    def _classify_style(self, p: str) -> StyleCategory:
        if _contains_any(p, self._anime_keywords):
            return "anime"
        if _contains_any(p, self._photo_keywords):
            return "photorealistic"
        if _contains_any(p, self._art_keywords):
            return "artistic"
        return "general"

