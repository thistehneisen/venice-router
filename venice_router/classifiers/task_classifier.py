from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Set


class TaskType(str, Enum):
    TEXT = "TEXT"
    CODE = "CODE"
    IMAGE_GENERATION = "IMAGE_GENERATION"
    IMAGE_EDITING = "IMAGE_EDITING"
    VIDEO_GENERATION = "VIDEO_GENERATION"
    VISION = "VISION"


@dataclass(frozen=True)
class TaskClassification:
    task_type: TaskType
    confidence: float


def _contains_any(haystack: str, needles: Set[str]) -> bool:
    return any(n in haystack for n in needles)


class TaskClassifier:
    """
    Fast heuristic classifier.

    The architecture doc proposes using LLMRouter + ML classifiers; this implementation
    provides the same *interfaces* and decision stages, with lightweight heuristics
    so the service runs without heavyweight model artifacts.
    """

    def classify(
        self,
        *,
        prompt: str,
        has_image: bool = False,
        image_source: Optional[str] = None,
        image_count: int = 0,
        has_mask: bool = False,
        has_video: bool = False,
        has_audio: bool = False,
    ) -> TaskClassification:
        p = (prompt or "").strip().lower()

        # Explicit editing signals.
        if has_mask or _contains_any(
            p,
            {
                "inpaint",
                "remove background",
                "erase",
                "edit this",
                "edit the image",
                "change the background",
                "replace the background",
                "make the person",
                "make the subject",
            },
        ):
            if has_image or image_count > 0:
                return TaskClassification(TaskType.IMAGE_EDITING, 0.85)

        # Video signals.
        # Avoid triggering on the bare word "video" (e.g. "I like video games").
        video_phrases = {
            "make a video",
            "create a video",
            "generate a video",
            "turn this into a video",
            "turn it into a video",
            "convert this into a video",
            "convert it into a video",
            "text to video",
            "text-to-video",
            "image to video",
            "image-to-video",
            "t2v",
            "i2v",
            "v2v",
            "animate",
            "animation",
            "motion",
            "cinematic clip",
        }
        if has_video or _contains_any(p, video_phrases):
            return TaskClassification(TaskType.VIDEO_GENERATION, 0.8)

        # Vision: user explicitly asks about an attached user image.
        if has_image and (image_source == "USER" or image_source == "user"):
            if "?" in p or _contains_any(
                p,
                {
                    "what is in this image",
                    "what's in this image",
                    "what is in the image",
                    "describe this image",
                    "describe this photo",
                    "what do you see",
                    "can you read this",
                    "what does it say",
                    "identify",
                    "analyze",
                    "caption",
                },
            ):
                return TaskClassification(TaskType.VISION, 0.8)

        # Image generation signals.
        if _contains_any(
            p,
            {
                "generate an image",
                "generate image",
                "create an image",
                "create image",
                "make an image",
                "draw",
                "render",
                "illustration",
                "show me an image",
                "picture of",
                "photo of",
                "make a picture",
            },
        ):
            return TaskClassification(TaskType.IMAGE_GENERATION, 0.75)

        # Code signals.
        if "```" in p or _contains_any(
            p,
            {
                "write code",
                "bug",
                "debug",
                "stack trace",
                "typescript",
                "javascript",
                "python",
                "rust",
                "golang",
                "sql",
                "compile",
                "unit test",
                "function",
                "class ",
                "import ",
                "npm ",
                "pip ",
            },
        ):
            return TaskClassification(TaskType.CODE, 0.65)

        # Default.
        return TaskClassification(TaskType.TEXT, 0.6)

