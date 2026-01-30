from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

from .classifiers.content_classifier import ContentClassification
from .classifiers.roleplay_classifier import RoleplayClassification


TaskType = Literal["TEXT", "CODE", "IMAGE_GENERATION", "IMAGE_EDITING", "VIDEO_GENERATION", "VISION"]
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
class ModelInfo:
    id: str
    friendlyName: str


class ModelSelector:
    """
    Rule-based model selection that matches existing Venice model IDs in `outerface`.

    Notes:
    - This service does *not* enforce user entitlement; `outerface` filters models by access.
    - IDs are expected to match `venice/outerface/src/lib/venice-models/model-definitions/**`.
    """

    def select(
        self,
        *,
        task_type: TaskType,
        content_result: Optional[ContentClassification],
        complexity_tier: Optional[ComplexityTier],
        roleplay_result: Optional[RoleplayClassification],
        request: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        if task_type == "IMAGE_GENERATION":
            return [m.__dict__ for m in self._select_image_models(content_result, request)]
        if task_type == "IMAGE_EDITING":
            return [m.__dict__ for m in self._select_editing_models(content_result, request)]
        if task_type == "VIDEO_GENERATION":
            return [m.__dict__ for m in self._select_video_models(request)]
        if task_type == "VISION":
            return [m.__dict__ for m in self._select_vision_models(request)]
        if task_type == "CODE":
            return [m.__dict__ for m in self._select_code_models(request)]
        return [m.__dict__ for m in self._select_text_models(complexity_tier, request, roleplay_result)]

    # -------------------------------------------------------------------------
    # Image
    # -------------------------------------------------------------------------

    def _select_image_models(
        self, content: Optional[ContentClassification], request: Dict[str, Any]
    ) -> List[ModelInfo]:
        prefer_speed = bool(request.get("prefer_speed"))
        prefer_quality = bool(request.get("prefer_quality"))

        # Defaults that exist in `outerface`.
        default_general = [
            ModelInfo(id="z-image-turbo", friendlyName="Z-Image Turbo"),
            ModelInfo(id="hidream", friendlyName="HiDream"),
        ]

        if content and content.is_nsfw:
            if content.nsfw_subcategory == "anime_nsfw":
                return [ModelInfo(id="wai-illu", friendlyName="Anime (WAI)")]
            # Default NSFW model.
            return [ModelInfo(id="lustify-sdxl", friendlyName="Lustify SDXL")]

        style = content.style_category if content else "general"
        if style == "anime":
            return [ModelInfo(id="wai-illu", friendlyName="Anime (WAI)")]
        if style == "photorealistic":
            if prefer_quality:
                return [ModelInfo(id="stable-diffusion-3.5-rev2", friendlyName="Venice SD35")]
            return [ModelInfo(id="z-image-turbo", friendlyName="Z-Image Turbo")]
        if style == "artistic":
            return [ModelInfo(id="hidream", friendlyName="HiDream")]

        # General/default.
        if prefer_speed:
            return [ModelInfo(id="z-image-turbo", friendlyName="Z-Image Turbo")]
        if prefer_quality:
            return [ModelInfo(id="hidream", friendlyName="HiDream")]
        return default_general

    def _select_editing_models(
        self, content: Optional[ContentClassification], request: Dict[str, Any]
    ) -> List[ModelInfo]:
        # NSFW editing is not supported: fall back to generation.
        if content and content.is_nsfw:
            return self._select_image_models(content, request)

        image_count = int(request.get("image_count") or 0)
        has_mask = bool(request.get("has_mask"))

        # Multi-image editing.
        if image_count > 1:
            return [ModelInfo(id="qwen-edit", friendlyName="Qwen Edit 2511")]

        # Single image with mask (inpainting).
        if has_mask:
            return [ModelInfo(id="qwen-edit", friendlyName="Qwen Edit 2511")]

        return [ModelInfo(id="qwen-edit", friendlyName="Qwen Edit 2511")]

    # -------------------------------------------------------------------------
    # Video
    # -------------------------------------------------------------------------

    def _select_video_models(self, request: Dict[str, Any]) -> List[ModelInfo]:
        has_video = bool(request.get("has_video"))
        has_image = bool(request.get("has_image"))
        prefer_quality = bool(request.get("prefer_quality"))

        # Video-to-video (extension/editing).
        if has_video:
            return [
                ModelInfo(id="runway-gen4-aleph-video-to-video", friendlyName="Runway Gen-4 Aleph"),
            ]

        # Image-to-video.
        if has_image:
            if prefer_quality:
                return [
                    ModelInfo(id="runway-gen4-turbo-image-to-video", friendlyName="Runway Gen-4 Turbo"),
                    ModelInfo(id="kling-2.6-pro-image-to-video", friendlyName="Kling 2.6 Pro"),
                ]
            return [
                ModelInfo(id="wan-2.6-image-to-video", friendlyName="Wan 2.6"),
                ModelInfo(id="ltx-2-fast-image-to-video", friendlyName="LTX Video 2.0 Fast"),
            ]

        # Text-to-video.
        if prefer_quality:
            return [
                ModelInfo(id="sora-2-text-to-video", friendlyName="Sora 2"),
                ModelInfo(id="kling-2.6-pro-text-to-video", friendlyName="Kling 2.6 Pro"),
            ]
        return [
            ModelInfo(id="wan-2.6-text-to-video", friendlyName="Wan 2.6"),
            ModelInfo(id="ltx-2-fast-text-to-video", friendlyName="LTX Video 2.0 Fast"),
        ]

    # -------------------------------------------------------------------------
    # Text / code / vision
    # -------------------------------------------------------------------------

    def _select_code_models(self, request: Dict[str, Any]) -> List[ModelInfo]:
        # Keep this conservative: return models that exist in `outerface`.
        # Entitlements/availability are enforced by Outerface (it will filter + fall back).
        prefer_speed = bool(request.get("prefer_speed"))
        user_tier = str(request.get("user_tier") or "free").lower()
        if prefer_speed:
            # This is commonly available via OpenRouter; if disabled, Outerface will fall back.
            return [ModelInfo(id="grok-code-fast-1", friendlyName="Grok Code Fast")]
        if user_tier in {"pro", "api"}:
            return [ModelInfo(id="qwen3-coder-480b-a35b-instruct", friendlyName="Qwen 3 Coder 480B")]
        return [ModelInfo(id="mistral-31-24b", friendlyName="Venice Medium")]

    def _select_vision_models(self, request: Dict[str, Any]) -> List[ModelInfo]:
        # Prefer the default vision-capable text model (Outerface will enforce actual defaults).
        return [ModelInfo(id="mistral-31-24b", friendlyName="Venice Medium")]

    def _select_text_models(
        self,
        complexity_tier: Optional[ComplexityTier],
        request: Dict[str, Any],
        roleplay: Optional[RoleplayClassification],
    ) -> List[ModelInfo]:
        prefer_speed = bool(request.get("prefer_speed"))
        prefer_quality = bool(request.get("prefer_quality"))

        # Roleplay overrides.
        if roleplay and roleplay.is_roleplay:
            if roleplay.is_nsfw:
                return [
                    ModelInfo(id="dolphin-3.0-mistral-24b-1dot1", friendlyName="Venice Uncensored 1.1")
                ]
            return [
                ModelInfo(id="dolphin-3.0-mistral-24b-1dot1", friendlyName="Venice Uncensored 1.1"),
                ModelInfo(id="mistral-31-24b", friendlyName="Venice Medium"),
            ]

        # Explicit user preference.
        user_tier = str(request.get("user_tier") or "free").lower()
        if prefer_speed:
            if user_tier in {"pro", "api"}:
                return [ModelInfo(id="qwen3-4b", friendlyName="Venice Small")]
            return [ModelInfo(id="mistral-31-24b", friendlyName="Venice Medium")]
        if prefer_quality:
            return [ModelInfo(id="mistral-31-24b", friendlyName="Venice Medium")]

        tier = complexity_tier or "BALANCED"
        if tier == "FAST":
            if user_tier in {"pro", "api"}:
                return [ModelInfo(id="qwen3-4b", friendlyName="Venice Small")]
            return [ModelInfo(id="mistral-31-24b", friendlyName="Venice Medium")]
        if tier == "INTELLIGENT":
            return [ModelInfo(id="mistral-31-24b", friendlyName="Venice Medium")]
        if tier == "REASONING":
            # This is often API-only; Outerface will fall back to an available model.
            return [ModelInfo(id="zai-org-glm-4.7", friendlyName="GLM 4.7")]

        # BALANCED default.
        return [ModelInfo(id="mistral-31-24b", friendlyName="Venice Medium")]

