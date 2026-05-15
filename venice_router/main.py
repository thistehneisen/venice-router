from __future__ import annotations

import time
from typing import Any, Dict, List, Literal, Optional, Set

from fastapi import FastAPI, Header
from pydantic import BaseModel, Field

# Entitlement tier is a trust decision and must NOT come from the
# client-controlled request body. It is resolved from a header that only the
# trusted internal caller (outerface) is allowed to set; anything else (e.g.
# a direct/untrusted client) is treated as the lowest tier.
ALLOWED_TIERS = {"free", "pro", "api"}
USER_TIER_HEADER = "X-Venice-User-Tier"


def _resolve_user_tier(header_value: Optional[str]) -> str:
    if header_value and header_value.lower() in ALLOWED_TIERS:
        return header_value.lower()
    return "free"

from .classifiers.complexity_classifier import ComplexityClassifier
from .classifiers.content_classifier import ContentClassifier
from .classifiers.roleplay_classifier import RoleplayClassifier
from .classifiers.task_classifier import TaskClassifier, TaskType
from .model_selector import ModelSelector

app = FastAPI(title="Venice Unified Router", version="v3")

task_classifier = TaskClassifier()
content_classifier = ContentClassifier()
complexity_classifier = ComplexityClassifier()
roleplay_classifier = RoleplayClassifier()
model_selector = ModelSelector()


class RouterMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class RouterRequest(BaseModel):
    prompt: str
    messages: Optional[List[RouterMessage]] = None
    system_prompt: Optional[str] = None

    has_image: bool = False
    image_count: int = 0
    image_source: Optional[Literal["USER", "GENERATED"]] = None

    has_mask: bool = False
    has_video: bool = False
    has_audio: bool = False

    # NOTE: user_tier intentionally removed from the request body. It is an
    # entitlement/cost decision and is resolved server-side from a trusted
    # header (see _resolve_user_tier), never from caller-supplied JSON.
    prefer_speed: bool = False
    prefer_quality: bool = False

    # Roleplay signals
    character_slug: Optional[str] = None
    is_character_conversation: bool = False


class ModelOut(BaseModel):
    id: str
    friendlyName: str


class SettingsOverride(BaseModel):
    temperature: Optional[float] = None
    top_p: Optional[float] = None


class RouterResponse(BaseModel):
    task_type: Literal[
        "TEXT",
        "CODE",
        "IMAGE_GENERATION",
        "IMAGE_EDITING",
        "VIDEO_GENERATION",
        "VISION",
    ]
    route: Literal["text", "code", "image", "inpainting", "video", "vision"]

    is_nsfw: bool
    nsfw_subcategory: Optional[Literal["hetero", "lesbian", "gay_male", "anime_nsfw", "other_nsfw"]] = None
    style_category: Optional[Literal["anime", "photorealistic", "artistic", "general"]] = None

    complexity_tier: Optional[
        Literal[
            "FAST",
            "BALANCED",
            "INTELLIGENT",
            "REASONING",
            "ROLEPLAY",
            "ROLEPLAY_NSFW",
            "UNCENSORED",
        ]
    ] = None

    is_roleplay: bool = False
    roleplay_type: Optional[Literal["character", "creative_fiction", "companion", "erp"]] = None
    roleplay_confidence: Optional[float] = None

    models: List[ModelOut]
    settings_override: Optional[SettingsOverride] = None
    force_auto_enhance_prompt: bool = False

    version: Literal["v3"] = Field(default="v3")
    latency_ms: float


def _map_task_to_route(task_type: TaskType) -> str:
    if task_type == TaskType.IMAGE_GENERATION:
        return "image"
    if task_type == TaskType.IMAGE_EDITING:
        return "inpainting"
    if task_type == TaskType.VIDEO_GENERATION:
        return "video"
    if task_type == TaskType.VISION:
        return "vision"
    if task_type == TaskType.CODE:
        return "code"
    return "text"


def _should_enhance(task_type: TaskType, request: RouterRequest) -> bool:
    # Placeholder: keep behavior off by default.
    _ = (task_type, request)
    return False


@app.post("/v1/route", response_model=RouterResponse)
async def route_request(
    request: RouterRequest,
    x_venice_user_tier: Optional[str] = Header(default=None, alias=USER_TIER_HEADER),
) -> RouterResponse:
    start = time.perf_counter()
    user_tier = _resolve_user_tier(x_venice_user_tier)

    task_result = task_classifier.classify(
        prompt=request.prompt,
        has_image=request.has_image,
        image_source=request.image_source,
        image_count=request.image_count,
        has_mask=request.has_mask,
        has_video=request.has_video,
        has_audio=request.has_audio,
    )
    task_type = task_result.task_type

    content_result = None
    if task_type in set([TaskType.IMAGE_GENERATION, TaskType.IMAGE_EDITING, TaskType.VIDEO_GENERATION]):
        content_result = content_classifier.classify(request.prompt)

    roleplay_result = None
    if task_type == TaskType.TEXT:
        roleplay_result = roleplay_classifier.classify(
            prompt=request.prompt,
            messages=[m.model_dump() for m in request.messages] if request.messages else None,
            system_prompt=request.system_prompt,
            character_slug=request.character_slug,
        )

    complexity_tier: Optional[str] = None
    if task_type in set([TaskType.TEXT, TaskType.CODE, TaskType.VISION]):
        if roleplay_result and roleplay_result.is_roleplay:
            complexity_tier = "ROLEPLAY_NSFW" if roleplay_result.is_nsfw else "ROLEPLAY"
        else:
            cc = complexity_classifier.classify(
                prompt=request.prompt,
                messages=[m.model_dump() for m in request.messages] if request.messages else None,
                task_type=task_type.value,
            )
            complexity_tier = cc.tier

    selector_request = request.model_dump()
    selector_request["user_tier"] = user_tier
    selected_models = model_selector.select(
        task_type=task_type.value,
        content_result=content_result,
        complexity_tier=complexity_tier,  # type: ignore[arg-type]
        roleplay_result=roleplay_result,
        request=selector_request,
    )

    settings_override: Optional[SettingsOverride] = None
    if roleplay_result and roleplay_result.is_roleplay:
        settings_override = SettingsOverride(temperature=1.0, top_p=0.95)

    latency_ms = (time.perf_counter() - start) * 1000

    is_nsfw = False
    if content_result is not None:
        is_nsfw = content_result.is_nsfw
    elif roleplay_result is not None:
        is_nsfw = roleplay_result.is_nsfw

    return RouterResponse(
        task_type=task_type.value,
        route=_map_task_to_route(task_type),
        is_nsfw=is_nsfw,
        nsfw_subcategory=(content_result.nsfw_subcategory if content_result else None),
        style_category=(content_result.style_category if content_result else None),
        complexity_tier=complexity_tier,
        is_roleplay=bool(roleplay_result.is_roleplay) if roleplay_result else False,
        roleplay_type=(roleplay_result.roleplay_type if roleplay_result else None),
        roleplay_confidence=(roleplay_result.confidence if roleplay_result else None),
        models=[ModelOut(**m) for m in selected_models],
        settings_override=settings_override,
        force_auto_enhance_prompt=_should_enhance(task_type, request),
        latency_ms=latency_ms,
    )


@app.get("/v1/health")
async def health() -> Dict[str, Any]:
    return {"status": "healthy", "version": "v3"}


@app.get("/v1/metrics")
async def metrics() -> str:
    # Placeholder so callers can wire up Prometheus later.
    return ""

