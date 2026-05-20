from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field
import uuid
from datetime import datetime


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


class ProductInfo(BaseModel):
    url: str = ""
    title: str = ""
    description: str = ""
    features: list[str] = Field(default_factory=list)
    pricing: str = ""
    reviews: list[str] = Field(default_factory=list)
    brand_name: str = ""
    brand_tone: str = ""
    target_audience: str = ""
    raw_html_snippet: str = ""


class CreativeStrategy(BaseModel):
    hooks: list[str] = Field(default_factory=list)
    audience_angles: list[str] = Field(default_factory=list)
    visual_themes: list[str] = Field(default_factory=list)
    captions: list[str] = Field(default_factory=list)
    color_palette_suggestions: list[str] = Field(default_factory=list)
    mood: str = ""


class GenerationPrompts(BaseModel):
    image_prompts: list[str] = Field(default_factory=list)
    video_prompts: list[str] = Field(default_factory=list)
    negative_prompt: str = "blurry, low quality, distorted, watermark, text overlay, nsfw"


class CriticScore(BaseModel):
    asset_path: str
    asset_type: str
    relevance: float = 0.0
    brand_consistency: float = 0.0
    quality: float = 0.0
    overall: float = 0.0
    passed: bool = False
    feedback: str = ""


class PipelineState(BaseModel):
    job_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    url: str = ""
    product_info: ProductInfo = Field(default_factory=ProductInfo)
    creative_strategy: CreativeStrategy = Field(default_factory=CreativeStrategy)
    generation_prompts: GenerationPrompts = Field(default_factory=GenerationPrompts)
    image_paths: list[str] = Field(default_factory=list)
    video_paths: list[str] = Field(default_factory=list)
    critic_scores: list[CriticScore] = Field(default_factory=list)
    regeneration_count: int = 0
    error: str | None = None
    completed: bool = False


class RunJobRequest(BaseModel):
    url: str = Field(..., description="Product page URL to process")


class BulkJobRequest(BaseModel):
    urls: list[str] = Field(..., description="List of product URLs")


class JobResponse(BaseModel):
    job_id: str
    url: str
    status: JobStatus
    output_paths: dict[str, list[str]] = Field(default_factory=dict)
    error: str | None = None
    created_at: str
    updated_at: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    progress_step: str = ""
    output_paths: dict[str, list[str]] = Field(default_factory=dict)
    critic_scores: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


class BulkUploadResponse(BaseModel):
    batch_id: str
    total: int
    job_ids: list[str]
    message: str
