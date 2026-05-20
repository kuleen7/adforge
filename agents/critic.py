from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

from api.models import CriticScore, PipelineState

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
REGEN_THRESHOLD = float(os.getenv("CRITIC_THRESHOLD", "6.0"))

SYSTEM_PROMPT = """You are a quality control specialist for AI-generated marketing assets at an ecommerce brand.

Given:
1. Product context (name, brand, tone, key features)
2. The original generation prompt that was used
3. Image metadata (size, brightness stats) or video metadata

Score the asset on 3 axes from 0 to 10:
- relevance: How well does the asset represent the product and match the prompt?
- brand_consistency: Does the visual approach match the brand tone and target audience?
- quality: Based on technical indicators (size, composition diversity), how likely is this high quality?

Also provide 1-2 sentences of actionable feedback.

Return JSON with keys: relevance (float), brand_consistency (float), quality (float), feedback (string)
Return ONLY valid JSON. No markdown, no extra text."""


def _image_heuristics(path: str) -> dict:
    try:
        img = Image.open(path).convert("RGB")
        import numpy as np
        arr = np.array(img)
        return {
            "width": img.width,
            "height": img.height,
            "mean_brightness": float(arr.mean()),
            "std_brightness": float(arr.std()),
            "aspect_ratio": round(img.width / img.height, 2),
        }
    except Exception:
        return {"width": 0, "height": 0, "mean_brightness": 0, "std_brightness": 0}


def _video_heuristics(path: str) -> dict:
    try:
        import imageio
        reader = imageio.get_reader(path)
        meta = reader.get_meta_data()
        return {
            "fps": meta.get("fps", 0),
            "n_frames": meta.get("nframes", 0),
            "size": meta.get("size", (0, 0)),
        }
    except Exception:
        return {"fps": 0, "n_frames": 0}


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def _call_groq(product_context: str, prompt_used: str, metadata: dict, asset_type: str) -> dict:
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=GROQ_API_KEY,
        temperature=0.1,
        max_tokens=500,
    )
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Asset type: {asset_type}\n"
                f"Product context: {product_context}\n"
                f"Generation prompt used: {prompt_used}\n"
                f"Asset metadata: {json.dumps(metadata)}\n\n"
                "Score this asset:"
            )
        ),
    ]
    response = llm.invoke(messages)
    raw = response.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


def _score_asset(
    asset_path: str,
    asset_type: str,
    prompt_used: str,
    product_context: str,
) -> CriticScore:
    if asset_type == "image":
        metadata = _image_heuristics(asset_path)
    else:
        metadata = _video_heuristics(asset_path)

    try:
        scores = _call_groq(product_context, prompt_used, metadata, asset_type)
        relevance = float(scores.get("relevance", 5.0))
        brand_consistency = float(scores.get("brand_consistency", 5.0))
        quality = float(scores.get("quality", 5.0))
        feedback = scores.get("feedback", "")
    except Exception as exc:
        if asset_type == "image":
            quality = 7.0 if metadata.get("width", 0) >= 512 else 4.0
        else:
            quality = 7.0 if metadata.get("n_frames", 0) > 10 else 4.0
        relevance = 6.0
        brand_consistency = 6.0
        feedback = f"LLM scoring unavailable ({exc}); heuristic fallback used."

    overall = (relevance + brand_consistency + quality) / 3
    passed = min(relevance, brand_consistency, quality) >= REGEN_THRESHOLD

    return CriticScore(
        asset_path=asset_path,
        asset_type=asset_type,
        relevance=round(relevance, 2),
        brand_consistency=round(brand_consistency, 2),
        quality=round(quality, 2),
        overall=round(overall, 2),
        passed=passed,
        feedback=feedback,
    )


async def run_critic_agent(state: PipelineState) -> PipelineState:
    if state.error:
        return state

    info = state.product_info
    prompts = state.generation_prompts

    product_context = (
        f"Product: {info.title} | Brand: {info.brand_name} | "
        f"Tone: {info.brand_tone} | Audience: {info.target_audience} | "
        f"Features: {', '.join(info.features[:4])}"
    )

    scores: list[CriticScore] = []

    for i, path in enumerate(state.image_paths):
        prompt = prompts.image_prompts[i] if i < len(prompts.image_prompts) else ""
        score = _score_asset(path, "image", prompt, product_context)
        scores.append(score)

    for i, path in enumerate(state.video_paths):
        prompt = prompts.video_prompts[i] if i < len(prompts.video_prompts) else ""
        score = _score_asset(path, "video", prompt, product_context)
        scores.append(score)

    state.critic_scores = scores

    failed = [s for s in scores if not s.passed]
    if failed and state.regeneration_count < 2:
        state.regeneration_count += 1
    else:
        state.completed = True

    return state
