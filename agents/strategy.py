from __future__ import annotations

import json
import os
import re

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import retry, stop_after_attempt, wait_exponential

from api.models import CreativeStrategy, PipelineState

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

SYSTEM_PROMPT = """You are a senior creative strategist at a top digital marketing agency specializing in ecommerce brands.
Given structured product information, develop a rich creative strategy.

Return a JSON object with these exact keys:
- hooks: list of 5 powerful ad hooks / opening lines that grab attention (list of strings)
- audience_angles: list of 4 distinct audience angles or pain-point framings (list of strings)
- visual_themes: list of 5 distinct visual/aesthetic themes for content (e.g. "minimalist white studio", "lifestyle outdoor adventure") (list of strings)
- captions: list of 5 engaging social media captions (each under 150 chars, emoji-friendly) (list of strings)
- color_palette_suggestions: list of 4 color palette descriptions (e.g. "warm earth tones: terracotta, sand, olive") (list of strings)
- mood: overall brand mood in 3-5 words (string)

Make the content specific to the product, not generic. Reflect the brand tone.
Return ONLY valid JSON. No markdown fences, no extra text."""


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def _call_groq(product_summary: str) -> dict:
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=GROQ_API_KEY,
        temperature=0.7,
        max_tokens=2000,
    )
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Product info:\n{product_summary}\n\nGenerate creative strategy:"),
    ]
    response = llm.invoke(messages)
    raw = response.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


async def run_strategy_agent(state: PipelineState) -> PipelineState:
    if state.error:
        return state

    info = state.product_info
    product_summary = f"""
Product: {info.title}
Brand: {info.brand_name} ({info.brand_tone} tone)
Description: {info.description}
Key features: {', '.join(info.features[:6])}
Pricing: {info.pricing}
Target audience: {info.target_audience}
Sample reviews: {' | '.join(info.reviews[:3])}
""".strip()

    try:
        data = _call_groq(product_summary)
        state.creative_strategy = CreativeStrategy(
            hooks=data.get("hooks", []),
            audience_angles=data.get("audience_angles", []),
            visual_themes=data.get("visual_themes", []),
            captions=data.get("captions", []),
            color_palette_suggestions=data.get("color_palette_suggestions", []),
            mood=data.get("mood", ""),
        )
    except Exception as exc:
        state.error = f"Strategy agent failed: {exc}"

    return state
