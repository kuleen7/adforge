from __future__ import annotations

import json
import os
import re

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import retry, stop_after_attempt, wait_exponential

from api.models import GenerationPrompts, PipelineState

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

SYSTEM_PROMPT = """You are an expert AI art director who writes highly effective prompts for SDXL image generation
and CogVideoX video generation models.

Given a creative strategy for a product, produce:
- 5 distinct image prompts optimized for SDXL (Stable Diffusion XL)
- 2 video prompts optimized for CogVideoX
- 1 shared negative prompt

SDXL image prompt rules:
- Start with the subject, then style/medium, then lighting, then mood
- Include photo/render style keywords: "product photography", "studio lighting", "8k", "hyperrealistic", etc.
- Weave in the visual theme and color palette
- Each prompt should be 40-80 words
- Make each of the 5 prompts DISTINCT (different angle, setting, style)

CogVideoX video prompt rules:
- Describe motion explicitly: "camera slowly pans", "product rotates", "liquid pours"
- Include temporal flow: "opening shot", "transitions to", "ending on"
- Keep prompts 50-100 words
- Focus on cinematic quality: "cinematic 4K", "smooth motion", "professional lighting"

Return ONLY a JSON object with keys:
- image_prompts: list of exactly 5 strings
- video_prompts: list of exactly 2 strings
- negative_prompt: one string covering what to avoid

No markdown fences. No extra text. Valid JSON only."""


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def _call_groq(strategy_summary: str) -> dict:
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=GROQ_API_KEY,
        temperature=0.8,
        max_tokens=3000,
    )
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Creative strategy:\n{strategy_summary}\n\nGenerate optimized prompts:"),
    ]
    response = llm.invoke(messages)
    raw = response.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


async def run_prompt_gen_agent(state: PipelineState) -> PipelineState:
    if state.error:
        return state

    info = state.product_info
    strat = state.creative_strategy

    strategy_summary = f"""
Product: {info.title} by {info.brand_name}
Brand tone: {info.brand_tone}
Mood: {strat.mood}
Visual themes: {', '.join(strat.visual_themes)}
Color palettes: {', '.join(strat.color_palette_suggestions)}
Hooks: {' | '.join(strat.hooks[:3])}
Audience angles: {', '.join(strat.audience_angles[:3])}
Key features: {', '.join(info.features[:5])}
Target audience: {info.target_audience}
""".strip()

    try:
        data = _call_groq(strategy_summary)

        image_prompts = data.get("image_prompts", [])[:5]
        video_prompts = data.get("video_prompts", [])[:2]

        while len(image_prompts) < 5:
            image_prompts.append(
                f"Professional product photography of {info.title}, studio lighting, "
                f"clean background, 8k, hyperrealistic, commercial quality"
            )
        while len(video_prompts) < 2:
            video_prompts.append(
                f"Cinematic 4K product showcase of {info.title}, smooth camera movement, "
                f"professional studio lighting, elegant transitions"
            )

        state.generation_prompts = GenerationPrompts(
            image_prompts=image_prompts,
            video_prompts=video_prompts,
            negative_prompt=data.get(
                "negative_prompt",
                "blurry, low quality, distorted, watermark, text overlay, nsfw, "
                "oversaturated, poorly lit, amateur, grainy",
            ),
        )
    except Exception as exc:
        state.error = f"Prompt generation agent failed: {exc}"

    return state
