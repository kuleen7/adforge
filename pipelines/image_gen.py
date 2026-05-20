"""
Image Generation Pipeline

Priority order:
  1. Google Gemini (gemini-2.0-flash-preview-image-generation) — free via AI Studio
  2. HuggingFace Inference API — free tier with HF token
  3. Stability AI REST API     — free credits at platform.stability.ai
  4. Together AI               — requires deposit
  5. Local diffusers           — last resort, downloads model on first run
"""
from __future__ import annotations

import asyncio
import io
import os
import urllib.parse
from pathlib import Path

import requests
from PIL import Image

from api.models import PipelineState

OUTPUTS_DIR      = Path(__file__).parent.parent / "outputs"
IMAGE_WIDTH      = int(os.getenv("IMAGE_WIDTH",  "1024"))
IMAGE_HEIGHT     = int(os.getenv("IMAGE_HEIGHT", "1024"))
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY", "")
GOOGLE_API_KEY   = os.getenv("GOOGLE_API_KEY", "")
STABILITY_KEY    = os.getenv("STABILITY_API_KEY", "")
HF_API_TOKEN     = os.getenv("HF_API_TOKEN", "")


# ---------------------------------------------------------------------------
# 1. Together AI — FLUX.1-schnell-Free  (zero credits, just needs an account)
#    Sign up free at: https://api.together.ai
# ---------------------------------------------------------------------------

def _generate_via_together(prompt: str, seed: int, output_path: Path) -> str:
    import base64
    resp = requests.post(
        "https://api.together.ai/v1/images/generations",
        headers={
            "Authorization": f"Bearer {TOGETHER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": "black-forest-labs/FLUX.1-schnell-Free",
            "prompt": prompt,
            "width": IMAGE_WIDTH,
            "height": IMAGE_HEIGHT,
            "steps": 4,
            "n": 1,
            "seed": seed % (2**31),
            "response_format": "b64_json",
        },
        timeout=120,
    )
    resp.raise_for_status()
    b64 = resp.json()["data"][0]["b64_json"]
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path), format="PNG")
    return str(output_path)


# ---------------------------------------------------------------------------
# 2. Google Gemini / Imagen  (free tier — aistudio.google.com/apikey)
# ---------------------------------------------------------------------------

def _generate_via_gemini(prompt: str, seed: int, output_path: Path) -> str:
    import base64
    # gemini-2.0-flash-preview-image-generation is only on v1alpha, not v1beta
    url = (
        "https://generativelanguage.googleapis.com/v1alpha/models/"
        f"gemini-2.0-flash-preview-image-generation:generateContent"
        f"?key={GOOGLE_API_KEY}"
    )
    payload = {
        "contents": [{
            "parts": [{"text": f"Generate a high-quality marketing product image: {prompt}"}]
        }],
        "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
    }
    resp = requests.post(url, json=payload, timeout=90)
    resp.raise_for_status()
    data = resp.json()
    for part in data["candidates"][0]["content"]["parts"]:
        if "inlineData" in part:
            img_data = base64.b64decode(part["inlineData"]["data"])
            img = Image.open(io.BytesIO(img_data)).convert("RGB")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(str(output_path), format="PNG")
            return str(output_path)
    raise RuntimeError("Gemini returned no image in response")


# ---------------------------------------------------------------------------
# HuggingFace Inference API  (free tier — huggingface.co/join)
# ---------------------------------------------------------------------------

HF_IMAGE_MODEL = os.getenv("HF_IMAGE_MODEL", "stabilityai/stable-diffusion-2-1")

def _generate_via_hf(prompt: str, seed: int, output_path: Path) -> str:
    url = f"https://api-inference.huggingface.co/models/{HF_IMAGE_MODEL}"
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {HF_API_TOKEN}"},
        json={"inputs": prompt, "parameters": {"seed": seed % (2**32)}},
        timeout=120,
    )
    resp.raise_for_status()
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path), format="PNG")
    return str(output_path)


# ---------------------------------------------------------------------------
# 2. Stability AI  (free credits — sign up at platform.stability.ai)
# ---------------------------------------------------------------------------

def _generate_via_stability(prompt: str, negative_prompt: str, seed: int, output_path: Path) -> str:
    resp = requests.post(
        "https://api.stability.ai/v2beta/stable-image/generate/core",
        headers={
            "Authorization": f"Bearer {STABILITY_KEY}",
            "Accept": "image/*",
        },
        files={"none": ""},
        data={
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "output_format": "png",
            "width": IMAGE_WIDTH,
            "height": IMAGE_HEIGHT,
            "seed": seed % (2**32),
        },
        timeout=60,
    )
    resp.raise_for_status()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(resp.content)
    return str(output_path)


# ---------------------------------------------------------------------------
# 2. Pollinations.ai  (free, no key — bare endpoint only, no paid params)
# ---------------------------------------------------------------------------

def _generate_via_pollinations(prompt: str, seed: int, output_path: Path) -> str:
    encoded = urllib.parse.quote(prompt[:500])  # keep URL short
    url = f"https://image.pollinations.ai/prompt/{encoded}?nologo=true&seed={seed % 2**31}"
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path), format="PNG")
    return str(output_path)


# ---------------------------------------------------------------------------
# 3. Local diffusers  (no internet after first download)
# ---------------------------------------------------------------------------

_local_pipe = None

def _get_local_pipeline():
    global _local_pipe
    if _local_pipe is not None:
        return _local_pipe

    import torch
    from diffusers import StableDiffusionXLPipeline, StableDiffusionPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if torch.cuda.is_available() else torch.float32

    use_turbo = os.getenv("USE_SDXL_TURBO", "false").lower() == "true"

    if use_turbo:
        from diffusers import AutoPipelineForText2Image
        model_id = "stabilityai/sdxl-turbo"
        _local_pipe = AutoPipelineForText2Image.from_pretrained(
            model_id, torch_dtype=dtype
        ).to(device)
    else:
        model_id = os.getenv("LOCAL_SD_MODEL", "runwayml/stable-diffusion-v1-5")
        print(f"[image_gen] Loading {model_id} on {device} — this downloads ~4GB on first run")
        _local_pipe = StableDiffusionPipeline.from_pretrained(
            model_id, torch_dtype=dtype
        ).to(device)

    _local_pipe.enable_attention_slicing()
    return _local_pipe


def _generate_local(prompt: str, negative_prompt: str, seed: int, output_path: Path) -> str:
    import torch
    pipe = _get_local_pipeline()
    generator = torch.Generator().manual_seed(seed % (2**32))
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=int(os.getenv("SDXL_STEPS", "20")),
        guidance_scale=float(os.getenv("SDXL_GUIDANCE", "7.5")),
        generator=generator,
        width=min(IMAGE_WIDTH, 512),
        height=min(IMAGE_HEIGHT, 512),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(str(output_path), format="PNG")
    return str(output_path)


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

def _generate_single(prompt: str, negative_prompt: str, seed: int, output_path: Path) -> str:
    # 1. Stability AI — free credits at platform.stability.ai
    if STABILITY_KEY:
        try:
            return _generate_via_stability(prompt, negative_prompt, seed, output_path)
        except Exception as exc:
            print(f"[image_gen] Stability AI failed: {exc}")

    # 2. Google Gemini image generation (preview — may not be available in all regions)
    if GOOGLE_API_KEY:
        try:
            return _generate_via_gemini(prompt, seed, output_path)
        except Exception as exc:
            print(f"[image_gen] Gemini failed: {exc}")

    # 3. HuggingFace Inference API
    if HF_API_TOKEN:
        try:
            return _generate_via_hf(prompt, seed, output_path)
        except Exception as exc:
            print(f"[image_gen] HuggingFace failed: {exc}")

    # 4. Together AI — requires initial deposit
    if TOGETHER_API_KEY:
        try:
            return _generate_via_together(prompt, seed, output_path)
        except Exception as exc:
            print(f"[image_gen] Together AI failed: {exc}")

    # 5. Local — only if explicitly enabled via USE_LOCAL_SD=true (downloads ~4GB)
    if os.getenv("USE_LOCAL_SD", "false").lower() == "true":
        return _generate_local(prompt, negative_prompt, seed, output_path)

    raise RuntimeError(
        "No image API available. Add STABILITY_API_KEY to .env — "
        "free credits at platform.stability.ai"
    )


def _create_placeholder(path: Path) -> None:
    from PIL import ImageDraw
    img = Image.new("RGB", (512, 512), color=(20, 20, 20))
    ImageDraw.Draw(img).text((20, 240), "Image generation unavailable", fill=(180, 180, 180))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(path))


# ---------------------------------------------------------------------------
# Async entry point
# ---------------------------------------------------------------------------

async def run_image_generation(state: PipelineState) -> PipelineState:
    if state.error:
        return state

    job_dir = OUTPUTS_DIR / state.job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    prompts = state.generation_prompts
    loop    = asyncio.get_event_loop()

    tasks = [
        loop.run_in_executor(
            None, _generate_single,
            prompt, prompts.negative_prompt,
            hash(f"{state.job_id}_image_{i}") % (2**32),
            job_dir / f"image_{i+1:02d}.png",
        )
        for i, prompt in enumerate(prompts.image_prompts[:5])
    ]

    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
        paths = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"[image_gen] Image {i+1} failed: {result}")
                ph = job_dir / f"image_{i+1:02d}_placeholder.png"
                _create_placeholder(ph)
                paths.append(str(ph))
            else:
                paths.append(result)
        state.image_paths = paths
    except Exception as exc:
        state.error = f"Image generation failed: {exc}"

    return state
