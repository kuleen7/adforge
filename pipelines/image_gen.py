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
FAL_KEY          = os.getenv("FAL_KEY", "")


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


def _generate_via_gemini(prompt: str, seed: int, output_path: Path) -> str:
    import base64
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=GOOGLE_API_KEY)
    response = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=f"Generate a high-quality marketing product image: {prompt}",
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE", "TEXT"],
        ),
    )
    for part in response.candidates[0].content.parts:
        if part.inline_data is not None:
            img = Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(str(output_path), format="PNG")
            return str(output_path)
    raise RuntimeError("Gemini returned no image")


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


def _generate_via_stablehorde(prompt: str, seed: int, output_path: Path) -> str:
    import base64, time
    submit = requests.post(
        "https://stablehorde.net/api/v2/generate/async",
        headers={"apikey": "0000000000", "Content-Type": "application/json"},
        json={
            "prompt": prompt,
            "params": {
                "width": 512, "height": 512,
                "steps": 20, "seed": str(seed % (2**32)),
                "n": 1,
            },
            "models": ["stable_diffusion"],
            "r2": False,
        },
        timeout=30,
    )
    submit.raise_for_status()
    job_id = submit.json()["id"]

    for _ in range(60):
        time.sleep(10)
        check = requests.get(f"https://stablehorde.net/api/v2/generate/check/{job_id}", timeout=10)
        if check.json().get("done"):
            break

    result = requests.get(f"https://stablehorde.net/api/v2/generate/status/{job_id}", timeout=30)
    result.raise_for_status()
    generations = result.json().get("generations", [])
    if not generations:
        raise RuntimeError("StableHorde returned no generations")

    img_data = base64.b64decode(generations[0]["img"])
    img = Image.open(io.BytesIO(img_data)).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path), format="PNG")
    return str(output_path)


def _generate_via_fal(prompt: str, seed: int, output_path: Path) -> str:
    resp = requests.post(
        "https://fal.run/fal-ai/flux/schnell",
        headers={
            "Authorization": f"Key {FAL_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "prompt": prompt,
            "image_size": "square_hd",
            "num_inference_steps": 4,
            "seed": seed % (2**32),
            "num_images": 1,
        },
        timeout=120,
    )
    resp.raise_for_status()
    img_url = resp.json()["images"][0]["url"]
    img_resp = requests.get(img_url, timeout=60)
    img_resp.raise_for_status()
    img = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path), format="PNG")
    return str(output_path)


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


def _generate_via_pollinations(prompt: str, seed: int, output_path: Path) -> str:
    encoded = urllib.parse.quote(prompt[:500])  # keep URL short
    url = f"https://image.pollinations.ai/prompt/{encoded}?nologo=true&seed={seed % 2**31}"
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path), format="PNG")
    return str(output_path)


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


def _generate_single(prompt: str, negative_prompt: str, seed: int, output_path: Path) -> str:
    if GOOGLE_API_KEY:
        try:
            return _generate_via_gemini(prompt, seed, output_path)
        except Exception as exc:
            print(f"[image_gen] Gemini/Imagen failed: {exc}")

    if STABILITY_KEY:
        try:
            return _generate_via_stability(prompt, negative_prompt, seed, output_path)
        except Exception as exc:
            print(f"[image_gen] Stability AI failed: {exc}")

    if FAL_KEY:
        try:
            return _generate_via_fal(prompt, seed, output_path)
        except Exception as exc:
            print(f"[image_gen] Fal.ai failed: {exc}")

    if HF_API_TOKEN:
        try:
            return _generate_via_hf(prompt, seed, output_path)
        except Exception as exc:
            print(f"[image_gen] HuggingFace failed: {exc}")

    if TOGETHER_API_KEY:
        try:
            return _generate_via_together(prompt, seed, output_path)
        except Exception as exc:
            print(f"[image_gen] Together AI failed: {exc}")

    try:
        print(f"[image_gen] Trying Pollinations (free, no key)...")
        return _generate_via_pollinations(prompt, seed, output_path)
    except Exception as exc:
        print(f"[image_gen] Pollinations failed: {exc}")

    try:
        print(f"[image_gen] Trying StableHorde (free, slow)...")
        return _generate_via_stablehorde(prompt, seed, output_path)
    except Exception as exc:
        print(f"[image_gen] StableHorde failed: {exc}")

    if os.getenv("USE_LOCAL_SD", "false").lower() == "true":
        return _generate_local(prompt, negative_prompt, seed, output_path)

    raise RuntimeError("All image APIs exhausted. StableHorde is free but may be slow — check your internet connection.")


def _create_placeholder(path: Path) -> None:
    from PIL import ImageDraw
    img = Image.new("RGB", (512, 512), color=(20, 20, 20))
    ImageDraw.Draw(img).text((20, 240), "Image generation unavailable", fill=(180, 180, 180))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(path))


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
