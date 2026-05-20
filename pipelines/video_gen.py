from __future__ import annotations

import asyncio
import os
from pathlib import Path

import numpy as np
from PIL import Image

from api.models import PipelineState

OUTPUTS_DIR = Path(__file__).parent.parent / "outputs"

COGVIDEO_MODEL_ID = os.getenv("COGVIDEO_MODEL_ID", "THUDM/CogVideoX-2b")
VIDEO_FPS = int(os.getenv("VIDEO_FPS", "8"))
VIDEO_FRAMES = int(os.getenv("VIDEO_FRAMES", "49"))
VIDEO_WIDTH = int(os.getenv("VIDEO_WIDTH", "720"))
VIDEO_HEIGHT = int(os.getenv("VIDEO_HEIGHT", "480"))
VIDEO_STEPS = int(os.getenv("VIDEO_STEPS", "50"))
VIDEO_GUIDANCE = float(os.getenv("VIDEO_GUIDANCE", "6.0"))


def _load_cogvideo_pipeline():
    from diffusers import CogVideoXPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print(f"[video_gen] Loading CogVideoX on {device}")
    pipe = CogVideoXPipeline.from_pretrained(COGVIDEO_MODEL_ID, torch_dtype=dtype)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    return pipe


def _generate_video_cogvideo(prompt: str, seed: int, output_path: Path) -> str:
    pipe = _load_cogvideo_pipeline()
    generator = torch.Generator().manual_seed(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result = pipe(
        prompt=prompt,
        num_videos_per_prompt=1,
        num_inference_steps=VIDEO_STEPS,
        num_frames=VIDEO_FRAMES,
        guidance_scale=VIDEO_GUIDANCE,
        generator=generator,
        width=VIDEO_WIDTH,
        height=VIDEO_HEIGHT,
    )

    frames = result.frames[0]

    import imageio
    writer = imageio.get_writer(str(output_path), fps=VIDEO_FPS, codec="libx264", quality=8)
    for frame in frames:
        writer.append_data(np.array(frame))
    writer.close()
    return str(output_path)


def _generate_slideshow_fallback(
    prompt: str,
    image_paths: list[str],
    output_path: Path,
    duration_per_image: float = 1.5,
) -> str:
    import imageio
    import cv2

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps = 24
    frames_per_image = int(fps * duration_per_image)
    w, h = VIDEO_WIDTH, VIDEO_HEIGHT

    writer = imageio.get_writer(str(output_path), fps=fps, codec="libx264", quality=8)

    src_images = image_paths[:4] if image_paths else []
    if not src_images:
        for _ in range(fps * 3):
            blank = np.zeros((h, w, 3), dtype=np.uint8)
            writer.append_data(blank)
        writer.close()
        return str(output_path)

    for img_path in src_images:
        try:
            img = Image.open(img_path).convert("RGB").resize((w, h), Image.LANCZOS)
            arr = np.array(img)
        except Exception:
            arr = np.zeros((h, w, 3), dtype=np.uint8)

        for f in range(frames_per_image):
            t = f / frames_per_image
            scale = 1.0 + 0.05 * t
            new_w = int(w / scale)
            new_h = int(h / scale)
            x_off = (w - new_w) // 2
            y_off = (h - new_h) // 2
            cropped = arr[y_off: y_off + new_h, x_off: x_off + new_w]
            frame = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
            writer.append_data(frame)

    writer.close()
    return str(output_path)


def _generate_video_single(
    prompt: str,
    seed: int,
    output_path: Path,
    image_paths: list[str],
) -> str:
    use_cogvideo = os.getenv("USE_COGVIDEO", "false").lower() == "true"
    if use_cogvideo:
        try:
            return _generate_video_cogvideo(prompt, seed, output_path)
        except Exception as exc:
            print(f"[video_gen] CogVideoX failed ({exc}), using slideshow fallback")
    return _generate_slideshow_fallback(prompt, image_paths, output_path)


async def run_video_generation(state: PipelineState) -> PipelineState:
    if state.error:
        return state

    job_dir = OUTPUTS_DIR / state.job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    prompts = state.generation_prompts
    loop = asyncio.get_event_loop()

    tasks = []
    for i, prompt in enumerate(prompts.video_prompts[:2]):
        output_path = job_dir / f"video_{i+1:02d}.mp4"
        seed = hash(f"{state.job_id}_video_{i}") % (2**32)
        tasks.append(
            loop.run_in_executor(
                None,
                _generate_video_single,
                prompt,
                seed,
                output_path,
                state.image_paths,
            )
        )

    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
        paths = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"[video_gen] Video {i+1} failed: {result}")
                fallback_path = job_dir / f"video_{i+1:02d}_fallback.mp4"
                _generate_slideshow_fallback("", state.image_paths, fallback_path)
                paths.append(str(fallback_path))
            else:
                paths.append(result)
        state.video_paths = paths
    except Exception as exc:
        state.error = f"Video generation pipeline failed: {exc}"

    return state
