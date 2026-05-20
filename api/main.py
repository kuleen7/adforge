from __future__ import annotations

import asyncio
import io
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api import jobs as job_db
from api.models import (
    BulkUploadResponse,
    JobStatus,
    JobStatusResponse,
    RunJobRequest,
)

OUTPUTS_DIR = Path(__file__).parent.parent / "outputs"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await job_db.init_db()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="AI Creative Pipeline API",
    description="Multi-agent pipeline: product URL → 5 images + 2 videos",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if OUTPUTS_DIR.exists():
    app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


async def _run_pipeline_task(job_id: str, url: str) -> None:
    from pipelines.pipeline import run_pipeline

    await job_db.update_job(job_id, status=JobStatus.PROCESSING, progress_step="starting")
    try:
        final_state = await run_pipeline(job_id=job_id, url=url)

        if final_state.error:
            await job_db.update_job(
                job_id,
                status=JobStatus.FAILED,
                error=final_state.error,
                progress_step="failed",
            )
            return

        output_paths = {
            "images": final_state.image_paths,
            "videos": final_state.video_paths,
        }
        critic_scores = [s.model_dump() for s in final_state.critic_scores]

        await job_db.update_job(
            job_id,
            status=JobStatus.DONE,
            progress_step="completed",
            output_paths=output_paths,
            critic_scores=critic_scores,
        )
    except Exception as exc:
        await job_db.update_job(
            job_id,
            status=JobStatus.FAILED,
            error=str(exc),
            progress_step="failed",
        )


@app.post("/api/jobs", response_model=dict[str, str], status_code=202)
async def create_job(request: RunJobRequest, background_tasks: BackgroundTasks):
    job_id = await job_db.create_job(url=request.url)
    background_tasks.add_task(_run_pipeline_task, job_id, request.url)
    return {"job_id": job_id, "status": JobStatus.PENDING, "message": "Job queued"}


@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    job = await job_db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(
        job_id=job["job_id"],
        status=job["status"],
        progress_step=job.get("progress_step", ""),
        output_paths=job["output_paths"],
        critic_scores=job["critic_scores"],
        error=job.get("error"),
    )


@app.get("/api/jobs", response_model=list[dict[str, Any]])
async def list_all_jobs(limit: int = 50, offset: int = 0):
    return await job_db.list_jobs(limit=limit, offset=offset)


@app.post("/api/bulk", response_model=BulkUploadResponse, status_code=202)
async def bulk_upload(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted")

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")

    if "url" not in df.columns:
        raise HTTPException(status_code=400, detail="CSV must have a 'url' column")

    urls = df["url"].dropna().str.strip().tolist()
    if not urls:
        raise HTTPException(status_code=400, detail="No URLs found in CSV")

    batch_id = str(uuid.uuid4())
    job_ids: list[str] = []

    for url in urls:
        job_id = await job_db.create_job(url=url)
        job_ids.append(job_id)
        background_tasks.add_task(_run_pipeline_task, job_id, url)

    return BulkUploadResponse(
        batch_id=batch_id,
        total=len(urls),
        job_ids=job_ids,
        message=f"Queued {len(urls)} jobs",
    )


@app.get("/api/bulk/{batch_id}/status")
async def bulk_status(job_ids: str):
    ids = [j.strip() for j in job_ids.split(",") if j.strip()]
    results = []
    for jid in ids:
        job = await job_db.get_job(jid)
        if job:
            results.append({"job_id": jid, "status": job["status"]})
    return results


@app.get("/api/outputs/{job_id}/{filename}")
async def download_asset(job_id: str, filename: str):
    path = OUTPUTS_DIR / job_id / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(path))


@app.get("/health")
async def health():
    return {"status": "ok"}
