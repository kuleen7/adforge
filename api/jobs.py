from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from api.models import JobStatus

DB_PATH = Path(__file__).parent.parent / "outputs" / "jobs.db"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


async def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id       TEXT PRIMARY KEY,
                url          TEXT NOT NULL,
                status       TEXT NOT NULL DEFAULT 'pending',
                progress_step TEXT NOT NULL DEFAULT '',
                output_paths TEXT NOT NULL DEFAULT '{}',
                critic_scores TEXT NOT NULL DEFAULT '[]',
                error        TEXT,
                created_at   TEXT NOT NULL,
                updated_at   TEXT NOT NULL
            )
            """
        )
        await db.commit()


async def create_job(url: str, job_id: str | None = None) -> str:
    jid = job_id or str(uuid.uuid4())
    now = _now()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO jobs (job_id, url, status, progress_step, output_paths,
                              critic_scores, error, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (jid, url, JobStatus.PENDING, "", "{}", "[]", None, now, now),
        )
        await db.commit()
    return jid


async def update_job(
    job_id: str,
    status: JobStatus | None = None,
    progress_step: str | None = None,
    output_paths: dict[str, list[str]] | None = None,
    critic_scores: list[dict[str, Any]] | None = None,
    error: str | None = None,
) -> None:
    fields: list[str] = ["updated_at = ?"]
    values: list[Any] = [_now()]

    if status is not None:
        fields.append("status = ?")
        values.append(status.value)
    if progress_step is not None:
        fields.append("progress_step = ?")
        values.append(progress_step)
    if output_paths is not None:
        fields.append("output_paths = ?")
        values.append(json.dumps(output_paths))
    if critic_scores is not None:
        fields.append("critic_scores = ?")
        values.append(json.dumps(critic_scores))
    if error is not None:
        fields.append("error = ?")
        values.append(error)

    values.append(job_id)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?",
            values,
        )
        await db.commit()


async def get_job(job_id: str) -> dict[str, Any] | None:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
        ) as cursor:
            row = await cursor.fetchone()
    if row is None:
        return None
    d = dict(row)
    d["output_paths"] = json.loads(d["output_paths"])
    d["critic_scores"] = json.loads(d["critic_scores"])
    return d


async def list_jobs(limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ) as cursor:
            rows = await cursor.fetchall()
    result = []
    for row in rows:
        d = dict(row)
        d["output_paths"] = json.loads(d["output_paths"])
        d["critic_scores"] = json.loads(d["critic_scores"])
        result.append(d)
    return result


async def get_jobs_by_status(status: JobStatus) -> list[dict[str, Any]]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC",
            (status.value,),
        ) as cursor:
            rows = await cursor.fetchall()
    result = []
    for row in rows:
        d = dict(row)
        d["output_paths"] = json.loads(d["output_paths"])
        d["critic_scores"] = json.loads(d["critic_scores"])
        result.append(d)
    return result
