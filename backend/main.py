from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from regulation_task.config import AppConfig, PipelinePaths
from regulation_task.service import run_embedding_queries, run_ocr_extraction


JobType = Literal["ocr", "query"]
JobStatus = Literal["queued", "running", "completed", "failed"]


@dataclass
class JobState:
    job_id: str
    job_type: JobType
    status: JobStatus = "queued"
    progress: float = 0.0
    message: str = "Queued"
    logs: list[str] = field(default_factory=list)
    error: str | None = None
    started_at: float | None = None
    finished_at: float | None = None


class OCRStartRequest(BaseModel):
    sop_docx: str = "data/SoP/original.docx"
    regulations_dir: str = "data/Regulations"
    artifacts_dir: str = "artifacts"


class QueryStartRequest(BaseModel):
    sop_docx: str = "data/SoP/original.docx"
    artifacts_dir: str = "artifacts"
    top_k: int = Field(default=5, ge=1, le=20)


app = FastAPI(title="Regulation Backend", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_jobs: dict[str, JobState] = {}
_lock = threading.Lock()


def _serialize_job(job: JobState) -> dict:
    return {
        "job_id": job.job_id,
        "job_type": job.job_type,
        "status": job.status,
        "progress": round(job.progress, 2),
        "message": job.message,
        "logs": job.logs[-300:],
        "error": job.error,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
    }


def _update_job(job_id: str, **kwargs) -> None:
    with _lock:
        job = _jobs[job_id]
        for key, value in kwargs.items():
            setattr(job, key, value)


def _append_log(job_id: str, line: str) -> None:
    with _lock:
        _jobs[job_id].logs.append(line)


def _start_job(job_type: JobType, target, *args, **kwargs) -> str:
    job_id = str(uuid.uuid4())
    with _lock:
        _jobs[job_id] = JobState(job_id=job_id, job_type=job_type)

    def _runner():
        _update_job(
            job_id,
            status="running",
            started_at=time.time(),
            message="Started",
            progress=0.0,
        )
        try:
            target(*args, **kwargs)
            _update_job(
                job_id,
                status="completed",
                progress=100.0,
                message="Completed",
                finished_at=time.time(),
            )
        except Exception as exc:  # noqa: BLE001
            _update_job(
                job_id,
                status="failed",
                error=str(exc),
                message="Failed",
                finished_at=time.time(),
            )
            _append_log(job_id, f"[error] {exc}")

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    return job_id


def _create_job(job_type: JobType) -> str:
    job_id = str(uuid.uuid4())
    with _lock:
        _jobs[job_id] = JobState(job_id=job_id, job_type=job_type)
    return job_id


def _launch_runner(job_id: str, target, *args, **kwargs) -> None:
    def _runner():
        _update_job(
            job_id,
            status="running",
            started_at=time.time(),
            message="Started",
            progress=0.0,
        )
        try:
            target(*args, **kwargs)
            _update_job(
                job_id,
                status="completed",
                progress=100.0,
                message="Completed",
                finished_at=time.time(),
            )
        except Exception as exc:  # noqa: BLE001
            _update_job(
                job_id,
                status="failed",
                error=str(exc),
                message="Failed",
                finished_at=time.time(),
            )
            _append_log(job_id, f"[error] {exc}")

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()


def _resolve_paths_for_ocr(req: OCRStartRequest) -> PipelinePaths:
    return PipelinePaths(
        sop_docx=Path(req.sop_docx),
        regulations_dir=Path(req.regulations_dir),
        artifacts_dir=Path(req.artifacts_dir),
    )


def _resolve_paths_for_query(req: QueryStartRequest) -> PipelinePaths:
    return PipelinePaths(
        sop_docx=Path(req.sop_docx),
        regulations_dir=Path("data/Regulations"),
        artifacts_dir=Path(req.artifacts_dir),
    )


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/jobs/ocr/start")
def start_ocr(req: OCRStartRequest):
    config = AppConfig.from_env()
    paths = _resolve_paths_for_ocr(req)
    job_id = _create_job("ocr")

    def _progress(percent: float, message: str):
        _update_job(job_id, progress=percent, message=message)
        _append_log(job_id, message)

    _launch_runner(
        job_id,
        run_ocr_extraction,
        config,
        paths,
        _progress,
    )
    return {"job_id": job_id}


@app.post("/api/jobs/query/start")
def start_query(req: QueryStartRequest):
    config = AppConfig.from_env()
    paths = _resolve_paths_for_query(req)
    job_id = _create_job("query")

    def _progress(percent: float, message: str):
        _update_job(job_id, progress=percent, message=message)
        _append_log(job_id, message)

    def _log(line: str):
        _append_log(job_id, line)

    _launch_runner(
        job_id,
        run_embedding_queries,
        config,
        paths,
        req.top_k,
        _progress,
        _log,
    )
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return _serialize_job(job)


@app.get("/api/jobs")
def list_jobs():
    with _lock:
        jobs = sorted(_jobs.values(), key=lambda item: item.started_at or 0, reverse=True)
        return {"jobs": [_serialize_job(job) for job in jobs]}


@app.get("/api/report")
def get_report(artifacts_dir: str = "artifacts"):
    artifacts_path = Path(artifacts_dir)
    report_path = artifacts_path / "query_results.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="query_results.json not found")

    import json

    data = json.loads(report_path.read_text(encoding="utf-8"))
    findings = []
    for item in data:
        assessment = item.get("assessment") or {}
        evidence = []
        for match in item.get("embedding_matches", []) + item.get("bm25_matches", []):
            evidence.append(
                {
                    "source_chunk_id": match.get("chunk_id"),
                    "document_name": match.get("document_name"),
                    "page_number": match.get("page_number"),
                    "score": match.get("score"),
                    "method": match.get("method"),
                }
            )
        findings.append(
            {
                "statement": item.get("chunk_text", ""),
                "is_breaking_regulation": bool(
                    (assessment or {}).get("will_break_regulation", False)
                ),
                "why": (assessment or {}).get("rationale", ""),
                "evidence": evidence[:10],
            }
        )
    return {"findings": findings}
