from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from analyzer import ROOT, RESULTS_DIR, TEMP_DIR, analyse_audio
from live_emotion import live_engine
from lamp_link import lamp_link


APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
UPLOAD_DIR = TEMP_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("melodymap.server")

INPUT_PREFERENCE = ROOT / "microphone-choice.json"

app = FastAPI(title="MelodyMap", version="0.12.4")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")


@app.on_event("shutdown")
def release_live_devices():
    lamp_link.disable()
    live_engine.shutdown()


def _result_payload(result_id: str) -> dict:
    if not re.fullmatch(r"[0-9A-Za-z._-]+", result_id):
        raise HTTPException(status_code=400, detail="Invalid result id.")
    result_dir = (RESULTS_DIR / result_id).resolve()
    if result_dir.parent != RESULTS_DIR.resolve() or not result_dir.is_dir():
        raise HTTPException(status_code=404, detail="Result not found.")
    try:
        manifest = json.loads((result_dir / "manifest.json").read_text(encoding="utf-8"))
        analysis = json.loads((result_dir / "analysis.json").read_text(encoding="utf-8"))
        notes = json.loads((result_dir / "notes.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Result is incomplete.") from exc
    payload = {"analysis": analysis, "notes": notes, **manifest}
    payload["artifact_urls"] = {
        key: f"/results/{result_id}/{value}" for key, value in payload["artifacts"].items()
    }
    payload["motif_preview_urls"] = [
        {
            **preview,
            "source_url": f"/results/{result_id}/{preview['source']}",
            "melody_url": f"/results/{result_id}/{preview['melody']}",
        }
        for preview in payload.get("motif_previews", [])
    ]
    payload["hook_preview_urls"] = [
        {
            **preview,
            "original_url": f"/results/{result_id}/{preview['original']}",
            "focus_url": f"/results/{result_id}/{preview['focus']}",
            "melody_url": f"/results/{result_id}/{preview['melody']}",
        }
        for preview in payload.get("hook_previews", [])
    ]
    payload["arrangement_preview_urls"] = [
        {
            **preview,
            "urls": {
                key: f"/results/{result_id}/{filename}"
                for key, filename in preview.get("files", {}).items()
            },
        }
        for preview in payload.get("arrangement_previews", [])
    ]
    return payload


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "mode": "cpu", "root": str(ROOT), "version": app.version}


@app.get("/api/live/state")
def live_state() -> dict:
    """Return the current in-memory microphone analysis state."""
    return {**live_engine.snapshot(), "lamp": lamp_link.snapshot()}


@app.post("/api/live/lamp")
def set_lamp(enabled: bool) -> dict:
    if enabled:
        lamp_link.enable()
    else:
        lamp_link.disable()
    return lamp_link.snapshot()


@app.post("/api/live/lamp/reset-desk")
def reset_desk() -> dict:
    try:
        lamp_link.reset_desk()
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"requested": True}


@app.get("/api/live/devices")
def live_devices() -> dict:
    """List microphones only; this never opens a device or captures audio."""
    try:
        preferred = json.loads(INPUT_PREFERENCE.read_text(encoding="utf-8")).get("key", "")
    except (OSError, ValueError, AttributeError):
        preferred = ""
    return {"devices": live_engine.input_devices(), "preferred_key": preferred}


@app.post("/api/live/start")
def start_live_listening(device_index: int | None = None, device_key: str | None = None) -> dict:
    """Start capture only after an explicit action from the desktop interface."""
    if device_key is not None and device_index is not None:
        raise HTTPException(status_code=400, detail="请选择一个输入设备。")
    if device_key is not None and not live_engine.snapshot()["active"]:
        temp = INPUT_PREFERENCE.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            temp.write_text(json.dumps({"key": device_key}), encoding="utf-8")
            temp.replace(INPUT_PREFERENCE)
        except OSError:
            logger.warning("无法保存麦克风偏好", exc_info=True)
    return live_engine.start(device_key or device_index)


@app.post("/api/live/stop")
def stop_live_listening() -> dict:
    return live_engine.stop()


@app.get("/api/results")
def list_results() -> list[dict]:
    results: list[dict] = []
    for result_dir in sorted(RESULTS_DIR.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True):
        if not result_dir.is_dir() or not (result_dir / "manifest.json").is_file():
            continue
        try:
            manifest = json.loads((result_dir / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        results.append(
            {
                "id": result_dir.name,
                "source_name": manifest.get("source_name", result_dir.name),
                "summary": manifest.get("summary", {}),
                "explanation": manifest.get("explanation", {}),
                "modified": result_dir.stat().st_mtime,
            }
        )
    return results[:20]


@app.get("/api/results/{result_id}")
def get_result(result_id: str) -> dict:
    return _result_payload(result_id)


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    separate_vocals: bool = Form(False),
    analysis_mode: str = Form("music"),
) -> dict:
    original = Path(file.filename or "audio.wav").name
    suffix = Path(original).suffix.lower() or ".wav"
    if suffix not in {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}:
        raise HTTPException(status_code=400, detail="Unsupported audio format.")
    if analysis_mode not in {"music", "speech"}:
        raise HTTPException(status_code=400, detail="Unsupported analysis mode.")
    safe_stem = re.sub(r"[^0-9A-Za-z._-]+", "-", Path(original).stem).strip("-") or "audio"
    run_id = f"{safe_stem[:32]}-{uuid.uuid4().hex[:8]}"
    upload_path = UPLOAD_DIR / f"{run_id}{suffix}"
    total = 0
    with upload_path.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            total += len(chunk)
            if total > 100 * 1024 * 1024:
                handle.close()
                upload_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="File is larger than 100 MB.")
            handle.write(chunk)

    logger.info("Analysis started: run_id=%s file=%s bytes=%s", run_id, original, total)
    try:
        # CPU inference must not block FastAPI's event loop; health checks and
        # the browser connection remain responsive while analysis is running.
        payload = await run_in_threadpool(
            lambda: analyse_audio(
                upload_path,
                run_id=run_id,
                include_beats=True,
                source_name=original,
                separate_vocals=separate_vocals,
                analysis_mode=analysis_mode,
            )
        )
    except Exception as exc:
        logger.exception("Analysis failed: run_id=%s file=%s", run_id, original)
        error_record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "file_name": original,
            "file_size": total,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        (LOG_DIR / "last-analysis-error.json").write_text(
            json.dumps(error_record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        upload_path.unlink(missing_ok=True)

    payload = _result_payload(run_id)
    logger.info("Analysis completed: run_id=%s summary=%s", run_id, payload["summary"])
    return payload

