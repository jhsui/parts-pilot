"""FastAPI app: a JSON API plus a small web page.

Run it with:  uvicorn app.main:app --reload
"""
from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import anthropic
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse

from app.assistant import SupportAssistant
from app.config import get_settings, has_api_credentials
from app.data_prep import build_database
from app.logging_setup import setup_logging
from app.schemas import AssistantReply, ChatRequest, TriageOutcome, TriageRequest
from app.tools import FindPartsInput, ToolBox
from app.triage import TicketTriager, TriageError

setup_logging()
log = logging.getLogger("partspilot.api")
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="PartsPilot", version="1.0.0",
              description="AI support assistant for a (fictional) brake parts store.")


@lru_cache(maxsize=1)
def get_toolbox() -> ToolBox:
    settings = get_settings()
    if not settings.db_path.exists():
        log.info("database missing, building it", extra={"db_path": str(settings.db_path)})
        build_database(settings.raw_dir, settings.db_path)
    return ToolBox(settings.db_path, settings.docs_dir)


@lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    # The SDK reads ANTHROPIC_API_KEY from the environment. Never hard-code keys.
    return anthropic.Anthropic()


def require_llm() -> None:
    if not has_api_credentials():
        raise HTTPException(
            status_code=503,
            detail="ANTHROPIC_API_KEY is not set. Add it to .env to use the AI features. "
                   "The /api/parts endpoint works without it.",
        )


def call_llm(fn, *args):
    """Run an LLM-backed function and turn SDK errors into clear HTTP errors."""
    try:
        return fn(*args)
    except anthropic.AuthenticationError:
        raise HTTPException(503, "The Anthropic API key was rejected.")
    except anthropic.RateLimitError:
        raise HTTPException(429, "Rate limited by the Anthropic API. Try again shortly.")
    except anthropic.APIConnectionError:
        raise HTTPException(502, "Could not reach the Anthropic API.")
    except anthropic.APIStatusError as exc:
        log.error("anthropic_error", extra={"status": exc.status_code,
                                            "request_id": getattr(exc, "request_id", None)})
        raise HTTPException(502, f"Anthropic API error ({exc.status_code}).")


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    response = await call_next(request)
    response.headers["x-request-id"] = request_id
    log.info("request", extra={"request_id": request_id, "method": request.method,
                               "path": request.url.path, "status": response.status_code})
    return response


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> Dict[str, Any]:
    get_toolbox()
    return {"status": "ok", "llm_configured": has_api_credentials(),
            "model": get_settings().model}


@app.get("/api/parts")
def parts(
    year: int = Query(..., ge=1980, le=2030),
    make: str = Query(..., min_length=1),
    model: str = Query(..., min_length=1),
    part_type: Optional[str] = Query(None, pattern="^(pads|rotors)$"),
    position: Optional[str] = Query(None, pattern="^(front|rear)$"),
) -> Dict[str, Any]:
    """Direct catalog search, no AI involved. Useful for checking the assistant's answers."""
    args = FindPartsInput(year=year, make=make, model=model, part_type=part_type,
                          position=position)
    return get_toolbox().find_parts(args)


@app.post("/api/chat", response_model=AssistantReply)
def chat(req: ChatRequest) -> AssistantReply:
    require_llm()
    s = get_settings()
    assistant = SupportAssistant(get_client(), get_toolbox(), s.model, s.effort,
                                 s.max_tool_rounds)
    return call_llm(assistant.answer, req.message, req.history)


@app.post("/api/triage", response_model=TriageOutcome)
def triage(req: TriageRequest) -> TriageOutcome:
    require_llm()
    triager = TicketTriager(get_client(), get_settings().model)
    try:
        return call_llm(triager.triage, req.email)
    except TriageError as exc:
        raise HTTPException(502, str(exc))
