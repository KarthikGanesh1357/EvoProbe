"""EvoProbe API application.

Thin transport over the canonical data layer, family inference, and sampling
recommendation. No scientific quantity is computed here; every response carries
provenance, uncertainty, versions, and warnings.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from evoprobe import __version__
from evoprobe.agent.loop import (
    AgentDone,
    AgentToken,
    AgentToolCall,
    conversation_messages,
    run_agent,
)
from evoprobe.agent.providers import ChatModel, OpenAIChatModel
from evoprobe.agent.sessions import (
    AgentMessage,
    AgentSession,
    AgentSessionNotFound,
    AgentSessionStore,
    AgentToolCallRecord,
)
from evoprobe.agent.settings import AgentSettings
from evoprobe.agent.titles import generate_title
from evoprobe.api.schemas import (
    AgentMessageResponse,
    AgentSessionDetail,
    AgentSessionResponse,
    AgentToolCallResponse,
    AnalysisRequest,
    AnalysisResponse,
    CombinedAnalysisRequest,
    CombinedAnalysisResponse,
    CreateAgentSessionRequest,
    DatasetDetail,
    DatasetSummary,
    HealthResponse,
    MetaResponse,
    SamplingRequest,
    SamplingResponse,
    SendAgentMessageRequest,
)
from evoprobe.api.serializers import (
    analysis_response,
    combined_response,
    dataset_detail,
    dataset_summary,
    sampling_response,
)
from evoprobe.core.provenance import Provenance
from evoprobe.data import DatasetError, DatasetRecord, DatasetStore
from evoprobe.inference.analysis import analyze_dataset, analyze_dataset_combined
from evoprobe.sampling import recommend_sampling

app = FastAPI(title="EvoProbe API", version=__version__)

CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "EVOPROBE_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


def _load(dataset_id: str) -> DatasetRecord:
    try:
        return DatasetStore().get(dataset_id)
    except DatasetError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@dataclass(frozen=True, slots=True)
class AgentRuntime:
    """The chat model and loop bound handed to the agent endpoint."""

    model: ChatModel
    max_steps: int


def get_agent_store() -> AgentSessionStore:
    return AgentSessionStore()


def get_agent_runtime() -> AgentRuntime:
    settings = AgentSettings()
    if not settings.gen_ai_api_key:
        raise HTTPException(status_code=503, detail="GEN_AI_API_KEY is not configured")
    return AgentRuntime(
        model=OpenAIChatModel(
            api_key=settings.gen_ai_api_key,
            model=settings.gen_ai_model,
            base_url=settings.gen_ai_base_url,
        ),
        max_steps=settings.max_tool_steps,
    )


def _tool_call_response(record: AgentToolCallRecord) -> AgentToolCallResponse:
    return AgentToolCallResponse(
        call_id=record.call_id,
        name=record.name,
        arguments=record.arguments,
        result=record.result,
        ok=record.ok,
    )


def _message_response(message: AgentMessage) -> AgentMessageResponse:
    return AgentMessageResponse(
        message_id=message.message_id,
        role=message.role,
        content=message.content,
        tool_calls=[_tool_call_response(record) for record in message.tool_calls],
        created_at=message.created_at,
    )


def _session_response(session: AgentSession) -> AgentSessionResponse:
    return AgentSessionResponse(
        session_id=session.session_id,
        title=session.title,
        created_at=session.created_at,
        updated_at=session.updated_at,
        message_count=len(session.messages),
    )


def _session_detail(session: AgentSession) -> AgentSessionDetail:
    return AgentSessionDetail(
        **_session_response(session).model_dump(),
        messages=[_message_response(message) for message in session.messages],
    )


def _sse(event: str, data: dict[str, object]) -> str:
    return f"data: {json.dumps({'event': event, 'data': data})}\n\n"


StoreDep = Annotated[AgentSessionStore, Depends(get_agent_store)]
RuntimeDep = Annotated[AgentRuntime, Depends(get_agent_runtime)]


def _static_directory() -> Path | None:
    """Return the built frontend directory when one is present."""
    configured = os.environ.get("EVOPROBE_STATIC_DIR")
    candidate = (
        Path(configured)
        if configured
        else Path(__file__).resolve().parents[3] / "static"
    )
    return candidate if (candidate / "index.html").is_file() else None


STATIC_DIR = _static_directory()


def _mount_frontend(application: FastAPI, directory: Path) -> None:
    """Serve a built SPA at the root with a client-side-routing fallback."""
    application.mount(
        "/assets", StaticFiles(directory=directory / "assets"), name="assets"
    )

    @application.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str) -> FileResponse:
        candidate = directory / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(directory / "index.html")


@app.get("/", response_model=None)
def root() -> dict[str, str] | FileResponse:
    """Serve the UI when bundled, otherwise report service discovery."""
    if STATIC_DIR is not None:
        return FileResponse(STATIC_DIR / "index.html")
    return {
        "service": "EvoProbe API",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
        "datasets": "/api/v1/datasets",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@app.get("/api/v1/meta", response_model=MetaResponse)
def meta() -> MetaResponse:
    return MetaResponse(
        version=__version__,
        phase="reformation",
        scientific_ready=False,
        provenance_labels=list(Provenance),
        capabilities=[
            "canonical_dataset_registry",
            "family_model_comparison",
            "identifiability_diagnostics",
            "expected_information_gain",
            "combined_mechanism_posterior",
            "hierarchical_replicates",
        ],
    )


@app.get("/api/v1/datasets", response_model=list[DatasetSummary])
def list_datasets() -> list[DatasetSummary]:
    return [dataset_summary(record) for record in DatasetStore().list().datasets]


@app.get("/api/v1/datasets/{dataset_id}", response_model=DatasetDetail)
def get_dataset(dataset_id: str) -> DatasetDetail:
    return dataset_detail(_load(dataset_id))


@app.post("/api/v1/analyze", response_model=AnalysisResponse)
def analyze(request: AnalysisRequest) -> AnalysisResponse:
    record = _load(request.dataset_id)
    try:
        analysis = analyze_dataset(
            record,
            family_prior=request.family_prior,
            scale=request.scale,
            allele_copy_count=request.allele_copy_count,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return analysis_response(analysis)


@app.post("/api/v1/sampling/recommend", response_model=SamplingResponse)
def recommend_sampling_time(request: SamplingRequest) -> SamplingResponse:
    record = _load(request.dataset_id)
    try:
        analysis = analyze_dataset(record)
        result = recommend_sampling(
            record, analysis.comparison, sample_size=request.sample_size
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return sampling_response(record, result)


@app.post("/api/v1/combined/analyze", response_model=CombinedAnalysisResponse)
def analyze_combined(request: CombinedAnalysisRequest) -> CombinedAnalysisResponse:
    record = _load(request.dataset_id)
    try:
        analysis = analyze_dataset_combined(
            record, allele_copy_count=request.allele_copy_count
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return combined_response(analysis)


@app.post("/api/v1/agent/sessions", response_model=AgentSessionResponse)
def create_agent_session(
    request: CreateAgentSessionRequest,
    store: StoreDep,
) -> AgentSessionResponse:
    return _session_response(store.create_session(request.title))


@app.get("/api/v1/agent/sessions", response_model=list[AgentSessionResponse])
def list_agent_sessions(
    store: StoreDep,
) -> list[AgentSessionResponse]:
    return [
        _session_response(store.get_session(session.session_id))
        for session in store.list_sessions()
    ]


@app.get("/api/v1/agent/sessions/{session_id}", response_model=AgentSessionDetail)
def get_agent_session(
    session_id: str,
    store: StoreDep,
) -> AgentSessionDetail:
    try:
        session = store.get_session(session_id)
    except AgentSessionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _session_detail(session)


@app.delete("/api/v1/agent/sessions/{session_id}", status_code=204)
def delete_agent_session(session_id: str, store: StoreDep) -> None:
    try:
        store.delete_session(session_id)
    except AgentSessionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v1/agent/sessions/{session_id}/messages")
def send_agent_message(
    session_id: str,
    request: SendAgentMessageRequest,
    store: StoreDep,
    runtime: RuntimeDep,
) -> StreamingResponse:
    """Run one agent turn and stream tokens, tool calls, and errors as SSE events."""
    try:
        session = store.get_session(session_id)
    except AgentSessionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    history = [(message.role, message.content) for message in session.messages]
    first_exchange = not any(message.role == "user" for message in session.messages)
    store.append_message(session_id, "user", request.content)
    if first_exchange:
        title = generate_title(runtime.model, request.content)
        if title is not None:
            store.set_title(session_id, title)
    messages = conversation_messages(history, request.content)

    def event_stream() -> Iterator[str]:
        content = ""
        records: list[AgentToolCallRecord] = []
        try:
            for event in run_agent(runtime.model, messages, max_steps=runtime.max_steps):
                if isinstance(event, AgentToken):
                    content += event.text
                    yield _sse("token", {"text": event.text})
                elif isinstance(event, AgentToolCall):
                    record = event.record
                    records.append(record)
                    yield _sse(
                        "tool_call",
                        {
                            "call_id": record.call_id,
                            "name": record.name,
                            "arguments": record.arguments,
                            "ok": record.ok,
                        },
                    )
                elif isinstance(event, AgentDone):
                    records = list(event.tool_calls)
        except Exception as exc:  # noqa: BLE001 - stream errors must reach the client
            message = str(exc)
            if not content:
                content = f"Agent error: {message}"
            yield _sse("error", {"message": message})
        finally:
            store.append_message(session_id, "assistant", content, tuple(records))

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if STATIC_DIR is not None:
    # Registered last so the SPA fallback never shadows API routes.
    _mount_frontend(app, STATIC_DIR)
