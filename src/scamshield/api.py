"""REST API. Interactive docs are served at /docs."""

import secrets
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .checker import Checker
from .config import Settings, get_settings, setup_logging
from .ratelimit import RateLimiter
from .scoring import Verdict
from .storage import Storage

MAX_BODY_BYTES = 100_000


class CheckRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=20_000,
        examples=[
            "Dear customer your SBI account will be blocked today. Update KYC: http://sbi-kyc-update.xyz"
        ],
    )


class CheckResponse(BaseModel):
    check_id: str
    verdict: Verdict
    score: float = Field(ge=0, le=1, description="Risk score. It is not a calibrated probability.")
    reasons: list[str]
    signals: list[str] = Field(description="Stable rule names, for programmatic use.")
    model_version: str


class FeedbackRequest(BaseModel):
    check_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    correct: bool


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging()
        app.state.checker = Checker(settings)
        app.state.storage = Storage(settings.db_path, settings.hash_key())
        app.state.limiter = RateLimiter(settings.rate_limit, settings.rate_window_seconds)
        yield

    app = FastAPI(title="ScamShield", version=__version__, lifespan=lifespan,
                  description="Explains why a message looks like a scam.")  # fmt: skip

    def guard(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> None:
        if settings.api_key and settings.api_key.get_secret_value():
            expected = settings.api_key.get_secret_value()
            if not secrets.compare_digest((x_api_key or "").encode(), expected.encode()):
                raise HTTPException(401, "Missing or wrong X-API-Key")
        client = request.client.host if request.client else "unknown"
        if not request.app.state.limiter.allow(client):
            raise HTTPException(
                429, "Too many requests", {"Retry-After": str(settings.rate_window_seconds)}
            )

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        length = request.headers.get("content-length", "0")
        if not length.isdigit() or int(length) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "Request body too large"}, 413)
        return await call_next(request)

    @app.get("/health", tags=["ops"])
    def health(request: Request) -> dict:
        return {"status": "ok", "model": request.app.state.checker.model.version}

    @app.post("/v1/check", dependencies=[Depends(guard)], tags=["check"])
    async def check(body: CheckRequest, request: Request) -> CheckResponse:
        """Check one message. The text itself is never stored, only a keyed hash of it."""
        if len(body.text) > settings.max_chars:
            raise HTTPException(413, f"Message is longer than {settings.max_chars} characters")
        if not body.text.strip():
            raise HTTPException(422, "Message is empty")
        result = await request.app.state.checker.check_async(body.text)
        check_id = request.app.state.storage.record(body.text, result, channel="api")
        return CheckResponse(
            check_id=check_id,
            verdict=result.verdict,
            score=round(result.score, 3),
            reasons=list(result.reasons),
            signals=[h.rule for h in result.hits],
            model_version=result.model_version,
        )

    @app.post("/v1/feedback", dependencies=[Depends(guard)], status_code=204, tags=["check"])
    def feedback(body: FeedbackRequest, request: Request) -> None:
        if not request.app.state.storage.feedback(body.check_id, body.correct):
            raise HTTPException(404, "Unknown check_id")

    @app.get("/v1/stats", tags=["ops"])
    def stats(request: Request) -> dict:
        """Totals only. No per-user or per-message data."""
        return request.app.state.storage.stats()

    @app.get("/metrics", response_class=HTMLResponse, tags=["ops"])
    def metrics_page(request: Request) -> str:
        return render_metrics(request.app.state.storage.stats())

    return app


def render_metrics(s: dict) -> str:
    acc = s["user_reported_accuracy"]
    acc_text = "No ratings yet" if acc is None else f"{acc:.0%} of {s['feedback_count']} ratings"
    total = max(sum(s["verdicts"].values()), 1)
    names = {"SAFE": "No scam signs", "SUSPICIOUS": "Suspicious", "LIKELY_SCAM": "Likely scam"}
    bars = "".join(
        f"<tr><th>{names[k]}</th><td><meter max='{total}' value='{n}'></meter></td><td>{n}</td></tr>"
        for k, n in s["verdicts"].items()
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ScamShield metrics</title>
<style>:root{{color-scheme:light dark}}body{{font:16px/1.5 system-ui;max-width:40rem;margin:2rem auto;
padding:0 1rem}}dt{{opacity:.7}}dd{{margin:0 0 1rem;font-size:1.5rem;font-weight:600}}
th{{text-align:left;font-weight:400;padding-right:1rem}}meter{{width:12rem}}</style>
<h1>ScamShield metrics</h1><dl><dt>Messages checked</dt><dd>{s["messages_checked"]}</dd>
<dt>Unique Telegram users</dt><dd>{s["unique_telegram_users"]}</dd>
<dt>User-reported accuracy</dt><dd>{acc_text}</dd></dl><h2>Verdicts</h2><table>{bars}</table>
<p>Ratings are voluntary, so this accuracy is not a measured error rate.</p></html>"""
