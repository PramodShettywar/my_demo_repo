"""FastAPI application: REST API under /api/v1 and, when built, the React dashboard at /."""

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..agent.assistant import InvestigationAgent
from ..config import Settings, get_settings
from ..service import ArtifactsMissing, ChronologyError, FraudService
from ..storage.db import iso
from .schemas import AskRequest, BatchRequest, PredictionRequest, ReportRequest, ReviewIn

log = logging.getLogger("fraudshield")
Risk = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
Pattern = Literal["mule_activity", "account_takeover", "card_testing", "card_fraud", "upi_scam", "unusual_behaviour"]
Status = Literal["UNREVIEWED", "IN_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE"]


def service(request: Request) -> FraudService:
    """The loaded service, or 503 while the platform has not been built."""
    if request.app.state.service is None:
        raise HTTPException(503, request.app.state.problem)
    return request.app.state.service


Svc = Annotated[FraudService, Depends(service)]


def create_app(cfg: Settings | None = None, llm_client=None) -> FastAPI:
    """Application factory; tests inject settings and a fake LLM client."""
    cfg = cfg or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = app.state.agent = app.state.problem = None
        try:
            app.state.service = FraudService(cfg)
            app.state.agent = InvestigationAgent(app.state.service, cfg, llm_client)
        except ArtifactsMissing as e:
            app.state.problem = str(e)
            log.error("%s", e)
        yield

    app = FastAPI(title="FraudShield API", version=__version__, lifespan=lifespan, docs_url="/api/docs",
                  openapi_url="/api/openapi.json", redoc_url=None,
                  description="Fraud scoring, explanation and investigation. Scores are predictions, not confirmed fraud.")

    @app.exception_handler(ChronologyError)
    async def _chronology(_: Request, e: ChronologyError):
        return JSONResponse({"detail": str(e)}, 409)

    # ---------------------------------------------------------------- platform
    @app.get("/api/v1/health", tags=["platform"])
    def health(request: Request):
        """Liveness, readiness and versions."""
        s = request.app.state.service
        return {"status": "ready" if s else "not_built", "detail": request.app.state.problem, "version": __version__,
                "model_version": s.model.version if s else None, "alert_threshold": s.model.threshold if s else None,
                "agent_mode": request.app.state.agent.mode if s else None, "clock": iso(s.now()) if s else None}

    # --------------------------------------------------------------- analytics
    @app.get("/api/v1/overview", tags=["analytics"])
    def overview(s: Svc):
        """Headline counts for the monitored window."""
        return s.store.overview()

    @app.get("/api/v1/trends", tags=["analytics"])
    def trends(s: Svc):
        """Daily, hourly, channel, pattern and score-distribution aggregates."""
        return s.store.trends()

    @app.get("/api/v1/models", tags=["analytics"])
    def models(s: Svc):
        """Evaluation reports for every dataset that has been run."""
        return s.metrics()

    # ------------------------------------------------------------ transactions
    @app.get("/api/v1/transactions", tags=["transactions"])
    def transactions(
        s: Svc, risk: Annotated[list[Risk] | None, Query()] = None, channel: Literal["UPI", "CARD"] | None = None,
        pattern: Pattern | None = None, status: Status | None = None,
        q: Annotated[str | None, Query(max_length=40, description="Exact transaction, account or device ID")] = None,
        min_amount: Annotated[float | None, Query(ge=0)] = None, max_amount: Annotated[float | None, Query(ge=0)] = None,
        start: datetime | None = None, end: datetime | None = None, alerts_only: bool = False,
        sort: Literal["timestamp", "probability", "amount"] = "timestamp", order: Literal["asc", "desc"] = "desc",
        limit: Annotated[int, Query(ge=1, le=200)] = 50, offset: Annotated[int, Query(ge=0)] = 0,
    ):
        """Filter, sort and page through scored transactions."""
        rows, total = s.store.search(
            risk=risk or (), channel=channel, pattern=pattern, status=status, q=q, min_amount=min_amount, max_amount=max_amount,
            start=iso(start) if start else None, end=iso(end) if end else None, alerts_only=alerts_only, sort=sort,
            descending=order == "desc", limit=limit, offset=offset)
        return {"items": rows, "total": total, "limit": limit, "offset": offset}

    @app.get("/api/v1/transactions/{txn_id}", tags=["transactions"])
    def transaction(s: Svc, txn_id: str):
        """One transaction with probability, SHAP drivers, patterns and recommendation."""
        if (d := s.detail(txn_id.upper())) is None:
            raise HTTPException(404, "transaction not found")
        return d

    @app.get("/api/v1/transactions/{txn_id}/related", tags=["transactions"])
    def related(s: Svc, txn_id: str, hours: Annotated[int, Query(ge=1, le=720)] = 72):
        """Transactions linked by customer, payee, device or money flow."""
        if (t := s.store.get(txn_id.upper())) is None:
            raise HTTPException(404, "transaction not found")
        return {"items": s.store.related(t, hours), "hours": hours}

    @app.post("/api/v1/transactions/{txn_id}/reviews", tags=["transactions"], status_code=201)
    def review(s: Svc, txn_id: str, body: ReviewIn):
        """Record an analyst decision. This, not the model, is what confirms fraud."""
        if s.store.get(txn_id.upper()) is None:
            raise HTTPException(404, "transaction not found")
        return s.store.add_review(txn_id.upper(), body.status, body.note, body.analyst)

    @app.get("/api/v1/accounts/top", tags=["transactions"])
    def top_accounts(s: Svc, role: Literal["payer", "payee"] = "payee", limit: Annotated[int, Query(ge=1, le=50)] = 10):
        """Accounts with the most alerts."""
        return s.store.top_accounts(role, limit)

    @app.get("/api/v1/accounts/{account_id}", tags=["transactions"])
    def account(s: Svc, account_id: str):
        """Activity of one account as payer and payee."""
        if (a := s.store.account_summary(account_id.upper())) is None:
            raise HTTPException(404, "account not found")
        return a

    # -------------------------------------------------------------- prediction
    @app.post("/api/v1/predictions", tags=["prediction"])
    def predict(s: Svc, body: PredictionRequest):
        """Score a new transaction against the customer's live behavioural history."""
        return s.score(body.transaction.model_dump(), body.commit)

    @app.post("/api/v1/predictions/batch", tags=["prediction"])
    def predict_batch(s: Svc, body: BatchRequest):
        """What-if scoring of up to 200 transactions; none of them sees the others."""
        return {"items": [s.score(t.model_dump(), False) for t in body.transactions]}

    # ------------------------------------------------------------------- agent
    @app.post("/api/v1/agent/ask", tags=["agent"])
    def ask(request: Request, s: Svc, body: AskRequest):
        """Ask the investigation assistant. The response includes its evidence and a grounding check."""
        return request.app.state.agent.ask(body.question, body.txn_id, [t.model_dump() for t in body.history])

    @app.post("/api/v1/agent/report", tags=["agent"])
    def report(request: Request, s: Svc, body: ReportRequest):
        """Generate a Markdown investigation report."""
        if s.store.get(body.txn_id.upper()) is None:
            raise HTTPException(404, "transaction not found")
        return request.app.state.agent.report(body.txn_id.upper())

    # --------------------------------------------------------------- dashboard
    if (cfg.frontend_dist / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=cfg.frontend_dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            """Serve the single-page app for every client-side route."""
            if path.startswith("api/"):
                raise HTTPException(404, "not found")
            return FileResponse(cfg.frontend_dist / "index.html")

    return app


app = create_app()
