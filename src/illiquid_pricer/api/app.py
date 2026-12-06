"""FastAPI service: REST endpoints + the compiled React frontend on one port."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..config import Config
from ..domain.conventions import BUCKETS, RATINGS, SECTORS, SENIORITIES
from ..domain.errors import ValuationError
from ..io.schemas import Instrument
from ..service.stress import run_stress
from ..service.valuation import ValuationService


class ValueRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    isin: str | None = None
    instrument: Instrument | None = None
    valuation_date: dt.date | None = None
    notional_cr: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _one(self) -> ValueRequest:
        if (self.isin is None) == (self.instrument is None):
            raise ValueError("provide exactly one of isin or instrument")
        return self


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[ValueRequest] = Field(min_length=1)


class StressRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    widen_bps: float = Field(default=0.0, ge=-200, le=1000)
    sectors: list[str] = Field(default_factory=list)
    crunch: float = Field(default=0.0, ge=0.0, le=0.95)
    stale_days: int = Field(default=0, ge=0, le=120)
    isin: str | None = None


def create_app(svc: ValuationService, cfg: Config, report: dict[str, Any], static_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="Illiquid Asset Valuation & Uncertainty Calibration", version="1.0.0")
    max_batch = int(cfg.api["max_batch"])
    ins = svc.md.instruments
    snapshot = svc.value([svc.resolve(str(i), None, None) for i in ins.isin])
    snap_by_isin = {r["isin"]: r for r in snapshot}

    @app.exception_handler(ValuationError)
    async def _val_err(_: Any, exc: ValuationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"error": exc.code, "detail": exc.message})

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "as_of": str(np.datetime64(svc.as_of_day, "D")),
            "n_instruments": len(ins),
            "n_trades": len(svc.md.trades),
            "drift_active": svc.drift_active,
            "drift_inflation": svc.inflation,
        }

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {
            "ratings": RATINGS,
            "sectors": SECTORS,
            "seniorities": SENIORITIES,
            "buckets": BUCKETS,
            "levels": list(svc.levels),
            "as_of": str(np.datetime64(svc.as_of_day, "D")),
        }

    @app.get("/api/instruments")
    def instruments(q: str = "", bucket: str = "", limit: int = 50, offset: int = 0) -> dict[str, Any]:
        f = ins.frame
        rows = []
        for rec in f.to_dict("records"):
            s = snap_by_isin[rec["isin"]]
            if q and q.lower() not in (rec["isin"] + rec["issuer_id"] + rec["sector"]).lower():
                continue
            if bucket and s["liquidity"]["bucket"] != bucket:
                continue
            rows.append(
                {
                    **{k: (str(v) if isinstance(v, dt.date) else v) for k, v in rec.items()},
                    "bucket": s["liquidity"]["bucket"],
                    "spread_bps": s["point"]["spread_bps"],
                    "clean_price": s["point"]["clean_price"],
                    "confidence": s["confidence_score"],
                    "width90_bps": round(
                        s["intervals"][svc.levels.index(0.9)]["spread_bps"][1]
                        - s["intervals"][svc.levels.index(0.9)]["spread_bps"][0],
                        3,
                    ),
                }
            )
        limit = max(1, min(limit, 1000))
        return {"total": len(rows), "items": rows[offset : offset + limit]}

    @app.get("/api/instruments/{isin}/history")
    def history(isin: str) -> dict[str, Any]:
        try:
            b = int(ins.index_of(np.array([isin]))[0])
        except KeyError as e:
            raise HTTPException(404, "unknown ISIN") from e
        tr = svc.md.trades
        m = tr.bond == b
        cal = svc.md.calendar
        days = cal[-160::4]
        pred = svc.engine.predict(svc.state, np.full(len(days), b), days, days + 1)
        lo, hi = svc.engine.intervals(pred)
        return {
            "trades": [
                {"date": str(np.datetime64(int(d), "D")), "spread_bps": round(float(s), 3)}
                for d, s in zip(tr.day[m], tr.spread_bps[m], strict=True)
            ],
            "band": [
                {
                    "date": str(np.datetime64(int(d), "D")),
                    "mu": round(float(mu), 3),
                    "lo": [round(float(x), 3) for x in lo[i]],
                    "hi": [round(float(x), 3) for x in hi[i]],
                }
                for i, (d, mu) in enumerate(zip(days, pred.mu, strict=True))
            ],
        }

    def _value(items: list[ValueRequest]) -> list[dict[str, Any]]:
        qs = [svc.resolve(it.isin, it.instrument, it.valuation_date) for it in items]
        res = svc.value(qs)
        for it, r in zip(items, res, strict=True):
            r["notional_cr"] = it.notional_cr
        return res

    @app.post("/api/value")
    def value(req: ValueRequest) -> dict[str, Any]:
        return _value([req])[0]

    @app.post("/api/value/batch")
    def value_batch(req: BatchRequest) -> dict[str, Any]:
        if len(req.items) > max_batch:
            raise HTTPException(413, f"batch larger than {max_batch}")
        res = _value(req.items)
        i90 = svc.levels.index(0.9)
        mv, hw = [], []
        for r in res:
            n = r["notional_cr"] or 1.0
            mv.append(n * r["point"]["dirty_price"] / 100)
            iv = r["intervals"][i90]["clean_price"]
            hw.append(n * (iv[1] - iv[0]) / 2 / 100)
        hw_a = np.array(hw)
        return {
            "items": res,
            "portfolio": {
                "market_value_cr": round(float(np.sum(mv)), 6),
                "halfwidth90_independent_cr": round(float(np.sqrt(np.sum(hw_a**2))), 6),
                "halfwidth90_comonotone_cr": round(float(np.sum(hw_a)), 6),
                "note": "independent: uncorrelated errors (lower bound); comonotone: worst-case upper bound",
            },
        }

    @app.get("/api/metrics/calibration")
    def calibration() -> dict[str, Any]:
        return report

    @app.post("/api/evaluation/run")
    def rerun_evaluation() -> dict[str, Any]:
        """Re-run the headless sample + holdout evaluation (does not swap the serving model)."""
        from ..pipeline import run_evaluation

        _, fresh = run_evaluation(cfg)
        return fresh

    @app.post("/api/stress")
    def stress(req: StressRequest) -> dict[str, Any]:
        bad = [s for s in req.sectors if s not in SECTORS]
        if bad:
            raise HTTPException(422, f"unknown sectors {bad}")
        r = run_stress(svc.engine, svc.md, cfg, req.widen_bps, req.sectors, req.crunch, req.stale_days, req.isin)
        out: dict[str, Any] = {"summary": r["summary"]}
        if req.isin:
            q = svc.resolve(req.isin, None, None)
            # a stress view never narrows bands relative to the base recalibration state
            shocked = ValuationService(
                svc.engine, svc.md, r["state"], max(svc.inflation, r["inflation"]), r["drift"], svc.hw90_ref
            )
            out["base"] = svc.value([q])[0]
            out["shocked"] = shocked.value([q])[0]
        return out

    if static_dir and (static_dir / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            return FileResponse(static_dir / "index.html")

    return app
