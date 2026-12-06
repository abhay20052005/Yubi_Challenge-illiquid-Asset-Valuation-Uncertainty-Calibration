"""Load + validate CSV market data into an immutable, index-based MarketData.

Rows that violate the schema are quarantined (never silently used) and counted.
Rows are canonically sorted, so permuting input order cannot change any output (I7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from ..domain.analytics import build_cashflows, solve_z_spread, to_days
from ..domain.conventions import RATING_TO_ORD, SECTOR_TO_ID, SENIORITY_TO_ID
from ..domain.curve import CurveBook
from ..domain.errors import DataValidationError
from .schemas import Instrument

INSTR_COLS = list(Instrument.model_fields)
TRADE_COLS = ["trade_id", "date", "isin", "clean_price", "size_cr", "bid_ask_bps"]
CURVE_COLS = ["date", "tenor_years", "zero_rate"]
Z_SPREAD_BOUNDS_BPS = (-500.0, 5000.0)


def _freeze(*arrays: np.ndarray) -> None:
    for a in arrays:
        a.setflags(write=False)


@dataclass(frozen=True)
class Instruments:
    isin: np.ndarray
    issuer: np.ndarray  # int codes
    issuer_ids: np.ndarray  # str per code
    sector: np.ndarray
    rating: np.ndarray
    coupon: np.ndarray
    freq: np.ndarray
    issue_day: np.ndarray
    maturity_day: np.ndarray
    outstanding: np.ndarray
    seniority: np.ndarray
    callable_: np.ndarray
    frame: pd.DataFrame

    def __len__(self) -> int:
        return len(self.isin)

    def index_of(self, isins: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self.isin, isins)
        idx = np.clip(idx, 0, len(self.isin) - 1)
        if np.any(self.isin[idx] != isins):
            raise KeyError("unknown ISIN")
        return idx


@dataclass(frozen=True)
class Trades:
    """Sorted by (day, bond, trade_id)."""

    trade_id: np.ndarray
    day: np.ndarray
    bond: np.ndarray
    clean_price: np.ndarray
    size: np.ndarray
    bid_ask: np.ndarray
    spread_bps: np.ndarray  # implied z-spread over the as-of NSS curve

    def __len__(self) -> int:
        return len(self.day)

    def subset(self, mask: np.ndarray) -> Trades:
        return Trades(*(getattr(self, f)[mask] for f in self.__dataclass_fields__))


@dataclass(frozen=True)
class MarketData:
    instruments: Instruments
    trades: Trades
    curves: CurveBook
    calendar: np.ndarray  # sorted business days (int days since epoch)
    quarantine: dict[str, int] = field(default_factory=dict)

    def with_trades(self, trades: Trades) -> MarketData:
        return MarketData(self.instruments, trades, self.curves, self.calendar, self.quarantine)


def build_instruments(df: pd.DataFrame) -> tuple[Instruments, int]:
    rows, bad = [], 0
    for rec in df.to_dict("records"):
        try:
            rows.append(Instrument.model_validate(rec).model_dump())
        except ValidationError:
            bad += 1
    if not rows:
        raise DataValidationError("no valid instruments")
    d = pd.DataFrame(rows).drop_duplicates("isin").sort_values("isin").reset_index(drop=True)
    issuer_ids, issuer_codes = np.unique(d["issuer_id"].to_numpy(str), return_inverse=True)
    ins = Instruments(
        isin=d["isin"].to_numpy(str),
        issuer=issuer_codes.astype(np.int64),
        issuer_ids=issuer_ids,
        sector=d["sector"].map(SECTOR_TO_ID).to_numpy(np.int64),
        rating=d["rating"].map(RATING_TO_ORD).to_numpy(np.int64),
        coupon=d["coupon"].to_numpy(float),
        freq=d["frequency"].to_numpy(np.int64),
        issue_day=to_days(pd.to_datetime(d["issue_date"]).values),
        maturity_day=to_days(pd.to_datetime(d["maturity"]).values),
        outstanding=d["outstanding_cr"].to_numpy(float),
        seniority=d["seniority"].map(SENIORITY_TO_ID).to_numpy(np.int64),
        callable_=d["callable"].to_numpy(bool),
        frame=d,
    )
    _freeze(
        ins.isin,
        ins.issuer,
        ins.sector,
        ins.rating,
        ins.coupon,
        ins.freq,
        ins.issue_day,
        ins.maturity_day,
        ins.outstanding,
        ins.seniority,
        ins.callable_,
    )
    return ins, bad + (len(df) - bad - len(d))


def _require(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = set(cols) - set(df.columns)
    if missing:
        raise DataValidationError(f"{name} missing columns {sorted(missing)}")


def load_frames(instruments: pd.DataFrame, trades: pd.DataFrame, curve: pd.DataFrame) -> MarketData:
    _require(instruments, INSTR_COLS, "instruments")
    _require(trades, TRADE_COLS, "trades")
    _require(curve, CURVE_COLS, "curve")
    q: dict[str, int] = {}
    ins, q["instrument_rows_rejected"] = build_instruments(instruments[INSTR_COLS])

    c = curve.dropna().copy()
    c["day"] = to_days(pd.to_datetime(c["date"]).values)
    c = c.sort_values(["day", "tenor_years"])
    books = CurveBook.from_quotes(c["day"].to_numpy(), c["tenor_years"].to_numpy(float), c["zero_rate"].to_numpy(float))
    calendar = books.days.copy()
    _freeze(calendar)

    t = trades[TRADE_COLS].copy()
    n0 = len(t)
    t = t.dropna()
    t = t.drop_duplicates("trade_id")
    t["day"] = to_days(pd.to_datetime(t["date"], errors="coerce").values)
    known = np.isin(t["isin"].to_numpy(str), ins.isin)
    t = t[known]
    q["trades_unknown_isin"] = int((~known).sum())
    ok = (t["clean_price"] > 0) & (t["size_cr"] > 0) & (t["bid_ask_bps"] > 0)
    q["trades_nonpositive_fields"] = int((~ok).sum())
    t = t[ok]
    bond = ins.index_of(t["isin"].to_numpy(str))
    day = t["day"].to_numpy(np.int64)
    in_range = (day >= calendar[0]) & (day <= calendar[-1]) & (day < ins.maturity_day[bond])
    q["trades_out_of_range"] = int((~in_range).sum())
    t, bond, day = t[in_range], bond[in_range], day[in_range]

    cf = build_cashflows(ins.coupon[bond], ins.freq[bond], ins.maturity_day[bond], day)
    zr = books.zero_rates(day, cf.times)
    spread = solve_z_spread(cf, zr, t["clean_price"].to_numpy(float) + cf.accrued) * 1e4
    sane = (spread > Z_SPREAD_BOUNDS_BPS[0]) & (spread < Z_SPREAD_BOUNDS_BPS[1])
    q["trades_implausible_spread"] = int((~sane).sum())
    order = np.lexsort((t["trade_id"].to_numpy()[sane], bond[sane], day[sane]))
    sel = np.nonzero(sane)[0][order]
    tr = Trades(
        trade_id=t["trade_id"].to_numpy(np.int64)[sel],
        day=day[sel],
        bond=bond[sel],
        clean_price=t["clean_price"].to_numpy(float)[sel],
        size=t["size_cr"].to_numpy(float)[sel],
        bid_ask=t["bid_ask_bps"].to_numpy(float)[sel],
        spread_bps=spread[sel],
    )
    _freeze(*(getattr(tr, f) for f in tr.__dataclass_fields__))
    q["trades_rejected_total"] = n0 - len(tr)
    return MarketData(ins, tr, books, calendar, q)


def load_dir(path: Path) -> MarketData:
    return load_frames(
        pd.read_csv(path / "instruments.csv"),
        pd.read_csv(path / "trades.csv"),
        pd.read_csv(path / "curve.csv"),
    )
