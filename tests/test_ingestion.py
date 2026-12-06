"""Schema validation, quarantine of bad rows, typed errors, input-order invariance (I7)."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from illiquid_pricer.domain.errors import DataValidationError
from illiquid_pricer.io.loader import load_frames
from illiquid_pricer.io.schemas import Instrument


def test_bad_rows_are_quarantined_not_used(small_market):
    m = small_market
    t = m.trades.copy()
    bad = pd.DataFrame(
        [
            {**t.iloc[0].to_dict(), "trade_id": 10**9, "isin": "NOPE"},  # unknown ISIN
            {**t.iloc[1].to_dict(), "trade_id": 10**9 + 1, "clean_price": -5.0},  # non-positive price
            {**t.iloc[2].to_dict(), "trade_id": 10**9 + 2, "clean_price": 1e-3},  # implausible spread
            {**t.iloc[3].to_dict(), "trade_id": 10**9 + 3, "date": "2099-01-01"},  # outside curve range
        ]
    )
    dup = t.iloc[[5]]  # duplicate trade_id
    base = load_frames(m.instruments, t, m.curve)
    md = load_frames(m.instruments, pd.concat([t, bad, dup]), m.curve)
    q, q0 = md.quarantine, base.quarantine
    for key in ("trades_unknown_isin", "trades_nonpositive_fields", "trades_implausible_spread", "trades_out_of_range"):
        assert q[key] == q0[key] + 1, key
    assert np.array_equal(md.trades.trade_id, base.trades.trade_id)  # nothing bad leaked in


def test_missing_columns_raise_typed_error(small_market):
    with pytest.raises(DataValidationError):
        load_frames(small_market.instruments, small_market.trades.drop(columns=["clean_price"]), small_market.curve)


@pytest.mark.parametrize(
    "patch",
    [
        {"rating": "ZZZ"},
        {"coupon": -0.1},
        {"maturity": "2000-01-01"},
        {"frequency": 3},
        {"frequency": 0, "coupon": 0.05},
        {"outstanding_cr": 0},
    ],
)
def test_instrument_schema_rejects_invalid_terms(patch):
    base = {
        "isin": "X1",
        "issuer_id": "I1",
        "sector": "Bank",
        "rating": "AA",
        "coupon": 0.08,
        "frequency": 2,
        "issue_date": "2024-01-01",
        "maturity": "2030-01-01",
        "outstanding_cr": 100.0,
    }
    with pytest.raises(ValidationError):
        Instrument.model_validate({**base, **patch})


def test_row_permutation_does_not_change_loaded_data(small_market):
    """I7: canonical ordering at ingest makes outputs independent of input row order."""
    m = small_market
    a = load_frames(m.instruments, m.trades, m.curve)
    b = load_frames(
        m.instruments.sample(frac=1, random_state=3),
        m.trades.sample(frac=1, random_state=4),
        m.curve.sample(frac=1, random_state=5),
    )
    for f in ("trade_id", "day", "bond", "spread_bps"):
        assert np.array_equal(getattr(a.trades, f), getattr(b.trades, f))
