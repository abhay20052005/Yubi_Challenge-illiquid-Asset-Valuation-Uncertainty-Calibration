"""Market conventions shared by every module (single source of truth)."""

from __future__ import annotations

RATINGS: tuple[str, ...] = ("AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-")
RATING_TO_ORD: dict[str, int] = {r: i for i, r in enumerate(RATINGS)}
SECTORS: tuple[str, ...] = ("PSU", "Bank", "NBFC", "Infra", "Manufacturing", "Realty", "Telecom", "Power")
SECTOR_TO_ID: dict[str, int] = {s: i for i, s in enumerate(SECTORS)}
SENIORITIES: tuple[str, ...] = ("secured", "unsecured", "subordinated")
SENIORITY_TO_ID: dict[str, int] = {s: i for i, s in enumerate(SENIORITIES)}
FREQUENCIES: tuple[int, ...] = (0, 1, 2, 4, 12)  # 0 = zero coupon

DAYS_PER_YEAR = 365.0  # ACT/365F for curve times
FACE = 100.0
LEVELS: tuple[float, ...] = (0.80, 0.90, 0.95)
BUCKETS: tuple[str, ...] = ("liquid", "semi_liquid", "illiquid", "never_traded")


def rating_group(ordinal: int) -> int:
    """0: AAA..AA-, 1: A+..A-, 2: BBB+..BBB-."""
    return 0 if ordinal <= 3 else (1 if ordinal <= 6 else 2)
