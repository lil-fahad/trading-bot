"""The experiment, fixed before any result was seen. Changing it needs a new run id.

v1 never produced a result. It assumed a chain for every session, but the
archive holds Mondays, Wednesdays, and Fridays for most of its history, so v2
trades on the archive's own observation days instead.

v2 produced results that were wrong: 36% of exits had no quote and were valued
at intrinsic, usually zero, with weeks of life left. v3 changes only how such
exits are measured. Rules, models, periods, and limits are the same, but the
2026 periods had been seen once by then, so they are no longer untouched.
"""

from __future__ import annotations

from datetime import date

RUN_ID = "options-replay-v3"

# Decide on one observation day, buy on the next, and sell on the first one at
# least HOLD_SESSIONS later. The next purchase is on that same day.
HOLD_SESSIONS = 5
MAX_ENTRY_DELAY = 3  # sessions between decision and purchase
MAX_HOLD = 8  # a longer gap in the archive means no trade

# Contract eligibility at the decision close.
TARGET_DELTA, DELTA_RANGE = 0.40, (0.25, 0.60)
TARGET_DAYS, DAYS_RANGE = 30, (14, 45)
MIN_MID, MAX_SPREAD = 0.50, 0.10  # spread as a share of the midpoint
MAX_FILL_SPREAD = 0.25  # a wider market at the fill session means no trade
FEE = 0.65  # per contract, each side
MULTIPLIER = 100

# Decisions belong to the period that contains their exit. Labels crossing a boundary are dropped.
TRAIN_END = date(2024, 12, 31)
VALIDATION_END = date(2025, 12, 31)
TEST_END = date(2026, 11, 30)  # December 2026 is the final untouched period

TOP_PICKS = 20  # contracts per cohort in the model comparison
BIG_WIN = 1.0  # +100% after costs, for the probability model
OPPORTUNITY_LEVELS = (0.5, 1.0, 2.0, 5.0, 10.0)

PORTFOLIO_CASH = 500.0
PORTFOLIO_RISK = 0.20  # most of the equity one contract line may cost
PORTFOLIO_POSITIONS = 4
SEED = 20261228
