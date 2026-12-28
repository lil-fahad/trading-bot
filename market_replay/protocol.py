"""The experiment, fixed before any result was seen. Changing it needs a new run id."""

from __future__ import annotations

from datetime import date

RUN_ID = "options-replay-v1"

HOLD_SESSIONS = 5  # decide at close t, buy at t+1, sell at t+1+HOLD_SESSIONS
CYCLE = 5  # one decision every CYCLE sessions, so cohorts do not overlap by more than a day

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
