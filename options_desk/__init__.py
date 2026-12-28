"""Paper options desk: pricing with trading costs, risk management, and backtests.

Standard library only, so the Telegram worker can import it. Nothing here
contacts a broker, submits an order, or fetches market data.
"""

from .manager import DeskLimits, DeskState, entry_block, exit_reason, size_contracts
from .pricing import ExecutionModel, Greeks, black_scholes, strike_for_delta

__all__ = [
    "DeskLimits",
    "DeskState",
    "ExecutionModel",
    "Greeks",
    "black_scholes",
    "entry_block",
    "exit_reason",
    "size_contracts",
    "strike_for_delta",
]
