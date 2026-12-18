from pathlib import Path
import subprocess
import sys


def test_quant_core_and_adapters_import_without_optional_libraries():
    root = Path(__file__).resolve().parents[1]
    script = r"""
import builtins
blocked = {"fastapi", "uvicorn", "torch", "transformers", "chronos", "timesfm",
           "yfinance", "pandas_market_calendars"}
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        raise AssertionError("optional dependency imported eagerly: " + name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
import quant_stack
import quant_stack.adapters
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
