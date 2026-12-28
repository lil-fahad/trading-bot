"""Local launcher behind the Windows .cmd files. Also works on Linux and macOS."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP, DATA, REPORTS = ROOT / ".app", ROOT / ".data", ROOT / "reports"
ARCHIVE = DATA / "archive"
STOP_FILE = DATA / "stop"


def read_env(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and not name.startswith("#"):
            values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def run(command: list[str], **options) -> int:
    return subprocess.run(command, **{"cwd": ROOT, **options}).returncode


def setup(_args) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    from prepare_app import prepare

    prepare(APP)
    DATA.mkdir(exist_ok=True)
    if not (ROOT / ".env").exists():
        shutil.copy(ROOT / ".env.example", ROOT / ".env")
        print("Created .env. Open it and fill in TELEGRAM_BOT_TOKEN and TELEGRAM_OWNER_CHAT_ID.")
    print("Setup finished. Run TEST.cmd next.")
    return 0


def start(_args) -> int:
    if not APP.is_dir() or not (ROOT / ".env").is_file():
        print("Run SETUP-WINDOWS.cmd first.", file=sys.stderr)
        return 2
    DATA.mkdir(exist_ok=True)
    STOP_FILE.unlink(missing_ok=True)
    env = {**os.environ, **{k: v for k, v in read_env(ROOT / ".env").items() if v},
           "BRIDGE_CONFIG": str(DATA / "config.json"), "PYTHONPATH": str(APP), "PYTHONUTF8": "1"}
    worker = subprocess.Popen([sys.executable, "-m", "runtime_guard.supervisor"], cwd=APP, env=env)
    print("Paper bot is running. Use STOP.cmd or Ctrl+C to stop it.", flush=True)
    try:
        while True:
            try:
                return worker.wait(timeout=2)
            except subprocess.TimeoutExpired:
                if STOP_FILE.exists():
                    print("Stop requested.")
                    return 0
    except KeyboardInterrupt:
        return 0
    finally:
        STOP_FILE.unlink(missing_ok=True)
        _end_tree(worker)


def _end_tree(process: subprocess.Popen) -> None:
    """End the supervisor and the worker it started, and nothing else."""

    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    else:
        process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()


def stop(_args) -> int:
    DATA.mkdir(exist_ok=True)
    STOP_FILE.write_text("stop\n")
    print("Stop requested. The bot window closes within a few seconds.")
    return 0


def _dolt() -> str:
    found = shutil.which("dolt")
    if found:
        return found
    if platform.system() != "Windows":
        raise SystemExit("Install Dolt first: https://github.com/dolthub/dolt/releases")
    folder = DATA / "tools"
    program = folder / "dolt-windows-amd64" / "bin" / "dolt.exe"
    if not program.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        package = folder / "dolt.zip"
        print("Downloading Dolt, the database tool that reads the archive...")
        urllib.request.urlretrieve("https://github.com/dolthub/dolt/releases/latest/download/dolt-windows-amd64.zip", package)
        with zipfile.ZipFile(package) as handle:
            handle.extractall(folder)
        package.unlink()
    return str(program)


def replay(_args) -> int:
    program = _dolt()
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ARCHIVE).free < 15 * 1024**3:
        print("The replay needs about 15 GB of free disk space.", file=sys.stderr)
        return 2
    for name in ("stocks", "options"):
        if not (ARCHIVE / name / ".dolt").is_dir():
            print(f"Downloading the {name} archive. This can take a while...", flush=True)
            if run([program, "clone", "--depth", "1", f"post-no-preference/{name}"], cwd=ARCHIVE):
                return 1
    env = {**os.environ, "PATH": str(Path(program).parent) + os.pathsep + os.environ.get("PATH", "")}
    return run([sys.executable, "-m", "market_replay", "--options", str(ARCHIVE / "options"), "--stocks", str(ARCHIVE / "stocks"),
                "--work", str(DATA / "work"), "--output", str(REPORTS / "replay")], env=env)


def backtest(args) -> int:
    prices = [str(path) for path in sorted((ROOT / "data").glob("*.csv"))]
    if not prices:
        print("Put daily price files (date,close,symbol) in the data folder first.", file=sys.stderr)
        return 2
    return run([sys.executable, "-m", "strategy_lab", "validate", "--prices", *prices, "--output", str(REPORTS / "strategies"), *args.rest])


def train(args) -> int:
    return run([sys.executable, "-m", "research_models.train", *args.rest])


def report(_args) -> int:
    found = sorted(REPORTS.rglob("*.md")) or [ROOT / "docs" / "evidence" / "options-replay-v1.md"]
    for path in found:
        if path.is_file():
            print(f"\n===== {path.relative_to(ROOT)} =====\n{path.read_text(encoding='utf-8')}")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    actions = {"setup": setup, "start": start, "stop": stop, "replay": replay, "backtest": backtest, "train": train, "report": report}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    args, args.rest = parser.parse_known_args()
    return actions[args.action](args)


if __name__ == "__main__":
    raise SystemExit(main())
