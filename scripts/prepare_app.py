"""Unpack the checksummed bot source and lay the maintained modules over it."""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("pretrained_forecast", "options_desk", "forecast_alerts", "runtime_guard")


def prepare(target: Path) -> Path:
    # The Dockerfile holds the reviewed checksum; there is one place to update.
    expected = re.search(r"sha256\(raw\)\.hexdigest\(\) == '([0-9a-f]{64})'", (ROOT / "Dockerfile").read_text(encoding="utf-8"))
    if expected is None:
        raise SystemExit("The archive checksum is missing from the Dockerfile.")
    parts = sorted(ROOT.glob("source.part.*"))
    raw = base64.b64decode("".join(part.read_text().strip() for part in parts), validate=True)
    if hashlib.sha256(raw).hexdigest() != expected.group(1):
        raise SystemExit("The source archive does not match its checksum.")
    target = Path(target)
    if target.exists():
        if not (target / "telegram_bridge").is_dir():
            raise SystemExit(f"{target} exists and is not a prepared app; refusing to replace it.")
        shutil.rmtree(target)
    target.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "source.tar.gz"
        archive.write_bytes(raw)
        with tarfile.open(archive, "r:gz") as handle:
            handle.extractall(target, filter="data")
    ignore = shutil.ignore_patterns("__pycache__")
    for name in PACKAGES:
        shutil.copytree(ROOT / name, target / name, dirs_exist_ok=True, ignore=ignore)
    shutil.copytree(ROOT / "bridge_overlay", target / "telegram_bridge", dirs_exist_ok=True, ignore=ignore)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=ROOT / ".app")
    print(prepare(parser.parse_args().target))
