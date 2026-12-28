import base64
import os
import pathlib
import shutil
import sys
import tarfile

ROOT = pathlib.Path(__file__).resolve().parents[1]


def pytest_configure(config):
    source = os.environ.get("AI_TEST_SOURCE")
    if not source:
        dest = pathlib.Path("/tmp/trading-bot-pytest-src")
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        parts = sorted(ROOT.glob("source.part.*"))
        encoded = "".join(path.read_text().strip() for path in parts)
        raw = base64.b64decode(encoded, validate=True)
        archive = dest / "source.tar.gz"
        archive.write_bytes(raw)
        with tarfile.open(archive, "r:gz") as handle:
            handle.extractall(dest, filter="data")
        # The reviewable package in the repository is authoritative. The
        # embedded runtime archive is retained for legacy modules, but must
        # not shadow the package under test.
        shutil.copytree(
            ROOT / "pretrained_forecast",
            dest / "pretrained_forecast",
            dirs_exist_ok=True,
        )
        for path in (ROOT / "bridge_overlay").iterdir():
            if path.is_file():
                shutil.copy(path, dest / "telegram_bridge" / path.name)
        source = str(dest)
    if source not in sys.path:
        sys.path.insert(0, source)
