FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BRIDGE_CONFIG=/data/config.json

WORKDIR /app

COPY source.part.* /tmp/source-parts/
RUN python - <<'PY'
import base64, hashlib, pathlib, tarfile
parts = sorted(pathlib.Path('/tmp/source-parts').glob('source.part.*'))
assert [p.name for p in parts] == [f'source.part.{i:02d}' for i in range(15)], [p.name for p in parts]
encoded = ''.join(p.read_text().strip() for p in parts)
assert hashlib.sha256(encoded.encode()).hexdigest() == 'b766eaacb90f1a047bdd369e84d56516d055728731c4c06bea75e33a37871494'
raw = base64.b64decode(encoded, validate=True)
assert hashlib.sha256(raw).hexdigest() == '061e4e8fd922cbadea44fc0b69dcbcc4d759d5a4b76a8caac895d5282271eba3'
archive = pathlib.Path('/tmp/source.tar.gz')
archive.write_bytes(raw)
with tarfile.open(archive, 'r:gz') as tf:
    tf.extractall('/app', filter='data')
archive.unlink()
for p in parts:
    p.unlink()
PY

# Keep the maintained, reviewable forecasting package authoritative over the
# legacy embedded source snapshot.
COPY pretrained_forecast /app/pretrained_forecast
COPY options_desk /app/options_desk
COPY bridge_overlay/options_paper.py /app/telegram_bridge/options_paper.py
COPY requirements-sim.txt /app/requirements-sim.txt

RUN pip install --no-cache-dir -r requirements.lock -r requirements-sim.txt \
 && useradd --uid 10001 --create-home --shell /usr/sbin/nologin bot \
 && mkdir -p /data \
 && chown bot:bot /data

COPY forecast_alerts /app/forecast_alerts
COPY runtime_guard /app/runtime_guard
RUN chown -R bot:bot /app/forecast_alerts /app/runtime_guard

USER bot

# Long-polling worker. No TCP port is published.
# Optional separate process: python -m forecast_alerts (ALERTS_ENABLED defaults false).
CMD ["python", "-m", "runtime_guard.supervisor"]
