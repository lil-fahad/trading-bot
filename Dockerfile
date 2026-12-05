FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BRIDGE_CONFIG=/data/config.json

WORKDIR /app

COPY source.part.* /tmp/source-parts/
RUN python - <<'PY'
import base64, hashlib, pathlib, tarfile
parts = sorted(pathlib.Path('/tmp/source-parts').glob('source.part.*'))
assert [p.name for p in parts] == [f'source.part.{i:02d}' for i in range(11)], [p.name for p in parts]
encoded = ''.join(p.read_text().strip() for p in parts)
assert hashlib.sha256(encoded.encode()).hexdigest() == '7779be14889a1767304af3134f603dc880571b7a91793702e9ff0a44741b46b7'
raw = base64.b64decode(encoded, validate=True)
assert hashlib.sha256(raw).hexdigest() == '2b9bcb595c2ac430dc6c87cea811534ed4d63247c4d17afb759cd43a22820738'
archive = pathlib.Path('/tmp/source.tar.gz')
archive.write_bytes(raw)
with tarfile.open(archive, 'r:gz') as tf:
    tf.extractall('/app', filter='data')
archive.unlink()
for p in parts:
    p.unlink()
PY

RUN pip install --no-cache-dir -r requirements.lock \
 && useradd --uid 10001 --create-home --shell /usr/sbin/nologin bot \
 && mkdir -p /data \
 && chown bot:bot /data

COPY forecast_alerts /app/forecast_alerts
RUN chown -R bot:bot /app/forecast_alerts

USER bot

# Long-polling worker. No TCP port is published.
# Optional separate process: python -m forecast_alerts (ALERTS_ENABLED defaults false).
CMD ["python", "-m", "telegram_bridge.worker"]
