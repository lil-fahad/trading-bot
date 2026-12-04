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
assert hashlib.sha256(encoded.encode()).hexdigest() == 'd30ab8a4add7920f8f78d9a5b73b367e82426fee81652454ea4e12b512f72e1d'
raw = base64.b64decode(encoded, validate=True)
assert hashlib.sha256(raw).hexdigest() == 'dc6d312c5e9f819161a288eab9e832e3ef1c317c269e63fff913262e310bf5a6'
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
USER bot

# Long-polling worker. No TCP port is published.
CMD ["python", "-m", "telegram_bridge.worker"]
