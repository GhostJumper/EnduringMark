# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:0.9.15 AS uv
FROM python:3.12-slim-bookworm AS build
COPY --from=uv /uv /bin/uv
WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
ARG VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -n "$VERSION" ]; then uv version --frozen "$VERSION"; fi \
    && uv build --wheel

FROM python:3.12-slim-bookworm
LABEL org.opencontainers.image.title="EnduringMark" \
      org.opencontainers.image.description="Watermark and verify photos locally with TrustMark and PixelSeal." \
      org.opencontainers.image.source="https://github.com/GhostJumper/EnduringMark" \
      org.opencontainers.image.licenses="AGPL-3.0-only"

RUN --mount=type=tmpfs,target=/var/lib/apt/lists \
    apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core libgl1 libglib2.0-0 libgomp1 \
    && useradd --create-home --uid 10001 enduringmark \
    && install -d -o enduringmark -g enduringmark /data

WORKDIR /app
ARG ACCELERATOR=cpu
# Keep the large PyTorch layer independent of the app version and avoid a second copy of CUDA.
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=tmpfs,target=/var/lib/apt/lists \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    apt-get update && apt-get install -y --no-install-recommends git \
    && uv sync --locked --no-cache --no-default-groups --group "$ACCELERATOR" --no-install-project \
    && apt-get purge -y --auto-remove git \
    && rm -r .venv/lib/python3.12/site-packages/trustmark/models \
    && ln -s /data/models .venv/lib/python3.12/site-packages/trustmark/models

RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=from=build,source=/build/dist,target=/dist \
    uv pip install --no-cache --no-deps /dist/*.whl

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    ENDURINGMARK_HOME=/data \
    ENDURINGMARK_ROOT=/data

USER enduringmark
WORKDIR /home/enduringmark
RUN --network=none python -c "from enduringmark.web import create_app; from trustmark import TrustMark; from videoseal.models import Videoseal"

VOLUME ["/data"]
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/', timeout=4)"]

# TrustMark expects the model directory to exist, even on a freshly mounted volume.
ENTRYPOINT ["sh", "-c", "mkdir -p /data/models && exec \"$@\"", "--"]
CMD ["uvicorn", "enduringmark.web:create_app", "--factory", "--host", "0.0.0.0", "--port", "8765"]
