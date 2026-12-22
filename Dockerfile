# syntax=docker/dockerfile:1.7
# Multi-stage hardened container for sciml-nexus (targets: cpu, gpu)

FROM node:22.12.0-alpine3.21 AS web-builder
WORKDIR /web
COPY web/ /web/
RUN if [ -f package.json ]; then npm ci && npm run build; else mkdir -p /web/dist; fi

FROM python:3.12-slim-bookworm AS py-builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install locked CPU PyTorch + locked product runtime packages
RUN pip install --upgrade pip==25.0.1 && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu
COPY requirements.lock /build/requirements.lock
RUN pip install -r /build/requirements.lock

COPY pyproject.toml README.md /build/
COPY sciml_nexus/ /build/sciml_nexus/
COPY sdk/ /build/sdk/
RUN pip install --no-deps . && pip install --no-deps ./sdk/sciml-nexus-client && \
    pip install --upgrade "setuptools>=84.2.1" "wheel>=0.48.0" "jaraco.context>=6.1.2"

FROM python:3.12-slim-bookworm AS cpu
LABEL org.opencontainers.image.title="sciml-nexus" \
      org.opencontainers.image.version="0.1.0" \
      org.opencontainers.image.description="120-model SciML modular monolith with Nexi UI"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    SCIML_ENV=production \
    SCIML_WEB_DIST_DIR=/app/web/dist \
    SCIML_CKPT_DIR=/app/weights/checkpoints \
    SCIML_BUNDLE_PATH=/app/weights/bundle.json \
    TMPDIR=/tmp

# Apply latest Debian security patches and create non-root user uid/gid 10001
RUN apt-get update && \
    apt-get upgrade -y --no-install-recommends && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --gid 10001 sciml && \
    useradd --uid 10001 --gid 10001 --shell /sbin/nologin --create-home sciml

WORKDIR /app
COPY --from=py-builder /opt/venv /opt/venv
COPY sciml_nexus/ /app/sciml_nexus/
COPY alembic.ini /app/alembic.ini
COPY alembic/ /app/alembic/
COPY validation/ /app/validation/
COPY modelcards/ /app/modelcards/
COPY docs/ /app/docs/
COPY THIRD_PARTY_NOTICES LICENSE* README.md /app/
COPY --from=web-builder /web/dist /app/web/dist

RUN mkdir -p /app/weights/checkpoints && chown -R 10001:10001 /app

USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health/live', timeout=3)"]

ENTRYPOINT ["python", "-m", "sciml_nexus.product.entrypoint"]
CMD ["serve"]

FROM cpu AS gpu
LABEL sciml.accelerator="gpu-ready"
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
