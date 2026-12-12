# alakagross agent (Python 3.11, poke-env). Also used as the VSCode dev container.
FROM ghcr.io/astral-sh/uv:0.13.14 AS uv

FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ARG USER_UID=1000
ARG USER_GID=1000

RUN apt-get update \
    && apt-get install -y --no-install-recommends git procps ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid "${USER_GID}" dev \
    && useradd --uid "${USER_UID}" --gid "${USER_GID}" --create-home --shell /bin/bash dev

COPY --from=uv /uv /uvx /usr/local/bin/

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_CACHE_DIR=/tmp/uv-cache \
    PATH=/opt/venv/bin:${PATH} \
    PYTHONUNBUFFERED=1

WORKDIR /workspace
RUN mkdir -p /opt/venv && chown -R dev:dev /opt/venv /workspace
USER dev

# Dependencies first (cached layer), then the project itself (editable install).
COPY --chown=dev:dev pyproject.toml uv.lock ./
COPY --chown=dev:dev docs/setup.md ./docs/setup.md
RUN uv sync --frozen --no-install-project
COPY --chown=dev:dev src ./src
RUN uv sync --frozen

# Showdown data export (pokedex/moves/... for champions and gen9) from the
# pinned Showdown image; used by the Champions compatibility layer.
COPY --from=showdown /opt/showdown-export /opt/showdown-export
ENV SHOWDOWN_EXPORT_DIR=/opt/showdown-export

CMD ["sleep", "infinity"]
