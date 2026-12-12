# Pokémon Showdown (local training server only).
#
# The commit SHA is pinned: it was verified to contain
# "[Gen 9 Champions] BSS Reg M-D" (gen9championsbssregmd) in config/formats.ts
# and the `champions` data mod. Node.js 22.24.0 satisfies package.json
# `engines.node: ">=22.18.0"`.
FROM node:22.24.0-bookworm-slim@sha256:bb1bfa8eeb0ecbb463fc52f1b689d147b73f53cc57ab6cf0d22eb27504e27070

ARG SHOWDOWN_REPO=https://github.com/smogon/pokemon-showdown.git
ARG SHOWDOWN_COMMIT=24c80eefdadc02bbcac1d3a3e69c9f89dad244f7

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/pokemon-showdown

RUN git init -q . \
    && git remote add origin "${SHOWDOWN_REPO}" \
    && git fetch -q --depth 1 origin "${SHOWDOWN_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${SHOWDOWN_COMMIT}" \
    && echo "${SHOWDOWN_COMMIT}" > /opt/showdown-commit \
    && rm -rf .git

# Runtime dependencies only (optional native deps such as sqlite are not needed).
# source-map-support is an optionalDependency but the `validate-team` CLI
# requires it; install exactly the version pinned in package-lock.json.
RUN npm ci --omit=dev --omit=optional --no-audit --no-fund \
    && npm install --no-save --no-audit --no-fund \
        source-map-support@0.5.21 source-map@0.6.1 buffer-from@1.1.2 \
    && node build

COPY config.js config/config.js
COPY healthcheck.js /opt/tools/healthcheck.js
COPY export_data.js /opt/tools/export_data.js

# Export Champions / SV data tables (consumed by the agent's compatibility layer).
RUN node /opt/tools/export_data.js /opt/showdown-export

ENV SHOWDOWN_COMMIT=${SHOWDOWN_COMMIT}
EXPOSE 8000

HEALTHCHECK --interval=5s --timeout=5s --start-period=60s --retries=12 \
    CMD ["node", "/opt/tools/healthcheck.js"]

CMD ["node", "pokemon-showdown", "start", "--no-security", "8000"]
