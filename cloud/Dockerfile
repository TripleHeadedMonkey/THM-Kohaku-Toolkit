# Build from repository root: docker build -f cloud/Dockerfile .
FROM node:24-bookworm-slim AS node_runtime
FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04
LABEL org.opencontainers.image.title="THM Kohaku Toolkit" \
      org.opencontainers.image.source="https://github.com/TripleHeadedMonkey/THM-Kohaku-Toolkit"

ENV DEBIAN_FRONTEND=noninteractive \
    KOHAKU_MOSS_HOME=/opt/kohaku \
    KOHAKU_MOSS_PYTHON=/opt/kohaku/.venv/bin/python \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NEXT_TELEMETRY_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    THM_RUNTIME_DIR=/workspace/thm-kohaku \
    THM_DB_PATH=/workspace/thm-kohaku/aitk_db.db \
    HF_HOME=/workspace/thm-kohaku/cache/huggingface \
    TORCH_HOME=/workspace/thm-kohaku/cache/torch \
    TRITON_CACHE_DIR=/workspace/thm-kohaku/cache/triton \
    TORCHINDUCTOR_CACHE_DIR=/workspace/thm-kohaku/cache/inductor
# Refresh the mirrors on retry; an Ubuntu security index can briefly point to
# a package revision that has just been superseded.
RUN set -eu; installed=0; \
    for attempt in 1 2 3; do \
      rm -rf /var/lib/apt/lists/*; \
      if apt-get -o Acquire::Retries=3 -o Acquire::http::No-Cache=true update \
        && apt-get -o Acquire::Retries=3 install -y --no-install-recommends \
          ca-certificates git python3 python3-dev python3-venv gcc g++ make libc6-dev \
          tini gosu libgomp1 util-linux; then installed=1; break; fi; \
      sleep "$((attempt * 3))"; \
    done; \
    test "$installed" = 1; \
    rm -rf /var/lib/apt/lists/*; \
    groupadd -g 10001 thm; useradd -m -u 10001 -g 10001 thm \
    && install -d -o thm -g thm -m 0750 /var/lib/thm-toolkit
COPY --from=node_runtime /usr/local/bin/node /usr/local/bin/node
COPY --from=node_runtime /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx

COPY trainer-lock.json /opt/thm/trainer-lock.json
COPY cloud/install-trainer.sh /usr/local/bin/install-thm-trainer
RUN /bin/bash /usr/local/bin/install-thm-trainer

WORKDIR /opt/thm
COPY LICENSE LICENSING.md AI_TOOLKIT_LICENSE.txt /opt/thm/
COPY backend /opt/thm/backend
COPY ui /opt/thm/ui
COPY cloud /opt/thm/cloud
RUN python3 -B cloud/prepare-container.py \
    && python3 -B backend/run_public_cpu_tests.py \
    && python3 -B cloud/test_init_state.py \
    && python3 -B cloud/test_install_latest.py \
    && cd ui && npm ci --no-audit --no-fund \
    && export THM_PRISMA_DB_URL=file:/opt/thm/cloud/schema.db \
    && npm exec -- prisma generate \
    && npm exec -- prisma db push --skip-generate \
    && node node_modules/typescript/bin/tsc --noEmit --incremental false \
    && npm run build \
    && npm cache clean --force \
    && chown thm:thm /opt/thm/ui/.next
WORKDIR /opt/thm/ui
EXPOSE 8080
ENTRYPOINT ["/usr/bin/tini","--","/bin/bash","/opt/thm/cloud/entrypoint.sh"]
