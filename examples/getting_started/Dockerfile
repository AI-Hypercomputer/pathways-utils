# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# The sample's image. One image runs both runtimes: McJAX jobs use libtpu on
# the TPU hosts, and Pathways jobs run the same code on the CPU head node, where
# libtpu is unused.
#
# The builder stage fetches the Gemma example and installs the Python packages
# into /opt/venv. The final image copies only those two, so git, uv and the apt
# lists stay out of it.

# python:3.12-slim-trixie, pinned by digest so that a rebuild starts from the
# same base. Both stages start from it.
FROM python:3.12-slim-trixie@sha256:a0f57064cbdcd6285fa45f51237ab0b35ea8ebaed06a1f5973e89e19dfb86704 AS base

FROM base AS builder
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.11.26
# uv uses the base image's Python and never downloads one. VIRTUAL_ENV points
# uv pip at the venv.
ENV UV_PYTHON_DOWNLOADS=never \
    VIRTUAL_ENV=/opt/venv
WORKDIR /app

# requirements.lock comes from scripts/lock.sh: every package at a fixed
# version, checked against its hashes, and --no-deps installs exactly that list.
# scripts/setup.sh passes JAX_VERSION, read from the Pathways image tag, so this
# check stops a lock whose jax doesn't match the server.
ARG JAX_VERSION
COPY requirements.lock .
RUN if [ -z "${JAX_VERSION}" ]; then \
      echo "Pass --build-arg JAX_VERSION=<version>, as setup.sh does." >&2; \
      exit 1; \
    fi \
 && if ! awk -v want="jax==${JAX_VERSION}" \
      '$1 == want { found = 1 } END { exit !found }' requirements.lock; then \
      echo "requirements.lock doesn't pin jax ${JAX_VERSION}." >&2; \
      echo "Run scripts/lock.sh." >&2; \
      exit 1; \
    fi \
 && uv venv --python 3.12 /opt/venv \
 && uv pip install --no-cache --require-hashes --no-deps -r requirements.lock

# FLAX_COMMIT pins both the Gemma example and the Flax library. uv can't check
# the hashes of a git checkout, so flax isn't in the lock: it comes from its
# commit, without dependencies. uv pip check then stops the build if the lock
# misses a package that this flax needs.
ARG FLAX_COMMIT
COPY scripts/fetch_model.sh scripts/
RUN if [ -z "${FLAX_COMMIT}" ]; then \
      echo "Pass --build-arg FLAX_COMMIT=<commit>, as setup.sh does." >&2; \
      exit 1; \
    fi \
 && bash scripts/fetch_model.sh "${FLAX_COMMIT}" model \
 && uv pip install --no-cache --no-deps \
      "flax @ git+https://github.com/google/flax.git@${FLAX_COMMIT}" \
 && uv pip check

FROM base
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/model model/
COPY pw/ pw/

# No JAX_PLATFORMS here: `gcluster job submit --pathways` sets it to "proxy" for
# Pathways jobs, and McJAX jobs use the TPU backend by default.
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1
