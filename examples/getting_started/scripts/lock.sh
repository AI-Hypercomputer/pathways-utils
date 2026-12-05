#!/bin/bash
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
#
# For maintainers, after PATHWAYS_TAG changes: resolves requirements.lock, the
# exact packages of the image with their hashes, in Cloud Build, so that the
# lock fits the image's Linux and Python. The build uploads requirements.txt
# only, from a folder of its own, and writes the lock to the bucket.

set -euo pipefail
# shellcheck source=scripts/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

src=""

main() {
  local label subs="_JAX_VERSION=${JAX_VERSION},_FLAX_COMMIT=${FLAX_COMMIT}"
  subs+=",_LOCK_DIR=${BUCKET}/cloudbuild/lock"
  (($# == 0)) || usage "Usage: ./scripts/lock.sh"
  require_env
  label="$(gcloud storage buckets describe "${BUCKET}" 2>/dev/null \
    --format="value(labels.${LABEL})")" || true
  [[ -n "${label}" ]] \
    || die "${BUCKET} doesn't exist, or lacks the label ${LABEL}." \
      "Run ./scripts/setup.sh first. It creates the bucket and the build" \
      "account, then stops before the image if requirements.lock doesn't" \
      "match PATHWAYS_TAG."
  src="$(mktemp -d)"
  trap 'rm -rf "${src}"' EXIT
  cp requirements.txt "${src}/"
  run "${CLOUD_BUILD[@]}" \
    --gcs-source-staging-dir "${BUCKET}/cloudbuild/source" \
    --config cloudbuild/lock.yaml --substitutions "${subs}" "${src}"
  run gcloud storage cp "${BUCKET}/cloudbuild/lock/requirements.lock" \
    requirements.lock
  echo "Wrote requirements.lock for jax ${JAX_VERSION}. Run" \
    "./scripts/setup.sh next: it builds the image for it."
}

main "$@"
