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
# Downloads the Flax Gemma example (examples/gemma) at a pinned commit.
#
# The sample runs the example unchanged, so it fetches it instead of keeping a
# copy. git checks the commit hash, and only examples/gemma is downloaded.
#
# Usage: fetch_model.sh COMMIT DEST

set -euo pipefail

readonly FLAX_REPO="https://github.com/google/flax.git"
tmp_dir=""

cleanup() {
  if [[ -n "${tmp_dir}" ]]; then
    rm -rf "${tmp_dir}"
  fi
}

main() {
  if [[ $# -ne 2 ]]; then
    echo "usage: $0 COMMIT DEST" >&2
    exit 2
  fi
  local -r commit="$1"
  local -r dest="$2"
  if [[ ! "${commit}" =~ ^[0-9a-f]{40}$ ]]; then
    echo "error: COMMIT must be a full 40 character commit hash: ${commit}" >&2
    exit 2
  fi
  # The script replaces DEST, so a mistyped DEST must not delete other files.
  # It replaces only an empty directory or an earlier fetch, which the
  # FLAX_COMMIT file marks.
  if [[ -e "${dest}" && ! -f "${dest}/FLAX_COMMIT" ]]; then
    local entries="${dest}"
    if [[ -d "${dest}" ]]; then
      entries="$(find "${dest}" -mindepth 1 -maxdepth 1 -print)"
    fi
    if [[ -n "${entries}" ]]; then
      echo "error: ${dest} exists, isn't empty and holds no FLAX_COMMIT file" \
        "from an earlier fetch. Move it away or pick another DEST." >&2
      exit 1
    fi
  fi

  tmp_dir="$(mktemp -d)"
  trap cleanup EXIT
  git -C "${tmp_dir}" init --quiet
  git -C "${tmp_dir}" remote add origin "${FLAX_REPO}"
  git -C "${tmp_dir}" sparse-checkout set --no-cone examples/gemma
  git -C "${tmp_dir}" fetch --quiet --depth 1 --filter=blob:none origin \
    "${commit}"
  git -C "${tmp_dir}" checkout --quiet FETCH_HEAD
  # The marker goes in first, so that DEST never holds a fetch without it.
  echo "${commit}" > "${tmp_dir}/examples/gemma/FLAX_COMMIT"

  rm -rf "${dest}"
  mkdir -p "$(dirname "${dest}")"
  mv "${tmp_dir}/examples/gemma" "${dest}"
  echo "Fetched flax examples/gemma at ${commit} into ${dest}"
}

main "$@"
