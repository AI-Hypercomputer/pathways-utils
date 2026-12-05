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
# For contributors: the unit tests in tests/, on CPU devices, with no cluster
# and no Google Cloud project. Arguments go to pytest, for example
# ./scripts/test.sh -k multislice. The tests run in .venv, which the script
# creates, and installs again when PATHWAYS_TAG, FLAX_COMMIT or
# requirements.txt change. VENV picks a Python environment of your own
# instead, which the script uses as it is.

set -euo pipefail
# shellcheck source=scripts/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

main() {
  local venv=.venv
  if [[ -n "${VENV:-}" ]]; then
    venv="${VENV}"
    [[ -x "${venv}/bin/python" ]] || die "VENV has no bin/python: ${venv}"
    ensure_model
  else
    ensure_venv
  fi
  JAX_PLATFORMS=cpu "${venv}/bin/python" -m pytest -q tests "$@"
}

main "$@"
