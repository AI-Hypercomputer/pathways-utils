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
# Phase 3: JAX on your machine, TPUs on the cluster. Starts a Pathways head
# with no program of its own (a headless job) and forwards its proxy to
# localhost:29000. Ctrl+C stops the forward and cancels the job, so that no
# CPU node keeps billing for it. So does a terminal that closes, or an SSH
# connection that drops.

set -euo pipefail
# shellcheck source=scripts/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

forward=""

# Runs when the script exits, for any reason. It cancels first and prints
# after, without errexit: when the terminal is gone, printing fails.
disconnect() {
  trap '' HUP INT TERM # Lets the cancel finish.
  set +e
  local out code
  if [[ -n "${forward}" ]]; then kill "${forward}" 2>/dev/null; fi
  if [[ -z "${JOB}" ]]; then return; fi
  out="$("${GCLUSTER}" job cancel "${JOB}" "${TARGET[@]}" 2>&1)"
  code=$?
  show "${GCLUSTER}" job cancel "${JOB}" "${TARGET[@]}"
  printf '%s\n' "${out}" >&2
  if ((code != 0)); then
    echo "The cancel failed. If ${JOB} still exists, run the command above" \
      "again: its CPU node bills until the job is gone." >&2
  fi
}

main() {
  local name selector env="JAX_PLATFORMS=proxy"
  env+=" JAX_BACKEND_TARGET=grpc://127.0.0.1:29000"
  (($# == 0)) || usage "Usage: ./scripts/connect.sh" \
    "  SLICES=2 ./scripts/connect.sh drives both TPU slices."
  require_env
  # However the script ends, the job gets cancelled, once submit() names it.
  trap disconnect EXIT
  trap 'exit 129' HUP
  trap 'exit 130' INT
  trap 'exit 143' TERM
  name="proxy-$(date +%H%M%S)"
  submit "${name}" "${PATHWAYS_FLAGS[@]}" --pathways-headless
  echo "Submitted ${JOB}." >&2
  # The local Python environment installs while the head pod starts.
  ensure_venv
  echo "Waiting for the head pod of ${JOB} to be ready." >&2
  selector="jobset.sigs.k8s.io/jobset-name=${JOB}"
  selector+=",jobset.sigs.k8s.io/replicatedjob-name=pathways-head"
  wait_pod "${JOB}" "${selector}" \
    '{.status.conditions[?(@.type=="Ready")].status}' '^True$'
  cat <<EOF
Pathways is ready on localhost:29000. In a second terminal, in this folder:
  ${env} .venv/bin/python -m pw.hello
  ${env} .venv/bin/python -m pw.bench
Press Ctrl+C here when you're done: it stops the forward and cancels ${JOB}.
EOF
  # In the background, so that Ctrl+C reaches the trap at once.
  show kubectl port-forward "${POD}" 29000:29000
  kubectl port-forward "${POD}" 29000:29000 &
  forward=$!
  wait "${forward}"
}

main "$@"
