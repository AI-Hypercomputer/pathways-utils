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
# Phase 2: runs a program of the sample on the cluster's TPUs, with McJAX or
# with Pathways, and streams its log until it ends.

set -euo pipefail
# shellcheck source=scripts/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

readonly USAGE="Usage: ./scripts/run.sh RUNTIME PROGRAM [ARGS...]
  RUNTIME  mcjax: one process per TPU host.
           pathways: one process drives every chip.
  PROGRAM  hello: what each process sees. train: the Gemma trainer.
           bench: how long a call takes from the program to the chips.
  ARGS     more flags for the program, such as --calls=500 for bench.
Settings, as environment variables, with their defaults:
  SLICES=1 (or 2), PROFILE=0 (1 profiles train), TRACE_HOSTS=2,
  CONFIG=gemma3_270m, STEPS=200, SLICE_AXIS=data (or fsdp), RESTARTS=0
Example: SLICES=2 ./scripts/run.sh pathways train"
submitted=0

# Ctrl+C stops watching, not the job. Ctrl+C during the submit may come after
# gcluster created the job, so the cancel command shows then too.
stop_watching() {
  echo >&2
  if [[ -z "${JOB}" ]]; then exit 130; fi
  if ((submitted)); then
    echo "Stopped watching ${JOB}. It keeps running, and keeps its TPUs," \
      "until it ends. To cancel it:" >&2
  else
    echo "Stopped while submitting ${JOB}. If it got submitted, it keeps" \
      "running, and keeps its TPUs, until it ends. To cancel it:" >&2
  fi
  show "${GCLUSTER}" job cancel "${JOB}" "${TARGET[@]}"
  exit 130
}

# Prints the exit code of the program once its container has ended, or
# "running" if it still runs half a minute after its log stream ended. Prints
# nothing when its pod is gone while the job goes on: a restart.
exit_code() {
  local code state polls=0
  local code_jp='{.status.containerStatuses[?(@.name=="workload-container")]'
  code_jp+='.state.terminated.exitCode}'
  while true; do
    if code="$(kubectl get "${POD}" -o "jsonpath=${code_jp}" 2>&1)"; then
      if [[ -n "${code}" ]]; then echo "${code}"; return; fi
      if ((++polls > 3)); then echo running; return; fi
    elif [[ "${code}" == *NotFound* ]]; then
      # A McJAX job whose other process fails deletes this pod too.
      state="$(kubectl get jobset "${JOB}" 2>/dev/null \
        -o 'jsonpath={.status.terminalState}')" || true
      if [[ "${state}" == Completed ]]; then echo 0; fi
      if [[ "${state}" == Failed ]]; then
        echo "${POD} is gone: ${JOB} failed." >&2
        echo 1
      fi
      return
    fi
    sleep 10
  done
}

main() {
  (($# >= 2)) || usage "${USAGE}"
  local runtime="$1" program="$2" rt rjob name command selector code=""
  local missing stopped flags=() files=("${DATA_FILES[@]}") since=()
  local state_jp='{.status.containerStatuses[?(@.name=="workload-container")]'
  state_jp+='.state}'
  shift 2
  case "${runtime}" in
    mcjax) rt=mc rjob=main-job ;;
    pathways) rt=pw rjob=pathways-head flags=("${PATHWAYS_FLAGS[@]}") ;;
    *) usage "${USAGE}" ;;
  esac
  [[ "${program}" =~ ^(hello|train|bench)$ ]] || usage "${USAGE}"
  PROFILE="${PROFILE:-0}" TRACE_HOSTS="${TRACE_HOSTS:-2}"
  CONFIG="${CONFIG:-gemma3_270m}" STEPS="${STEPS:-200}"
  SLICE_AXIS="${SLICE_AXIS:-data}"
  [[ "${PROFILE}" == [01] ]] || die "PROFILE must be 0 or 1: ${PROFILE}"
  [[ "${TRACE_HOSTS}" =~ ^[1-9][0-9]*$ ]] \
    || die "TRACE_HOSTS must be a whole number above 0: ${TRACE_HOSTS}"
  [[ "${CONFIG}" =~ ^[a-z0-9_]+$ ]] \
    || die "CONFIG must name a file of model/configs/, without .py: ${CONFIG}"
  [[ "${STEPS}" =~ ^[1-9][0-9]*$ ]] \
    || die "STEPS must be a whole number above 0: ${STEPS}"
  [[ "${SLICE_AXIS}" =~ ^(data|fsdp)$ ]] \
    || die "SLICE_AXIS must be data or fsdp: ${SLICE_AXIS}"
  if [[ "${program}" == train && "${PROFILE}" == 1 ]] && ((STEPS < 30)); then
    die "PROFILE=1 traces steps 10 to 29, so STEPS must be 30 or more: ${STEPS}"
  fi
  require_env
  name="${program}-${rt}-$(date +%H%M%S)"
  command="python -m pw.${program}"
  if [[ "${program}" == train ]]; then
    command="python -m pw.main --config=model/configs/${CONFIG}.py"
    command+=" --steps=${STEPS} --slice_axis=${SLICE_AXIS}"
    command+=" --tfds_data_dir=${BUCKET}/tfds --vocab=${VOCAB}"
    # gemma3_270m trains on the packed rows, the other configs on the example's
    # own input pipeline.
    if [[ "${CONFIG}" == gemma3_270m ]]; then
      command+=" --packed=${PACKED}"
      files+=("${PACKED}")
    fi
    if [[ "${PROFILE}" == 1 ]]; then
      command+=" --builtin_profiler=gcs"
      command+=" --profile_dir=${BUCKET}/profiles/${name}"
      command+=" --trace_hosts=${TRACE_HOSTS}"
    fi
    missing="$(missing_objects "${files[@]}")"
    if [[ -n "${missing}" ]]; then
      die "The data isn't ready, so training can't start. Missing:${missing}" \
        "Run ./scripts/setup.sh to prepare it. hello and bench don't need it."
    fi
  fi
  if (($#)); then command+="$(printf ' %q' "$@")"; fi

  trap stop_watching INT
  submit "${name}" "${flags[@]}" --command "${command}"
  submitted=1
  echo "Submitted ${JOB}. Its log follows when the program starts." \
    "Ctrl+C stops watching." >&2
  # The program runs in process 0's pod for McJAX, the head pod for Pathways.
  selector="jobset.sigs.k8s.io/jobset-name=${JOB}"
  selector+=",jobset.sigs.k8s.io/replicatedjob-name=${rjob}"
  selector+=",jobset.sigs.k8s.io/job-index=0"
  selector+=",batch.kubernetes.io/job-completion-index=0"
  while [[ -z "${code}" ]]; do
    wait_pod "${JOB}" "${selector}" "${state_jp}" '^[{]"(running|terminated)"'
    # shellcheck disable=SC2310  # The exit code comes from the pod.
    run kubectl logs -f "${POD}" -c workload-container "${since[@]}" || true
    stopped="$(date +%s)"
    code="$(exit_code)"
    since=()
    if [[ "${code}" == running ]]; then
      echo "The log stream stopped, but the program still runs. Following" \
        "it again." >&2
      since=("--since=$(($(date +%s) - stopped + 5))s")
      code=""
    fi
  done
  trap - INT
  echo "${JOB}: the program exited with code ${code}."
  if [[ "${program}" == train && "${PROFILE}" == 1 && "${code}" == 0 ]]; then
    echo "To open its profile in XProf, on http://localhost:8791:"
    echo "  mkdir -p traces && gcloud storage cp -r" \
      "${BUCKET}/profiles/${JOB} traces/"
    echo "  uvx --from xprof==2.23.2 xprof --logdir traces/${JOB} --port 8791" \
      "--hide_capture_profile_button"
    echo "XProf listens on every network interface, so stop it with Ctrl+C" \
      "when you're done."
  fi
  return "${code}"
}

main "$@"
