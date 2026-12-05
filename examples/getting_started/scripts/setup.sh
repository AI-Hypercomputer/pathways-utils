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
# Phase 1, once: everything the sample needs, the cluster last, because its
# TPU slices bill from the moment they exist. Safe to run again: each step
# skips what exists. The cluster gets deployed again until a deploy succeeds
# with every node pool RUNNING, which repairs a Spot stockout, and after a
# change to cluster.yaml or to the settings that the deploy uses.

set -euo pipefail
# shellcheck source=scripts/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

summary=()
incomplete=0

# step NAME RESULT...: a line of the summary at the end.
step() { summary+=("$(printf '  %-14s%s' "$1" "${*:2}")"); }

# grant CMD...: IAM can take a minute to see a new service account, so a
# grant that fails because the account "does not exist" gets a few more tries.
# Each grant passes --condition=None, because gcloud doesn't add a binding
# without a condition to a policy that has conditions, unless it can ask you.
grant() {
  local out
  show "$@"
  for _ in 1 2 3 4 5 6; do
    if out="$("$@" 2>&1 >/dev/null)"; then return; fi
    [[ "${out}" == *"does not exist"* ]] || break
    echo "IAM doesn't see the service account yet. Trying again in 15" \
      "seconds." >&2
    sleep 15
  done
  die "${out}"
}

# The repository and the bucket get the label that cleanup.sh and check.sh
# look for.
storage() {
  if gcloud artifacts repositories describe "${REPO}" --location "${REGION}" \
    --project "${PROJECT}" >/dev/null 2>&1; then
    step repository "${REPO} exists"
  else
    run gcloud artifacts repositories create "${REPO}" \
      --repository-format docker --location "${REGION}" \
      --project "${PROJECT}" --labels "${LABEL}=${CLUSTER}"
    step repository "${REPO} created"
  fi
  if gcloud storage buckets describe "${BUCKET}" >/dev/null 2>&1; then
    step bucket "${BUCKET} exists" # check.sh stopped if it lacks the label.
  else
    run gcloud storage buckets create "${BUCKET}" --project "${PROJECT}" \
      --location "${REGION}" --uniform-bucket-level-access \
      --public-access-prevention
    run gcloud storage buckets update "${BUCKET}" \
      --update-labels "${LABEL}=${CLUSTER}"
    step bucket "${BUCKET} created"
  fi
}

# The builds run as an account that can write to the repository and the bucket
# only. storage.admin, because Cloud Build asks for it on a logs bucket of
# your own.
build_account() {
  if ! gcloud iam service-accounts describe "${BUILD_SA}" \
    --project "${PROJECT}" >/dev/null 2>&1; then
    run gcloud iam service-accounts create "${CLUSTER}-build" \
      --project "${PROJECT}" \
      --display-name "Cloud Build for the Pathways sample ${CLUSTER}"
  fi
  grant gcloud artifacts repositories add-iam-policy-binding "${REPO}" \
    --location "${REGION}" --project "${PROJECT}" \
    --member "serviceAccount:${BUILD_SA}" --role roles/artifactregistry.writer \
    --condition=None
  grant gcloud storage buckets add-iam-policy-binding "${BUCKET}" \
    --member "serviceAccount:${BUILD_SA}" --role roles/storage.admin \
    --condition=None
  step "build account" "${BUILD_SA}"
}

image() {
  local want="jax==${JAX_VERSION}"
  local subs="_IMAGE=${IMAGE},_JAX_VERSION=${JAX_VERSION}"
  subs+=",_FLAX_COMMIT=${FLAX_COMMIT}"
  # shellcheck disable=SC2310  # image_exists stops on its own errors.
  if image_exists; then
    step image "${IMAGE##*/} exists for this code"
    return
  fi
  if ! awk -v want="${want}" '$1 == want { found = 1 } END { exit !found }' \
    requirements.lock; then
    die "requirements.lock pins another jax version than PATHWAYS_TAG." \
      "PATHWAYS_TAG asks for jax ${JAX_VERSION}: run ./scripts/lock.sh."
  fi
  run "${CLOUD_BUILD[@]}" \
    --gcs-source-staging-dir "${BUCKET}/cloudbuild/source" \
    --config cloudbuild/image.yaml --substitutions "${subs}" .
  step image "${IMAGE##*/} built"
}

# A build, not a cluster job: a CPU only job gets Kueue's TPU flavor on this
# cluster, and waits for a whole TPU slice.
data() {
  local missing subs="_IMAGE=${IMAGE},_TFDS=${BUCKET}/tfds"
  subs+=",_VOCAB=${VOCAB},_PACKED=${PACKED}"
  missing="$(missing_objects "${DATA_FILES[@]}" "${PACKED}")"
  if [[ -z "${missing}" ]]; then
    step data "ready in ${BUCKET}"
    return
  fi
  run "${CLOUD_BUILD[@]}" --no-source --config cloudbuild/data.yaml \
    --substitutions "${subs}"
  step data "prepared in ${BUCKET}"
}

# gcluster deploy creates the cluster, or repairs it. After a deploy that
# succeeds, a stamp in the deployment folder holds a hash of cluster.yaml and
# of the deploy's variables: the next run deploys again unless the stamp
# matches and every node pool is RUNNING. Helm installs Kueue, JobSet and
# cert-manager after the node pools start, so RUNNING pools alone don't show
# a complete deploy.
cluster() {
  local cidr vars hash pools stamp=".deploy/${CLUSTER}/deployed"
  cidr="$(api_cidr)"
  vars="project_id=${PROJECT},deployment_name=${CLUSTER},region=${REGION}"
  vars+=",zone=${ZONE},authorized_cidr=${cidr},spot=${SPOT}"
  hash="$(cat cluster.yaml - <<<"${vars}" | sha256sum)"
  hash="${hash%% *}"
  pools="$("${NODE_POOLS[@]}" 2>/dev/null)" || pools=""
  if [[ -f "${stamp}" && "$(<"${stamp}")" == "${hash}" && -n "${pools}" ]] \
    && ! grep -qv $'\tRUNNING$' <<<"${pools}"; then
    step cluster "${CLUSTER} exists, every node pool RUNNING"
    return
  fi
  ensure_gcluster
  # The Terraform state holds a short lived access token: only you can read it.
  mkdir -p .deploy && chmod 700 .deploy
  rm -f "${stamp}"
  # Ctrl+C stops the deploy and setup, without the failure report below.
  trap 'exit 130' INT
  # shellcheck disable=SC2310  # A failed deploy is handled below.
  if run "${GCLUSTER}" deploy cluster.yaml -o .deploy --auto-approve -w \
    --vars "${vars}"; then
    trap - INT
    echo "${hash}" >"${stamp}"
    step cluster "${CLUSTER} deployed: two TPU v5e slices, and cpu-np for the" \
      "Pathways head"
    return
  fi
  trap - INT
  # Most often a Spot stockout: a TPU node pool in ERROR. The rest of setup
  # still runs then, so that jobs can start on the slice that is up.
  pools="$("${NODE_POOLS[@]}" 2>/dev/null)" || pools=""
  if [[ -z "${pools}" ]] || ! grep -qv $'\tRUNNING$' <<<"${pools}"; then
    die "The deploy failed: its error is above." \
      "Fix the cause, then run ./scripts/setup.sh again, which deploys again." \
      "docs/troubleshooting.md lists the common causes."
  fi
  incomplete=1
  step cluster "${CLUSTER} deployed, but a node pool didn't start"
}

# Prints the node pools and what to do, after a deploy that left a node pool
# that isn't RUNNING.
report_pools() {
  local pools name status running message
  pools="$("${NODE_POOLS[@]}" 2>/dev/null)" || true
  printf '\nNode pools:\n'
  while IFS=$'\t' read -r name status; do
    printf '  %-20s%s\n' "${name}" "${status}"
  done <<<"${pools}"
  running="$(tpu_running "${pools}")"
  message="A TPU pool in ERROR is most often a Spot stockout."
  if ((running == 1)); then
    message+=" Jobs on one slice can run now. Run ./scripts/setup.sh again"
    message+=" later for the other slice,"
  else
    message+=" Run ./scripts/setup.sh again later,"
  fi
  echo "${message} and see docs/troubleshooting.md if it keeps failing."
  if ((running == 1)); then
    echo "The RUNNING slice bills in the meantime, so if you won't use it" \
      "soon, run ./scripts/cleanup.sh."
  fi
}

main() {
  local sa member
  (($# == 0)) || usage "Usage: ./scripts/setup.sh"
  require_env
  # The preflight changes nothing. Its quota and zone checks need the Compute
  # Engine API, so they run once the APIs are on, before anything bills.
  scripts/check.sh --before-apis
  run gcloud services enable container.googleapis.com \
    artifactregistry.googleapis.com cloudbuild.googleapis.com \
    compute.googleapis.com iam.googleapis.com --project "${PROJECT}"
  scripts/check.sh --after-apis
  storage
  build_account
  image
  data
  cluster
  # gcluster runs TPU and Pathways pods with hostNetwork, so they act as their
  # node pool's account: gke-np-sa on the TPU pools, gke-wl-sa on cpu-np. The
  # Pathways profiler and compilation cache need storage.admin on the bucket.
  for sa in "${CLUSTER}-gke-np-sa" "${CLUSTER}-gke-wl-sa"; do
    member="serviceAccount:${sa}@${PROJECT}.iam.gserviceaccount.com"
    grant gcloud storage buckets add-iam-policy-binding "${BUCKET}" \
      --member "${member}" --role roles/storage.admin --condition=None
    grant gcloud artifacts repositories add-iam-policy-binding "${REPO}" \
      --location "${REGION}" --project "${PROJECT}" --member "${member}" \
      --role roles/artifactregistry.reader --condition=None
  done
  step "node grants" "storage.admin on ${BUCKET}, artifactregistry.reader on" \
    "${REPO}"
  # The DNS endpoint checks IAM instead of your IP, so kubectl and gcluster
  # work from any network.
  run gcloud container clusters get-credentials "${CLUSTER}" \
    --region "${REGION}" --project "${PROJECT}" --dns-endpoint
  step credentials ".kube/config, through the cluster's DNS endpoint"
  if ((incomplete)); then
    printf '\nSetup is done, except for a node pool:\n'
    printf '%s\n' "${summary[@]}"
    report_pools
    exit 1
  fi
  printf '\nSetup is done:\n'
  printf '%s\n' "${summary[@]}"
  echo "Next: ./scripts/run.sh mcjax hello"
}

main "$@"
