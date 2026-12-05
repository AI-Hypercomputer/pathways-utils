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
# Phase 4: deletes what setup.sh created, the cluster first, because its TPU
# slices bill until it's gone. Keeps the bucket, which holds the data and your
# profiles. Each step skips what is already gone. A step that fails for
# another reason doesn't stop the others: cleanup reports it, and exits 1.

set -euo pipefail
# shellcheck source=scripts/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

failed=0
members=()

# delete NAME CMD...: runs CMD, which deletes NAME. A failure is reported, and
# cleanup goes on.
delete() {
  local name="$1"
  shift
  show "$@"
  if ! "$@" >/dev/null; then
    echo "Couldn't delete ${name}: cleanup goes on, and exits 1." >&2
    failed=1
  fi
}

# gone NAME ERROR: after a gcloud call about NAME that failed with ERROR, skips
# NAME if it doesn't exist, and reports any other error.
gone() {
  # shellcheck disable=SC2310  # A test.
  if not_found "$2"; then
    echo "Skipped $1: not found." >&2
  else
    printf '%s\n' "Couldn't check $1: cleanup goes on, and exits 1." "$2" >&2
    failed=1
  fi
}

# unbind NAME GROUP... -- TARGET...: removes the bindings of the sample's
# service accounts from NAME, whose IAM policy `gcloud GROUP get-iam-policy
# TARGET` reads. A binding of an account that no longer exists stays behind
# otherwise, as deleted:serviceAccount:EMAIL?uid=UID, so those go too, with the
# member as the policy shows it. --all removes a binding whatever its
# condition, and a member with two conditions shows twice, hence sort -u.
unbind() {
  local name="$1" group=() target=() bindings role member account
  shift
  while [[ "$1" != -- ]]; do group+=("$1"); shift; done
  target=("${@:2}")
  if ! bindings="$(gcloud "${group[@]}" get-iam-policy "${target[@]}" \
    --flatten='bindings[].members' \
    --format='value(bindings.role,bindings.members)' 2>&1)"; then
    gone "${name}" "${bindings}"
    return
  fi
  bindings="$(LC_ALL=C sort -u <<<"${bindings}")"
  while IFS=$'\t' read -r role member; do
    account="${member#deleted:}"
    account="${account%\?uid=*}"
    if [[ " ${members[*]} " == *" ${account} "* ]]; then
      delete "the binding of ${member} on ${name}" \
        gcloud "${group[@]}" remove-iam-policy-binding "${target[@]}" \
        --member "${member}" --role "${role}" --all
    fi
  done <<<"${bindings}"
}

main() {
  local destroy=0 destroyed=1 label repo=gone sa out others=()
  local domain="${PROJECT}.iam.gserviceaccount.com"
  local repo_flags=(--location "${REGION}" --project "${PROJECT}")
  (($# == 0)) || usage "Usage: ./scripts/cleanup.sh"
  require_env
  members=("serviceAccount:${BUILD_SA}")
  for sa in gke-np-sa gke-wl-sa; do
    members+=("serviceAccount:${CLUSTER}-${sa}@${domain}")
  done
  # The Terraform state in .deploy also covers a deploy that stopped before it
  # created the cluster.
  if [[ -d ".deploy/${CLUSTER}" ]]; then
    destroy=1
    api_cidr >/dev/null
    ensure_gcluster
  elif gcloud container clusters describe "${CLUSTER}" --region "${REGION}" \
    --project "${PROJECT}" >/dev/null 2>&1; then
    out="The cluster ${CLUSTER} exists, but its Terraform state,"
    die "${out} .deploy/${CLUSTER}, isn't here." \
      "Run cleanup.sh in the folder that created the cluster."
  else
    echo "No cluster ${CLUSTER}: nothing to destroy." >&2
    shopt -s nullglob
    others=(.deploy/*/)
    shopt -u nullglob
    others=("${others[@]#.deploy/}")
    others=("${others[@]%/}")
    if ((${#others[@]} > 0)); then
      echo "Other clusters have a deployment folder in .deploy:" \
        "${others[*]}. To delete one, set CLUSTER to its name in .env," \
        "then run ./scripts/cleanup.sh again." >&2
    fi
  fi

  # setup.sh labels the repository that it creates with the cluster's name.
  # Another repository may hold other images, so only the sample's go. The
  # label is read from stdout alone: gcloud also writes notes such as the
  # repository size to stderr.
  if label="$(gcloud artifacts repositories describe "${REPO}" \
    "${repo_flags[@]}" --format="value(labels.${LABEL})" 2>/dev/null)"; then
    if [[ "${label}" == "${CLUSTER}" ]]; then
      repo=delete
    else
      repo=keep
    fi
  else
    # Again, with stderr, to show why the repository couldn't be read.
    out="$(gcloud artifacts repositories describe "${REPO}" \
      "${repo_flags[@]}" 2>&1)" || true
    gone "${REPO}" "${out}"
  fi
  unbind "${BUCKET}" storage buckets -- "${BUCKET}"
  if [[ "${repo}" == keep ]]; then
    unbind "${REPO}" artifacts repositories -- "${REPO}" "${repo_flags[@]}"
  fi

  if ((destroy)); then
    # shellcheck disable=SC2310  # A failed destroy is reported below.
    if run "${GCLUSTER}" destroy ".deploy/${CLUSTER}" --auto-approve; then
      run rm -rf ".deploy/${CLUSTER}"
    else
      echo "The destroy failed, so the cluster may still exist, and bill." \
        "Cleanup goes on, and exits 1." >&2
      destroyed=0 failed=1
    fi
  fi
  if out="$(gcloud iam service-accounts describe "${BUILD_SA}" \
    --project "${PROJECT}" 2>&1)"; then
    delete "${BUILD_SA}" gcloud iam service-accounts delete "${BUILD_SA}" \
      --project "${PROJECT}" --quiet
  else
    gone "${BUILD_SA}" "${out}"
  fi
  if [[ "${repo}" == delete ]]; then
    delete "${REPO}" gcloud artifacts repositories delete "${REPO}" \
      "${repo_flags[@]}" --quiet
  elif [[ "${repo}" == keep && -n "${label}" ]]; then
    echo "Kept ${REPO} and its images: setup.sh created it for the cluster" \
      "${label}, and that cluster's cleanup deletes it."
  elif [[ "${repo}" == keep ]]; then
    if out="$(gcloud artifacts packages describe "${IMAGE_NAME##*/}" \
      --repository "${REPO}" "${repo_flags[@]}" 2>&1)"; then
      delete "the images in ${REPO}" gcloud artifacts docker images delete \
        "${IMAGE_NAME}" --delete-tags --quiet
    else
      gone "the images in ${REPO}" "${out}"
    fi
  fi
  echo "Kept ${BUCKET}. To delete it, with the data, the compilation cache" \
    "and your profiles:"
  echo "  gcloud storage rm -r ${BUCKET}"
  # The credentials of a cluster that is gone.
  if ((destroyed)) && [[ -f .kube/config ]]; then run rm .kube/config; fi
  if ((failed)); then
    echo "cleanup.sh: some steps failed, see above. Run it again once their" \
      "cause is fixed: it skips what is gone." >&2
    exit 1
  fi
}

main "$@"
