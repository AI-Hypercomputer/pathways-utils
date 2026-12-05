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
# The preflight, read only: what to fix before anything bills. It runs on its
# own, and setup.sh runs it in two parts: --before-apis first, then
# --after-apis once setup has turned on the APIs, because the quota and zone
# checks need the Compute Engine API.

set -euo pipefail
# shellcheck source=scripts/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

fixes=0

# report LEVEL TITLE [HINT...]: a FIX stops the sample, a note doesn't.
report() {
  printf '  %-6s%s\n' "$1" "$2"
  if (($# > 2)); then printf '        %s\n' "${@:3}"; fi
}
fix() { report FIX "$@"; fixes=$((fixes + 1)); }

# probe TITLE HINT CMD...: ok when CMD succeeds, else FIX with HINT.
probe() {
  if "${@:3}" >/dev/null 2>&1; then report ok "$1"; else fix "$1" "$2"; fi
}

check_tools() {
  local tool
  echo "Tools"
  for tool in gcloud kubectl gke-gcloud-auth-plugin terraform uv git curl \
    unzip; do
    probe "${tool}" "Install it: the README lists the tools." \
      command -v "${tool}"
  done
}

check_login() {
  local registry config="${HOME}/.docker/config.json"
  echo "Sign in"
  probe "gcloud credentials" "Run: gcloud auth login" \
    gcloud auth print-access-token
  # Terraform uses them.
  probe "application default credentials" \
    "Run: gcloud auth application-default login" \
    gcloud auth application-default print-access-token
  # gcluster job submit stops without them, even for an image that exists.
  for registry in gcr.io "${REGION}-docker.pkg.dev"; do
    probe "Docker credentials for ${registry}" \
      "Run: gcloud auth configure-docker ${registry}" \
      grep -qE "\"${registry//./\\.}\"[[:space:]]*:[[:space:]]*\"gcloud\"" \
      "${config}"
  done
}

# check_permissions WHO HINT GCLOUD_ARGS...: checks that the account whose
# token `gcloud GCLOUD_ARGS print-access-token` prints has what setup needs.
# WHO names that account, and HINT, if any, says how to change it.
check_permissions() {
  local list token response lacking=() permissions=(
    resourcemanager.projects.setIamPolicy iam.serviceAccounts.create
    iam.serviceAccounts.actAs iam.serviceAccounts.setIamPolicy
    container.clusters.create container.clusterRoles.create
    artifactregistry.repositories.create
    artifactregistry.repositories.setIamPolicy storage.buckets.create
    cloudbuild.builds.create compute.networks.create
    serviceusage.services.enable)
  local api=https://cloudresourcemanager.googleapis.com/v3/projects
  token="$(gcloud "${@:3}" print-access-token 2>/dev/null)" || true
  printf -v list '"%s",' "${permissions[@]}"
  # The token goes to curl on stdin, where other users can't see it.
  response="$(curl -fsS -X POST -H @- -H "Content-Type: application/json" \
    -d "{\"permissions\": [${list%,}]}" \
    "${api}/${PROJECT}:testIamPermissions" 2>/dev/null \
    <<<"Authorization: Bearer ${token}")" || true
  for list in "${permissions[@]}"; do
    [[ "${response}" == *"\"${list}\""* ]] || lacking+=("${list}")
  done
  if [[ -z "${response}" ]]; then
    list="the call to testIamPermissions failed"
    report note "permissions of $1 not checked: ${list}"
  elif ((${#lacking[@]} > 0)); then
    fix "$1 lacks: ${lacking[*]}" ${2:+"$2"} \
      "The sample needs Owner, or Editor with Project IAM Admin," \
      "Service Account Admin, Kubernetes Engine Admin and" \
      "Artifact Registry Administrator."
  else
    report ok "$1 has the permissions the sample needs"
  fi
}

check_project() {
  echo "Project ${PROJECT}"
  if ! gcloud projects describe "${PROJECT}" >/dev/null 2>&1; then
    fix "can't read the project" \
      "Check PROJECT in .env, and that your account can open it."
    return
  fi
  # The scripts' gcloud commands run as your account, and Terraform as the
  # account of your application default credentials. They can differ.
  local adc="the account of your application default credentials"
  local login="Terraform uses it. To change it, run:"
  login+=" gcloud auth application-default login"
  check_permissions "your account" "" auth
  check_permissions "${adc}" "${login}" auth application-default
}

check_bucket() {
  local err label update="gcloud storage buckets update ${BUCKET}"
  echo "Bucket ${BUCKET}"
  # shellcheck disable=SC2310  # not_found is a test.
  if err="$(gcloud storage buckets describe "${BUCKET}" 2>&1 >/dev/null)"; then
    label="$(gcloud storage buckets describe "${BUCKET}" \
      --format="value(labels.${LABEL})")"
    if [[ -n "${label}" ]]; then
      report ok "it exists, with the label ${LABEL}"
    else
      fix "it exists without the label ${LABEL}" \
        "The sample gives its service accounts admin access to its bucket." \
        "Set BUCKET to a new name or, if only this sample uses it, label it:" \
        "  ${update} --update-labels ${LABEL}=${CLUSTER}"
    fi
  elif not_found "${err}"; then
    report ok "free: setup.sh creates it"
  else
    fix "the name is taken, or you can't read the bucket" \
      "Set BUCKET in .env to another name."
  fi
}

# Terraform reaches the API server from AUTHORIZED_CIDR, else from your IP.
check_ip() {
  local ip addr a b c d net bits
  echo "Access to the cluster's API server"
  ip="$(dig -4 TXT +short o-o.myaddr.l.google.com @ns1.google.com \
    2>/dev/null)" || true
  ip="${ip//\"/}"
  if [[ ! "${ip}" =~ ^[0-9]+(\.[0-9]+){3}$ && -n "${AUTHORIZED_CIDR}" ]]; then
    report note "your public IP isn't checked: dig is missing, or it failed"
  elif [[ ! "${ip}" =~ ^[0-9]+(\.[0-9]+){3}$ ]]; then
    fix "your public IP can't be found: dig is missing, or it failed" \
      "Install dig (dnsutils on Debian and Ubuntu), or set AUTHORIZED_CIDR" \
      "in .env."
  elif [[ -z "${AUTHORIZED_CIDR}" ]]; then
    report ok "AUTHORIZED_CIDR is unset, so the scripts use your IP: ${ip}/32"
  else
    IFS=./ read -r a b c d bits <<<"${AUTHORIZED_CIDR}"
    net=$(((10#${a} << 24) + (10#${b} << 16) + (10#${c} << 8) + 10#${d}))
    IFS=. read -r a b c d <<<"${ip}"
    addr=$(((10#${a} << 24) + (10#${b} << 16) + (10#${c} << 8) + 10#${d}))
    probe "your public IP ${ip} in AUTHORIZED_CIDR ${AUTHORIZED_CIDR}" \
      "Set AUTHORIZED_CIDR=${ip}/32 in .env, or remove it to use your IP." \
      test $(((addr ^ net) >> (32 - bits))) -eq 0
  fi
}

# quotas: prints the metric, limit and usage of each Compute Engine quota of
# REGION and of the project, as CSV, or fails with gcloud's error.
quotas() {
  local format='csv[no-heading](quotas.metric,quotas.limit,quotas.usage)'
  gcloud compute regions describe "${REGION}" --project "${PROJECT}" \
    --flatten=quotas --format="${format}" \
    && gcloud compute project-info describe --project "${PROJECT}" \
      --flatten=quotas --format="${format}"
}

# api_off ERROR: whether a gcloud error says that an API is off.
api_off() {
  [[ "$1" == *SERVICE_DISABLED* || "$1" == *"has not been used in project"* \
    || "$1" == *"not enabled on project"* ]]
}

CONSOLE=https://console.cloud.google.com/iam-admin/quotas

# quota CSV METRIC NEED REASON SCOPE: ok when NEED is 0 or CSV shows NEED of
# METRIC free, else a FIX. REASON says what needs the quota. A METRIC that CSV
# lacks gets a note that says where to check it.
quota() {
  local free more=https://cloud.google.com/docs/quotas/help/request_increase
  if (($3 == 0)); then
    report ok "$2 quota: none needed, $4"
  elif free="$(awk -F, -v m="$2" '$1 == m { free = $2 - $3; found = 1 }
    END { if (found) printf "%d", free; exit !found }' <<<"$1")"; then
    probe "$2 quota: ${free} free, $4" "Request more: ${more}" \
      test "${free}" -ge "$3"
  else
    report note "$2 quota not listed by the Compute Engine API: $4 $5" \
      "Check it at ${CONSOLE}?project=${PROJECT}"
  fi
}

# Quota for what setup's deploy and the first Pathways job still have to
# create, so that a run on an existing cluster doesn't count its own nodes.
check_capacity() {
  local csv pools nodes lines=() tries=0 machine why
  local metric=TPU_LITE_PODSLICE_V5 need_tpu need_n2=16 need_n4=64
  local nodes_filter="labels.goog-k8s-cluster-name=${CLUSTER}"
  nodes_filter+=" AND labels.goog-k8s-cluster-location=${REGION}"
  nodes_filter+=" AND labels.goog-k8s-node-pool-name=cpu-np"
  echo "Region ${REGION} and zone ${ZONE}"
  # shellcheck disable=SC2310  # The loop handles the errors of quotas.
  until csv="$(quotas 2>&1)"; do
    mapfile -t lines <<<"${csv}"
    if ! api_off "${csv}"; then
      fix "quota and zone can't be read" "${lines[@]}"
      return
    elif [[ "$1" != --after-apis ]]; then
      report note "quota and zone not checked: the Compute Engine API is off" \
        "setup.sh turns it on before it checks them. To check them now:" \
        "  gcloud services enable compute.googleapis.com --project ${PROJECT}" \
        "  ./scripts/check.sh"
      return
    elif ((++tries == 5)); then
      fix "quota and zone not checked: the Compute Engine API isn't ready" \
        "Run ./scripts/setup.sh again in a few minutes."
      return
    fi
    report note "the Compute Engine API isn't ready yet:" \
      "trying again in 15 seconds"
    sleep 15
  done
  if [[ "${SPOT}" == true ]]; then metric="PREEMPTIBLE_${metric}"; fi
  # Each TPU node pool is a slice of 8 chips, and a node pool in ERROR holds
  # none. The system node pool starts with two n2-standard-8 nodes. cpu-np
  # starts with no node, and the first Pathways job adds an n4-standard-64.
  pools="$("${NODE_POOLS[@]}" 2>/dev/null)" || pools=""
  need_tpu=$((8 * (2 - $(tpu_running "${pools}"))))
  if grep -q $'^system\tRUNNING$' <<<"${pools}"; then need_n2=0; fi
  if [[ -n "${pools}" ]]; then
    nodes="$(gcloud compute instances list --project "${PROJECT}" \
      --filter="${nodes_filter}" --format='value(name)' 2>/dev/null)" || true
    if [[ -n "${nodes}" ]]; then need_n4=0; fi
  fi
  case "${need_tpu}" in
    16) why="the two slices need 16 TPU v5e chips" ;;
    8) why="the slice that isn't RUNNING needs 8 TPU v5e chips" ;;
    *) why="both slices are RUNNING" ;;
  esac
  quota "${csv}" "${metric}" "${need_tpu}" "${why}" "in ${REGION}"
  why="the two system nodes need 16 N2 CPUs"
  if ((need_n2 == 0)); then why="the system node pool is RUNNING"; fi
  quota "${csv}" N2_CPUS "${need_n2}" "${why}" "in ${REGION}"
  # N4 machines count against CPUS_PER_VM_FAMILY, which the Compute Engine API
  # doesn't list, so you check it yourself.
  if ((need_n4 == 0)); then
    report ok "N4 CPUs quota: none needed, a Pathways head node is up"
  else
    report note "N4 CPUs quota not checked: a Pathways head node needs 64" \
      "Without them, Pathways jobs don't start. On the Quotas page, find" \
      "CPUs per VM family, with vm_family N4 and region ${REGION}:" \
      "  ${CONSOLE}?project=${PROJECT}"
  fi
  case "$((need_n2 + need_n4))" in
    80) why="the system nodes and a head node need 80 CPUs" ;;
    64) why="a head node needs 64 CPUs" ;;
    16) why="the system nodes need 16 CPUs" ;;
    *) why="the system and head nodes are up" ;;
  esac
  quota "${csv}" CPUS_ALL_REGIONS "$((need_n2 + need_n4))" "${why}" \
    "in all regions together"
  for machine in ct5lp-hightpu-4t n4-standard-64 n2-standard-8; do
    probe "${machine} in ${ZONE}" \
      "Pick a zone that offers ct5lp-hightpu-4t and n4-standard-64." \
      gcloud compute machine-types describe "${machine}" --zone "${ZONE}" \
      --project "${PROJECT}"
  done
}

main() {
  if (($# > 1)) || [[ $# == 1 && ! "$1" =~ ^--(before|after)-apis$ ]]; then
    usage "Usage: ./scripts/check.sh"
  fi
  require_env
  if [[ "${1:-}" != --after-apis ]]; then
    check_tools
    check_login
    check_project
    check_bucket
    check_ip
  fi
  if [[ "${1:-}" != --before-apis ]]; then check_capacity "${1:-}"; fi
  if ((fixes > 0)); then
    echo
    echo "check.sh: ${fixes} to fix, see FIX above."
    exit 1
  fi
  if [[ "${1:-}" != --before-apis ]]; then
    echo
    echo "check.sh: all set."
  fi
}

main "$@"
