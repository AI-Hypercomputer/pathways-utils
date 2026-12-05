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
# Sourced by the other scripts: the settings, the names derived from them, and
# the helpers they share. The scripts that source it use its names.
# shellcheck shell=bash disable=SC2034

die() { printf '%s\n' "$@" >&2; exit 1; }
usage() { printf '%s\n' "$@" >&2; exit 2; }
if ((BASH_VERSINFO[0] * 100 + BASH_VERSINFO[1] < 404)); then
  die "The scripts need bash 4.4 or newer, and this is bash ${BASH_VERSION}."
fi
# A command that fails inside $(...) stops the script too. Each command
# substitution in the scripts runs one command, or a function that has to stop
# at its first failure.
shopt -s inherit_errexit
# gcloud never asks on stdin, where a script that captures its output would
# wait on a prompt that you can't see. A call to an API that is off fails
# instead, and so does a sign in that needs your password or security key.
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit

# The defaults, which .env overrides. Variables in your shell don't count, so
# the scripts say when one differs from the setting they use.
settings=(PROJECT BUCKET AUTHORIZED_CIDR REGION ZONE CLUSTER REPO PATHWAYS_TAG
  SPOT)
from_shell=()
for key in "${settings[@]}"; do
  if [[ -n "${!key+set}" ]]; then from_shell+=("${key}=${!key}"); fi
done
PROJECT="" BUCKET="" AUTHORIZED_CIDR="" REGION=us-south1 ZONE=us-south1-a
CLUSTER=pathways-sample REPO=pathways-sample PATHWAYS_TAG=jax-0.12.0.1
SPOT=true
if [[ -f .env ]]; then
  # Bare values only, so that reading .env runs nothing.
  keys="${settings[*]}"
  re="^[[:space:]]*(#.*)?\$|^(${keys// /|})=[-A-Za-z0-9_.:/]*\$"
  if bad="$(grep -nvE "${re}" .env)"; then
    die "These .env lines don't set a .env.example setting to a bare value:" \
      "${bad}"
  fi
  # shellcheck source=/dev/null
  source .env
fi
for key in "${from_shell[@]}"; do
  name="${key%%=*}"
  if [[ "${key}" != "${name}=${!name}" ]]; then
    printf '%s\n' "Ignored ${key} from your shell: the scripts read their" \
      "settings from .env only, and use ${name}=${!name}." >&2
  fi
done
[[ -z "${BUCKET}" || "${BUCKET}" =~ ^gs://[a-z0-9][-_.a-z0-9]+[a-z0-9]$ ]] \
  || die "BUCKET must be gs://NAME, with nothing after NAME: ${BUCKET}"
# The toolkit names a service account CLUSTER-gke-wl-sa, 30 characters at most.
if [[ ! "${CLUSTER}" =~ ^[a-z][-a-z0-9]{0,18}[a-z0-9]$ ]]; then
  die "CLUSTER needs 2 to 20 lowercase letters, digits and hyphens." \
    "It starts with a letter and ends with a letter or a digit: ${CLUSTER}"
fi
[[ "${PATHWAYS_TAG}" =~ ^jax-[0-9]+(\.[0-9]+)+$ ]] \
  || die "PATHWAYS_TAG must be jax-<version>, as in jax-0.12.0.1:" \
    "${PATHWAYS_TAG}"
octet='(25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])'
cidr_re="^(${octet}\.){3}${octet}/(3[0-2]|[12]?[0-9])\$"
[[ -z "${AUTHORIZED_CIDR}" || "${AUTHORIZED_CIDR}" =~ ${cidr_re} ]] \
  || die "AUTHORIZED_CIDR must look like 203.0.113.7/32: ${AUTHORIZED_CIDR}"
[[ "${SPOT}" == true || "${SPOT}" == false ]] \
  || die "SPOT must be true or false: ${SPOT}"
[[ "${ZONE%-*}" == "${REGION}" ]] \
  || die "ZONE must be a zone of REGION ${REGION}: ${ZONE}"

require_env() {
  [[ -f .env ]] \
    || die "No .env yet: run cp .env.example .env, then set PROJECT and BUCKET."
  if [[ -z "${PROJECT}" || "${PROJECT}" == your-project || -z "${BUCKET}" \
    || "${BUCKET}" == gs://your-bucket ]]; then
    die "Set PROJECT and BUCKET in .env to your project and a new bucket."
  fi
}

# A kubeconfig of the sample's own, away from your other clusters.
export KUBECONFIG="${PWD}/.kube/config"
# The client's jax comes from the Pathways tag, so it matches the server.
JAX_VERSION="${PATHWAYS_TAG#jax-}"
# The Flax library and its Gemma example, at the same commit.
FLAX_COMMIT=4c4412413a50ee1edf60922433899f84f636eba5
GCLUSTER=.tools/v1.107.0/gcluster
LABEL=pathways-sample
# cluster.yaml names its two TPU node pools, one slice each, after this.
TPU_POOL=gke-tpu-v5e-pool
VOCAB="${BUCKET}/vocab/lm1b_sentencepiece.model"
PACKED="${BUCKET}/packed/lm1b-1024.npz"
# pw/data.py copies dataset_info.json last, so it marks a complete copy.
DATA_FILES=("${VOCAB}" "${BUCKET}/tfds/lm1b/1.1.0/dataset_info.json")
BUILD_SA="${CLUSTER}-build@${PROJECT}.iam.gserviceaccount.com"
CLOUD_BUILD=(gcloud builds submit --project "${PROJECT}"
  --service-account "projects/${PROJECT}/serviceAccounts/${BUILD_SA}"
  --gcs-log-dir "${BUCKET}/cloudbuild/logs")
TARGET=(--project "${PROJECT}" --cluster "${CLUSTER}" --location "${REGION}")
# Prints each node pool of the cluster and its status, one per line.
NODE_POOLS=(gcloud container node-pools list --cluster "${CLUSTER}"
  --region "${REGION}" --project "${PROJECT}" --format='value(name,status)')
PATHWAYS_REPO=us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways
PATHWAYS_FLAGS=(--pathways --pathways-gcs-location "${BUCKET}/pathways"
  --pathways-server-image "${PATHWAYS_REPO}/server:${PATHWAYS_TAG}"
  --pathways-proxy-server-image "${PATHWAYS_REPO}/proxy_server:${PATHWAYS_TAG}")
# The job of submit(), set right before gcluster submits it.
JOB=""

# The image tag carries a hash of FLAX_COMMIT and of the path and content of
# each file that goes into the image, because GKE nodes keep running whatever
# they cached under a tag.
code_hash() {
  local list files sums
  list="$(find pw -type f ! -name '.*' ! -path '*/__pycache__/*')"
  list="$(LC_ALL=C sort <<<"${list}")"
  mapfile -t files <<<"${list}"
  sums="$({
    echo "${FLAX_COMMIT}"
    sha256sum Dockerfile requirements.lock scripts/fetch_model.sh "${files[@]}"
  } 2>/dev/null)" || true
  sums="$(sha256sum <<<"${sums}")"
  echo "${sums:0:8}"
}
IMAGE_NAME="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}"
IMAGE_NAME+=/pathways-getting-started
IMAGE="${IMAGE_NAME}:jax-${JAX_VERSION}-$(code_hash)"

# show CMD...: prints a command as you would type it in the sample's folder.
show() {
  local arg line=""
  if [[ "$1" == kubectl || "$1 ${2:-}" == "${GCLUSTER} job" ]]; then
    line=" KUBECONFIG=.kube/config"
  fi
  for arg in "$@"; do
    if [[ "${arg}" =~ ^[-A-Za-z0-9_@%+=:,./]+$ ]]; then
      line+=" ${arg}"
    else
      line+=" ${arg@Q}"
    fi
  done
  printf '%s\n' "${line# }" >&2
}

run() { show "$@"; "$@"; }

# not_found ERROR: whether a gcloud error says that what it asked for doesn't
# exist, as opposed to failing for another reason, such as an expired sign in.
not_found() {
  local error="${1,,}"
  [[ "${error}" == *"not found"* || "${error}" == *not_found* ]]
}

# missing_objects PATH...: prints the PATHs that aren't in Cloud Storage, and
# stops on any other error.
missing_objects() {
  local path error
  for path in "$@"; do
    if ! error="$(gcloud storage objects describe "${path}" 2>&1)"; then
      not_found "${error}" || die "Can't check ${path}:" "${error}"
      printf ' %s' "${path}"
    fi
  done
}

# image_exists: whether the image of this code is in the repository. Stops on
# an error other than a missing image.
image_exists() {
  local error
  if error="$(gcloud artifacts docker images describe "${IMAGE}" 2>&1)"; then
    return 0
  fi
  not_found "${error}" || die "Can't check the image ${IMAGE}:" "${error}"
  return 1
}

# tpu_running POOLS: how many TPU node pools the NODE_POOLS output POOLS shows
# as RUNNING.
tpu_running() {
  grep -c "^${TPU_POOL}-[0-9]*"$'\t'"RUNNING\$" <<<"$1" || true
}

# gcluster, checked against the SHA-256 of its release bundle.
ensure_gcluster() {
  local platform sha zip="${GCLUSTER%/*}/bundle.zip"
  local releases=https://github.com/GoogleCloudPlatform/cluster-toolkit/releases
  if [[ -x "${GCLUSTER}" ]]; then return; fi
  platform="$(uname -sm)"
  case "${platform}" in
    "Linux x86_64")
      platform=linux_amd64
      sha=d789b935bb3db479af8d9b287c23bb0b2fae361753e71ac9b6ac54f3678453ac
      ;;
    "Linux aarch64")
      platform=linux_arm64
      sha=a6a0545b18141b7e267d9bc04715ad53469d6163723fecdb0bdbcc2d92df52bd
      ;;
    *) die "gcluster has no bundle for ${platform}." ;;
  esac
  mkdir -p "${GCLUSTER%/*}"
  run curl -fsSL -o "${zip}" \
    "${releases}/download/v1.107.0/gcluster_bundle_${platform}.zip"
  sha256sum -c - <<<"${sha}  ${zip}" >/dev/null \
    || die "The gcluster bundle doesn't match its SHA-256."
  unzip -q -o "${zip}" -d "${GCLUSTER%/*}" && rm "${zip}"
}

# Prints the range that can reach the IP endpoint of the cluster's API server,
# which Terraform uses: AUTHORIZED_CIDR, else your public IP/32. If the
# cluster exists, adds it there, in case your IP changed. kubectl and gcluster
# jobs use the DNS endpoint, which checks IAM instead.
api_cidr() {
  local cidr="${AUTHORIZED_CIDR}" networks
  if [[ -z "${cidr}" ]]; then
    cidr="$(dig -4 TXT +short o-o.myaddr.l.google.com @ns1.google.com \
      2>/dev/null)" || true
    cidr="${cidr//\"/}/32"
    [[ "${cidr}" =~ ^([0-9]+\.){3}[0-9]+/32$ ]] \
      || die "Your public IP can't be found: dig is missing, or it failed." \
        "Install dig (dnsutils on Debian and Ubuntu), or set AUTHORIZED_CIDR" \
        "in .env."
  fi
  if networks="$(gcloud container clusters describe "${CLUSTER}" \
    --region "${REGION}" --project "${PROJECT}" 2>/dev/null \
    --format='value(masterAuthorizedNetworksConfig.cidrBlocks[].cidrBlock)')" \
    && [[ ";${networks};" != *";${cidr};"* ]]; then
    run gcloud container clusters update "${CLUSTER}" --region "${REGION}" \
      --project "${PROJECT}" --enable-master-authorized-networks \
      --master-authorized-networks "${cidr}" >&2
  fi
  echo "${cidr}"
}

# ensure_model: the Flax Gemma example in model/, at FLAX_COMMIT.
ensure_model() {
  local commit=""
  if [[ -f model/FLAX_COMMIT ]]; then commit="$(<model/FLAX_COMMIT)"; fi
  if [[ "${commit}" != "${FLAX_COMMIT}" ]]; then
    scripts/fetch_model.sh "${FLAX_COMMIT}" model
  fi
}

# ensure_venv: .venv, with the sample's packages, the jax of PATHWAYS_TAG and
# pytest, and the Flax Gemma example in model/. .venv/sample.stamp records the
# jax version, FLAX_COMMIT and a hash of requirements.txt, and .venv installs
# again when any of them changes. An install that fails leaves no stamp, so
# the next run installs again too.
ensure_venv() {
  local stamp=.venv/sample.stamp want have="" sum
  sum="$(sha256sum requirements.txt)"
  want="jax==${JAX_VERSION} flax@${FLAX_COMMIT} requirements.txt@${sum%% *}"
  if [[ -f "${stamp}" ]]; then have="$(<"${stamp}")"; fi
  if [[ "${have}" != "${want}" ]]; then
    rm -f "${stamp}"
    run uv venv -q --allow-existing --python 3.12 .venv
    run uv pip install -q --python .venv/bin/python -r requirements.txt \
      "jax==${JAX_VERSION}" \
      "flax @ git+https://github.com/google/flax.git@${FLAX_COMMIT}" \
      pytest==9.1.1
    echo "${want}" >"${stamp}"
  fi
  ensure_model
}

# submit NAME FLAG...: submits the job NAME, of the sample's image, to the TPU
# slices, whose hosts are ct5lp-hightpu-4t machines, as in cluster.yaml. Sets
# JOB to NAME right before gcluster submits it, so that a trap set earlier can
# cancel a job that Ctrl+C interrupted while it was being submitted.
submit() {
  local pools pool status running need="a TPU node pool"
  SLICES="${SLICES:-1}"
  [[ "${SLICES}" == [12] ]] \
    || die "SLICES must be 1 or 2, since cluster.yaml has two slices: ${SLICES}"
  [[ -f .kube/config ]] \
    || die "No credentials for the cluster yet. Run ./scripts/setup.sh."
  image_exists \
    || die "No image for this code yet. Run ./scripts/setup.sh again." \
      "The image tag carries a hash of the code."
  # Kueue's quota is a fixed 16 chips, so it admits a job on a missing slice,
  # and the job waits for it forever.
  pools="$("${NODE_POOLS[@]}" 2>&1)" \
    || die "Can't list the node pools of the cluster ${CLUSTER}:" "${pools}"
  running="$(tpu_running "${pools}")"
  if ((running < SLICES)); then
    if ((SLICES == 2)); then need="both TPU node pools"; fi
    printf 'SLICES=%s needs %s RUNNING:\n' "${SLICES}" "${need}" >&2
    while IFS=$'\t' read -r pool status; do
      if [[ "${pool}" == "${TPU_POOL}"-* ]]; then
        printf '  %-20s%s\n' "${pool}" "${status}" >&2
      fi
    done <<<"${pools}"
    if ((running == 1)); then
      die "Run ./scripts/setup.sh again, or use SLICES=1."
    fi
    die "Run ./scripts/setup.sh again."
  fi
  ensure_gcluster
  JOB="$1"
  run "${GCLUSTER}" job submit "${TARGET[@]}" --name "$1" --image "${IMAGE}" \
    --compute-type ct5lp-hightpu-4t --topology 2x4 --num-slices "${SLICES}" \
    --service-account workload-identity-k8s-sa --restarts "${RESTARTS:-0}" \
    "${@:2}"
}

# wait_pod JOB SELECTOR JSONPATH REGEX: waits until JSONPATH, read from the
# newest pod that SELECTOR matches, matches REGEX, and sets POD to that pod.
# Every minute, prints where the job stands: Kueue's admission, then the pod.
wait_pod() {
  local line pod why suspend state uid polls=0
  local jobset_jp='{.spec.suspend}|{.status.terminalState}|{.metadata.uid}'
  local kueue_jp='{.items[0].status.conditions[?(@.type=="QuotaReserved")]'
  kueue_jp+='.message}'
  local pod_jp='{.status.phase}: {.status.conditions[?(@.type=="PodScheduled")]'
  pod_jp+='.message}{.status.containerStatuses[*].state.waiting.reason}'
  while true; do
    line="$(kubectl get pods -l "$2" --sort-by=.metadata.creationTimestamp \
      -o "jsonpath={range .items[*]}{.metadata.name} $3{\"\\n\"}{end}" \
      2>/dev/null)" || true
    line="${line##*$'\n'}"
    pod="${line%% *}"
    if [[ "${line#* }" =~ $4 ]]; then POD="pod/${pod}"; return; fi
    sleep 10
    if ((++polls % 6 != 0)); then continue; fi
    if ! why="$(kubectl get jobset "$1" -o "jsonpath=${jobset_jp}" 2>&1)"; then
      [[ "${why}" != *NotFound* ]] || die "The job $1 doesn't exist any more."
    elif IFS='|' read -r suspend state uid <<<"${why}" \
      && [[ -n "${state}" ]]; then
      die "The job $1 ended (${state}) before its program started."
    elif [[ "${suspend}" == true ]]; then
      why="$(kubectl get workloads.kueue.x-k8s.io \
        -l "kueue.x-k8s.io/job-uid=${uid}" -o "jsonpath=${kueue_jp}" \
        2>/dev/null)" || true
      why="waiting for Kueue to admit it${why:+: ${why}}"
    elif [[ -z "${pod}" ]]; then
      why="admitted by Kueue, waiting for its pods"
    else
      why="$(kubectl get "pod/${pod}" -o "jsonpath=${pod_jp}" 2>/dev/null)" \
        || true
      why="pod ${pod} is ${why%: }"
    fi
    printf '%(%T)T %s: %s\n' -1 "$1" "${why}" >&2
  done
}
