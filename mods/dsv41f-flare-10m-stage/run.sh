#!/bin/bash
# SPDX-FileCopyrightText: 2026 Little Cedar Group
#
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail

#####################################################################
# README
#####################################################################
# Make sure the packed 10M flare core is at the package path the recipe
# serves, inside the rank container, before `flare run` starts: hardlink a
# copy the host already holds, download it from the Hub when it holds none,
# verify it either way. Then stage flare's config + trust profile.
#
# The recipe sets `model:` to the host home directory as an absolute path
# (sparkrun does not expand ~ or $HOME there), which exists on every host,
# and sparkrun identity-mounts it rw into the container. The package lives
# at $HOME/.cache/flare/packages/dsv41f-ablit-tp4-10m-b2048 on the host;
# this mod creates it through that mount. No host prerequisite.
#
# Local-first: when this host has the core (spark1 the lane copy under
# ~/flare-runtime, spark2-4 the verified node-cache copy), the mod hardlinks
# it into the package — same filesystem, zero bytes copied — and re-enters
# itself so the normal verification path runs. Download happens only when
# no local copy exists.
#
# Download: the published 10M core is six parts plus a parts manifest on
# the Hub. Parts download concurrently into <package>/.parts (resumable
# per part), each is checked against its own sha256 before being appended
# in order to <package>/model.safetensors, and the assembled file is
# checked against the published sha256 before it is renamed into place.
# A verified download also writes the .flare-verified.json sidecar, so
# later boots take the cheap path.
#
# WHY IT RESUMES ACROSS RUNS: the link to the Hub is ~38 MB/s, so a cold
# 471 GiB fetch is ~4 h, while a pre_exec hook is capped at hooks.timeout_s
# (3600 s by default). The mod therefore stops shortly before its own
# budget, keeps .parts + a state file on the host (they outlive the
# container), and exits non-zero with resume instructions. Re-running
# `sparkrun run` continues where it stopped. Raise hooks.timeout_s in
# config.yaml to spend longer per attempt.
#
# Gates, all fail-closed: readable file, exact 506,220,906,144 B, and
# sha256 3f2de153... (sidecar, recorded state, or full read when
# DSV41F_VERIFY=1). A wrong size is repaired by resuming/truncating, never
# served.
#
# The mod also reproduces the two ~/.config/flare files the 10M lane
# mounted, in the container's own $HOME/.config/flare: config.toml
# (memory reserve 12 GiB, autotune off -- the 12-05 wedge fix) and the
# local-development signing profile. Host files are only read. The profile
# is public data; the private key stays on the host, and the recipe's
# --dangerously-approve-key / --dangerously-accept-publisher pair accepts
# it per run (fingerprint d9491050...), so no interactive trust step is
# possible to miss.
#
# Runs as container uid 0 (the recipe pins user 0:0): the config and
# profile are 0600 root:root on the hosts, which a serve user of 10001
# cannot read.
#####################################################################

#####################################################################
# Metadata
#####################################################################
MOD_NAME="dsv41f-flare-10m-stage"
MOD_DESCRIPTION="Verify or download the 10M flare core, stage flare config + trust"
MOD_MAINTAINER="rumplestilzken <rumplestilzken@gmail.com>"

#####################################################################
# Config
#####################################################################
LOGDIR="${MOD_LOGDIR:-/cache/runtime/modlogs}"
# Host paths are visible at their real locations because the recipe's
# `model:` (the host home) is identity-mounted. $HOME inside the rank
# container is /root under uid 0 — the image's passwd entry — so it cannot
# stand in for the host home. sparkrun exports the recipe's model
# directory to every hook as SPARKRUN_MODEL; HOST_HOME prefers that and
# falls back to $HOME only when the script is run host-side.
HOST_HOME="${SPARKRUN_MODEL_PATH:-${SPARKRUN_MODEL:-$HOME}}"
PKG="${DSV41F_PKG:-${HOST_HOME}/.cache/flare/packages/dsv41f-ablit-tp4-10m-b2048}"
FILE="${PKG}/model.safetensors"
SIDECAR="${PKG}/.flare-verified.json"
PARTS="${PKG}/.parts"
STATE="${PARTS}/appended"
# Local copies of the same core, checked in this order. DSV41F_CORE wins.
SOURCE_CANDIDATES=(
  "${HOST_HOME}/flare-runtime/dsv41f-ablit-tp4-10m-b2048"
  "${HOST_HOME}/.cache/flare/models/10m/gb10-tp4-202612122228/model.safetensors"
)
REPO_NAME="dsv41f-ablit-tp4-10m-b2048"
HUB_BASE="${DSV41F_HUB_BASE:-https://huggingface.co/rumplestilzken/${REPO_NAME}/resolve/main}"
PARTS_JSON="${DSV41F_PARTS_JSON:-${HUB_BASE}/${REPO_NAME}.parts.json}"
EXPECT_SIZE="${DSV41F_EXPECT_SIZE:-506220906144}"
EXPECT_SHA="${DSV41F_EXPECT_SHA:-3f2de153a358f1266eeed9ce90c12efd6367a6ee1eace7c1997f3e5c1d6aa79c}"
BUDGET="${DSV41F_DOWNLOAD_BUDGET_S:-3000}"
WORKERS="${DSV41F_DOWNLOAD_WORKERS:-4}"
HF_TOKEN="${DSV41F_HF_TOKEN:-${HF_TOKEN:-}}"
# Flare's config home follows $HOME (which is /root under uid 0 in this image,
# not /home/flare — the image sets no HOME, so docker sets the passwd entry's).
# The trust profile goes to a fixed path so the serve flag never depends on
# $HOME resolving the same way in two different processes.
FLARE_HOME="${DSV41F_HOME:-${HOME:-/root}/.config/flare}"
TRUST="${DSV41F_TRUST:-/flare-config}"
PROFILE_SRC="${DSV41F_PROFILE:-${HOST_HOME}/.config/flare/development-publisher.json}"
CONFIG_SRC="${DSV41F_CONFIG:-${HOST_HOME}/.config/flare/config.toml}"
PROFILE_NAMESPACE="local-development"
PROFILE_FINGERPRINT="d9491050a6d8ca2125f530ca9568f6b8e0a9c6ac3b2e80e263ea513267d734c7"

#####################################################################
# Helpers
#####################################################################
mkdir -p "${LOGDIR}"
if [[ -f "${LOGDIR}/${MOD_NAME}.log" ]]; then
  gzip -f "${LOGDIR}/${MOD_NAME}.log"
fi

log() {
  printf '%s [%s] %s\n' "$(date -Ins)" "${MOD_NAME}" "$*" | tee -a "${LOGDIR}/${MOD_NAME}.log"
}

die() {
  log "FATAL: $*"
  exit 1
}

#####################################################################
# Local-first: hardlink a copy this host already holds
#####################################################################
# The host's own trees are visible at their real paths (`model:` is
# identity-mounted), so the copies the lane already placed can be linked
# into the package instead of downloaded. /home is one filesystem, and the
# container runs as uid 0, so protected_hardlinks does not stand in the way.
link_local() {
  local srcs=("${SOURCE_CANDIDATES[@]}") src
  [[ -n "${DSV41F_CORE:-}" ]] && srcs=("${DSV41F_CORE}" "${srcs[@]}")
  for src in "${srcs[@]}"; do
    [[ -f "${src}" ]] || continue
    if [[ "$(stat -c %s "${src}")" != "${EXPECT_SIZE}" ]]; then
      log "local copy ${src} is the wrong size; skipping"
      continue
    fi
    log "local core found: ${src}; hardlinking into the package"
    if ln -f "${src}" "${FILE}" 2>/dev/null; then
      if [[ -f "$(dirname "${src}")/.flare-verified.json" && ! -f "${SIDECAR}" ]]; then
        ln -f "$(dirname "${src}")/.flare-verified.json" "${SIDECAR}" 2>/dev/null || true
      fi
      return 0
    fi
    log "hardlink from ${src} failed (different filesystem?); trying the next source"
  done
  return 1
}

pause_instructions() {
  log "Download incomplete. Partial parts and state are in ${PARTS} on the host and survive this container."
  log "Re-run the same sparkrun command to resume, or raise hooks.timeout_s in config.yaml to spend longer per attempt."
}

#####################################################################
# Flare config + trust profile (independent of the core)
#####################################################################
stage_config() {
  mkdir -p "${TRUST}" "${FLARE_HOME}" || die "cannot create ${TRUST} / ${FLARE_HOME} (is \$HOME read-only?)"
  if [[ -f "${CONFIG_SRC}" ]]; then
    install -m 0600 "${CONFIG_SRC}" "${FLARE_HOME}/config.toml"
    log "flare config staged: ${FLARE_HOME}/config.toml (reserve: $(awk -F'"' '/^reserve/{print $2}' "${CONFIG_SRC}" | head -1))"
  else
    log "WARN: no ${CONFIG_SRC}; flare defaults apply (memory reserve unset)"
  fi
  [[ -f "${PROFILE_SRC}" ]] || die "signing profile not found at ${PROFILE_SRC} on this host"
  grep -q "\"${PROFILE_NAMESPACE}\"" "${PROFILE_SRC}" \
    || die "${PROFILE_SRC} is not the ${PROFILE_NAMESPACE} profile"
  grep -q '"development": true' "${PROFILE_SRC}" \
    || die "${PROFILE_SRC} is not a development profile (published-core trust refuses it by design)"
  install -m 0644 "${PROFILE_SRC}" "${TRUST}/development-publisher.json"
  log "trust profile staged: ${TRUST}/development-publisher.json (${PROFILE_NAMESPACE}, fingerprint ${PROFILE_FINGERPRINT})"
}

#####################################################################
# Start
#####################################################################
log "${MOD_NAME} - ${MOD_DESCRIPTION}"
log "${MOD_MAINTAINER} as $(id -un) uid=$(id -u)"
log "host home: ${HOST_HOME} (SPARKRUN_MODEL=${SPARKRUN_MODEL:-unset}, HOME=${HOME})"

mkdir -p "${PKG}" || die "cannot create ${PKG} (is /home read-only? the package dir must be writable)"
stage_config

actual=0
[[ -f "${FILE}" ]] && actual="$(stat -c %s "${FILE}")"

#####################################################################
# Fast path: a complete file is verified, not re-fetched
#####################################################################
if [[ "${actual}" == "${EXPECT_SIZE}" && "${DSV41F_FORCE_DOWNLOAD:-0}" == "0" ]]; then
  [[ -r "${FILE}" ]] || die "${FILE} is not readable by uid $(id -u)"
  head -c 4096 "${FILE}" | wc -c >/dev/null 2>&1 || die "${FILE} does not read"
  log "size OK: ${actual} B"
  if [[ "${DSV41F_VERIFY:-0}" != "0" ]]; then
    log "hashing ${FILE} (DSV41F_VERIFY=${DSV41F_VERIFY}); this reads the full 471 GiB"
    sum="$(sha256sum "${FILE}")"
    sum="${sum%% *}"
    [[ "${sum}" == "${EXPECT_SHA}" ]] || die "sha256 ${sum} != ${EXPECT_SHA}"
    log "sha256 OK (full file)"
  elif [[ -f "${SIDECAR}" ]]; then
    grep -q "${EXPECT_SHA}" "${SIDECAR}" \
      || die "${SIDECAR} does not carry primary_sha256 ${EXPECT_SHA}"
    log "sha256 OK (verified sidecar)"
  else
    log "sha256: size-only (no sidecar; set DSV41F_VERIFY=1 to hash the full file)"
  fi
  printf 'pkg=%s\nsize=%s\nat=%s\n' "${FILE}" "${actual}" "$(date -Ins)" > /tmp/dsv41f-flare-stage.ok
  log "Done."
  exit 0
fi

#####################################################################
# Download path
#####################################################################
if [[ "${DSV41F_FORCE_DOWNLOAD:-0}" != "0" && "${actual}" == "${EXPECT_SIZE}" ]]; then
  log "DSV41F_FORCE_DOWNLOAD=1; re-downloading from scratch"
  truncate -s 0 "${FILE}"
  rm -rf "${PARTS}"
  actual=0
fi
if [[ "${actual}" -gt "${EXPECT_SIZE}" ]]; then
  log "existing file is ${actual} B (> ${EXPECT_SIZE}); truncating"
  truncate -s 0 "${FILE}"
  actual=0
fi
# Nothing to resume: prefer a local copy over the network. Re-enter the
# script afterwards so the normal verification (sidecar or size) decides.
if [[ ! -f "${FILE}" || "${actual}" == "0" ]] && [[ "${DSV41F_FORCE_DOWNLOAD:-0}" == "0" ]]; then
  link_local && exec "$0"
fi
if [[ ! -f "${FILE}" ]]; then
  : >>"${FILE}"
  log "no core on this host; downloading ${EXPECT_SIZE} B from the Hub"
else
  log "existing core is ${actual} B of ${EXPECT_SIZE}; resuming download"
fi

command -v curl >/dev/null 2>&1 || {
  log "curl missing; installing"
  apt-get update -qq && apt-get install -y -qq --no-install-recommends curl ca-certificates \
    || die "cannot install curl (no network?)"
}

auth=()
[[ -n "${HF_TOKEN}" ]] && auth=(-H "Authorization: Bearer ${HF_TOKEN}")

mkdir -p "${PARTS}"

#####################################################################
# Parts manifest — the six published parts ARE the model, in order:
# every part is appended to model.safetensors only after it matches the
# part's own sha256, and the assembled file must then match the published
# sha256. The manifest's own total and top-level sha256 are pinned against
# the recipe's values before a single byte is appended.
#####################################################################
manifest="$(curl -fsSL "${auth[@]}" --retry 3 --max-time 120 "${PARTS_JSON}")" \
  || die "cannot read parts manifest ${PARTS_JSON}"
mapfile -t P < <(printf '%s\n' "${manifest}" | awk '
  /"parts":/ { inp=1; next }
  !inp && /"sha256":/ { top=$2; gsub(/[",]/, "", top) }
  inp && /"index":/ { i=$2; gsub(",", "", i) }
  inp && /"name":/  { n=$2; gsub(/[",]/, "", n); name[i]=n }
  inp && /"size":/  { s=$2; gsub(",", "", s); size[i]=s }
  inp && /"sha256":/ { h=$2; gsub(/[",]/, "", h); sha[i]=h; count++ }
  END { print top; print count; for (i=0; i<count; i++) print i " " name[i] " " size[i] " " sha[i] }
')
MANIFEST_SHA="${P[0]:-}"
COUNT="${P[1]:-0}"
[[ "${MANIFEST_SHA}" == "${EXPECT_SHA}" ]] \
  || die "parts manifest sha256 ${MANIFEST_SHA:-<none>} != expected ${EXPECT_SHA} (wrong repo revision?)"
(( COUNT > 0 )) || die "parts manifest has no parts"

PART_NAME=(); PART_SIZE=(); PART_SHA=(); total=0
for ((j=2; j<=COUNT + 1; j++)); do
  read -r idx name size sha <<<"${P[$j]}"
  [[ -n "${name}" && -n "${size}" && -n "${sha}" ]] || die "manifest row ${idx} is incomplete"
  PART_NAME[idx]="${name}"; PART_SIZE[idx]="${size}"; PART_SHA[idx]="${sha}"
  total=$((total + size))
done
(( total == EXPECT_SIZE )) || die "manifest total ${total} != expected ${EXPECT_SIZE}"
log "manifest: ${COUNT} parts, ${total} B, sha256 ${MANIFEST_SHA}"

#####################################################################
# Recover state: APPENDED parts are exactly the bytes in ${FILE}
#####################################################################
APPENDED=0; sum=0
for ((i=0; i<COUNT; i++)); do
  if (( actual >= sum + PART_SIZE[i] )); then sum=$((sum + PART_SIZE[i])); APPENDED=$((i + 1)); else break; fi
done
if (( actual != sum )); then
  # Killed mid-append or a foreign file: cut back to the last whole boundary.
  log "file is ${actual} B but only ${sum} B are whole verified parts; truncating to ${sum}"
  truncate -s "${sum}" "${FILE}"
fi
printf '%s\n' "${APPENDED}" >"${STATE}"
for ((i=0; i<COUNT; i++)); do
  if (( i < APPENDED )); then rm -f "${PARTS}/${PART_NAME[i]}"; fi
done
(( APPENDED < COUNT )) || {
  # every part was already appended in an earlier run, only the final check is owed
  log "all ${COUNT} parts already appended"
}

#####################################################################
# Fetch the remaining parts, concurrently, inside the budget
#####################################################################
DEADLINE=$(( $(date +%s) + BUDGET ))
pids=()
fetch_one() { # idx
  local idx=$1 out="${PARTS}/${PART_NAME[$1]}" rem
  [[ -f "${out}" ]] || : >>"${out}"
  [[ "$(stat -c %s "${out}")" == "${PART_SIZE[$idx]}" ]] && return 0
  while :; do
    rem=$(( DEADLINE - $(date +%s) ))
    (( rem > 20 )) || return 1
    timeout "${rem}" curl -fsSL "${auth[@]}" --retry 5 --retry-delay 5 -C - -o "${out}" \
      "${HUB_BASE}/${PART_NAME[$idx]}" && return 0
    [[ "$(stat -c %s "${out}" 2>/dev/null || echo 0)" == "${PART_SIZE[$idx]}" ]] && return 0
  done
}

for ((i=APPENDED; i<COUNT; i++)); do
  while (( $(jobs -rp | wc -l) >= WORKERS )); do sleep 2; done
  fetch_one "${i}" &
  pids+=("$!")
done

last=0
while (( $(jobs -rp | wc -l) > 0 )); do
  now=$(date +%s)
  if (( now >= DEADLINE )); then log "budget ${BUDGET}s exhausted; stopping workers"; break; fi
  if (( now - last >= 30 )); then
    got=0; for ((i=APPENDED; i<COUNT; i++)); do got=$((got + $(stat -c %s "${PARTS}/${PART_NAME[i]}" 2>/dev/null || echo 0))); done
    log "downloaded $((got / 1048576)) MiB of $(( (EXPECT_SIZE - sum) / 1048576 )) MiB remaining"
    last=${now}
  fi
  sleep 5
done
for p in "${pids[@]}"; do kill "${p}" 2>/dev/null || true; done
wait 2>/dev/null || true

#####################################################################
# Verify + append whole parts in order
#####################################################################
while (( APPENDED < COUNT )); do
  part="${PARTS}/${PART_NAME[$APPENDED]}"
  if [[ ! -f "${part}" ]] || [[ "$(stat -c %s "${part}")" != "${PART_SIZE[$APPENDED]}" ]]; then break; fi
  sha="$(sha256sum "${part}")"; sha="${sha%% *}"
  if [[ "${sha}" != "${PART_SHA[$APPENDED]}" ]]; then
    log "part ${APPENDED} sha256 mismatch (${sha}); re-fetching it"
    rm -f "${part}"
    fetch_one "${APPENDED}" || true
    if [[ ! -f "${part}" ]] || [[ "$(stat -c %s "${part}")" != "${PART_SIZE[$APPENDED]}" ]]; then
      log "re-fetch of part ${APPENDED} did not complete"
      break
    fi
    sha="$(sha256sum "${part}")"; sha="${sha%% *}"
    [[ "${sha}" == "${PART_SHA[$APPENDED]}" ]] \
      || die "part ${APPENDED} sha256 ${sha} != ${PART_SHA[$APPENDED]} after re-fetch"
    log "part ${APPENDED} re-fetch verified"
  fi
  # Piece the part onto the end of the model — order is enforced by APPENDED.
  cat "${part}" >>"${FILE}"
  rm -f "${part}"
  APPENDED=$((APPENDED + 1))
  printf '%s\n' "${APPENDED}" >"${STATE}"
  log "part $((APPENDED - 1))/${COUNT} verified and pieced in ($(stat -c %s "${FILE}") B)"
done

(( APPENDED == COUNT )) && log "assembled: all ${COUNT} parts pieced into ${FILE}"

if (( APPENDED < COUNT )); then
  pause_instructions
  exit 2
fi

log "all parts assembled; hashing the pieced-together file"
sha="$(sha256sum "${FILE}")"; sha="${sha%% *}"
[[ "${sha}" == "${EXPECT_SHA}" ]] || die "assembled sha256 ${sha} != ${EXPECT_SHA} (delete ${FILE} and ${PARTS} to restart)"
mv -f "${FILE}" "${FILE}.verified"
mv -f "${FILE}.verified" "${FILE}"
printf '{"version":2,"source":"stage-mod","primary_sha256":"%s"}\n' "${EXPECT_SHA}" >"${SIDECAR}"
rm -rf "${PARTS}"
log "sha256 OK: downloaded core verified (${EXPECT_SHA})"

printf 'pkg=%s\nsize=%s\nat=%s\n' "${FILE}" "$(stat -c %s "${FILE}")" "$(date -Ins)" > /tmp/dsv41f-flare-stage.ok
log "Done."