#!/bin/bash
# SPDX-FileCopyrightText: 2026 Little Cedar Group
#
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# dsv41f-flare-10m-guard watcher. Started by run.sh inside the rank
# container; never started directly.
#
# One job: keep a 10M prefill from walking this host into a reset. The
# 10M core rides the host-memory line -- the success run bottomed out at
# 23.2 GiB MemAvailable, but an 8 GiB floor cut a true 10M prefill at
# 8.7-9.7M tokens and 6 GiB is the verified-clearing floor. Thermal is
# the second edge: ACPI throttles at 93-95 C and the success run peaked
# at 91 C on rank 0.
#
# On a trip this signals THIS rank with SIGTERM (SIGKILL after the grace
# period). Peers end because they lose this rank; the container stays up
# and the log/forensics survive for the autopsy. It fires once, then only
# samples until the container is replaced.
#
# Sampling is /proc + /sys only. The serving image is debian-slim with no
# procps and no CUDA tools: no pgrep, no ps, no nvidia-smi. GPU edge temp
# is ~20 C below the ACPI zone that actually throttles, so the ACPI zones
# are what get watched.
set -u

GUARD_DIR=${DSV41F_GUARD_DIR:-/cache/runtime/guard}
INTERVAL=${DSV41F_GUARD_INTERVAL:-2}
FLOOR_GIB=${DSV41F_GUARD_FLOOR_GIB:-6}
FLOOR_SAMPLES=${DSV41F_GUARD_FLOOR_SAMPLES:-2}
TEMP_C=${DSV41F_GUARD_TEMP_C:-95}
TEMP_SAMPLES=${DSV41F_GUARD_TEMP_SAMPLES:-3}
GRACE_S=${DSV41F_GUARD_GRACE_S:-10}
LOG=${GUARD_DIR}/guard.log
MARK=${GUARD_DIR}/TRIPPED

mkdir -p "${GUARD_DIR}/forensics"
stamp() { date -Ins; }
log() { printf '%s %s\n' "$(stamp)" "$*" >>"${LOG}"; sync -d "${LOG}" 2>/dev/null; }

ranks() { # pids of the flare rank process in THIS container
  local p c cmd
  for p in /proc/[0-9]*; do
    [[ -r ${p}/comm && -r ${p}/cmdline ]] || continue
    read -r c <"${p}/comm" 2>/dev/null || continue
    [[ ${c} == flare ]] || continue
    cmd=$(tr '\0' ' ' <"${p}/cmdline" 2>/dev/null) || continue
    [[ ${cmd} == *" run "* && ${cmd} == *"--rank "* ]] && printf '%s\n' "${p#/proc/}"
  done
}

avail_kib() {
  local a
  a=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo 2>/dev/null)
  printf '%s\n' "${a:-0}"
}

hottest_c() {
  local z t max=0
  for z in /sys/class/thermal/thermal_zone*/temp; do
    t=$(cat "${z}" 2>/dev/null) || continue
    t=$(( t / 1000 ))
    (( t > max )) && max=${t}
  done
  printf '%s\n' "${max}"
}

trip() { # trip REASON DETAIL
  local reason=$1 detail=$2 ts dir p left="" t0 r
  r=$(ranks | tr '\n' ' ')
  r=${r% }
  armed=0
  ts=$(date -u +%Y%m%dT%H%M%SZ)
  dir=${GUARD_DIR}/forensics/${ts}-${reason}
  mkdir -p "${dir}"
  printf '%s %s %s\n' "${ts}" "${reason}" "${detail}" >"${MARK}"
  log "TRIP ${reason}: ${detail} | SIGTERM to rank pid(s) ${r:-none}; container stays up; forensics ${dir}"
  cat /proc/meminfo >"${dir}/meminfo" 2>&1
  for z in /sys/class/thermal/thermal_zone*/temp; do
    printf '%s %s\n' "${z}" "$(cat "${z}" 2>/dev/null)"
  done >"${dir}/thermal" 2>&1
  for p in ${r}; do
    { cat "/proc/${p}/status" 2>/dev/null
      echo "--- wchan: $(cat "/proc/${p}/wchan" 2>/dev/null)"
      echo "--- cmdline: $(tr '\0' ' ' <"/proc/${p}/cmdline" 2>/dev/null)"
    } >"${dir}/rank-${p}.txt" 2>&1
  done
  tail -n 300 "${LOG}" >"${dir}/samples.txt" 2>/dev/null
  [[ -f /tmp/dsv41f-flare-stage.ok ]] && cp /tmp/dsv41f-flare-stage.ok "${dir}/stage.ok" 2>/dev/null
  sync
  # shellcheck disable=SC2086
  kill -TERM ${r} 2>/dev/null
  t0=$SECONDS
  while (( SECONDS - t0 < GRACE_S )); do
    left=$(ranks | tr '\n' ' ')
    [[ -z ${left// /} ]] && break
    sleep 0.5
  done
  if [[ -n ${left// /} ]]; then
    log "rank pid(s) ${left} alive after ${GRACE_S}s: SIGKILL"
    # shellcheck disable=SC2086
    kill -KILL ${left} 2>/dev/null
  else
    log "dive-out complete in $((SECONDS - t0))s; no rank left in this container"
  fi
}

armed=1
if [[ -s ${MARK} ]]; then
  armed=0
  log "previous trip not acknowledged ($(cat "${MARK}")); sampling only"
fi
log "guard start uid=$(id -u) armed=${armed} floor=${FLOOR_GIB}GiB/${FLOOR_SAMPLES}x temp=${TEMP_C}C/${TEMP_SAMPLES}x grace=${GRACE_S}s interval=${INTERVAL}s"

low=0 hot=0 tick=0
while :; do
  avail=$(avail_kib)
  tmax=$(hottest_c)
  ranklist=$(ranks | tr '\n' ' ')
  ranklist=${ranklist% }
  if (( tick % 15 == 0 )); then
    log "avail=$((avail / 1024))M tmax=${tmax}C ranks=${ranklist:-none} armed=${armed}"
  fi
  if (( armed )) && [[ -n ${ranklist} ]]; then
    if (( avail <= FLOOR_GIB * 1048576 )); then low=$((low + 1)); else low=0; fi
    if (( tmax >= TEMP_C )); then hot=$((hot + 1)); else hot=0; fi
    if (( low >= FLOOR_SAMPLES )); then
      trip mem "MemAvailable $((avail / 1024)) MiB <= ${FLOOR_GIB} GiB for ${low} samples"
    elif (( hot >= TEMP_SAMPLES )); then
      trip thermal "hottest ACPI zone ${tmax} C >= ${TEMP_C} C for ${hot} samples"
    fi
  else
    low=0 hot=0
  fi
  tick=$((tick + 1))
  sleep "${INTERVAL}"
done