#!/bin/bash
# SPDX-FileCopyrightText: 2026 Little Cedar Group
#
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail

#####################################################################
# README
#####################################################################
# Start the 10M rank guard. Sparkrun has no equivalent of the lane's
# hf-guard, and the 10M window rides the host-memory line: an 8 GiB
# MemAvailable floor cut a true 10M prefill at 8.7-9.7M tokens on
# 2026-12-12; 6 GiB cleared the 12-13 cold single. ACPI throttles at
# 93-95 C; the successful run peaked at 91 C.
#
# guard.sh (this directory) samples /proc/meminfo and the ACPI thermal
# zones and SIGTERMs the local rank on 6 GiB x2 samples or 95 C x3
# samples, with a 10 s grace before SIGKILL. It fires once; the
# container and its logs stay up for the autopsy. Defaults are the
# lane's own (conf/lane.10m.env), overridable per run:
#
#   DSV41F_GUARD=0                 disable the watcher entirely
#   DSV41F_GUARD_FLOOR_GIB=6       MemAvailable floor
#   DSV41F_GUARD_TEMP_C=95         hottest ACPI zone ceiling
#   DSV41F_GUARD_INTERVAL=2        sample period, seconds
#
# The watcher is detached with setsid, all fds on the log, so the
# pre_exec hook returns immediately and `flare run` is never delayed.
#####################################################################

MOD_NAME="dsv41f-flare-10m-guard"
MOD_DESCRIPTION="Host-memory/thermal watchdog for the 10M rank"
MOD_MAINTAINER="rumplestilzken <rumplestilzken@gmail.com>"

LOGDIR="${MOD_LOGDIR:-/cache/runtime/modlogs}"
GUARD_DIR="${DSV41F_GUARD_DIR:-/cache/runtime/guard}"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDFILE=/tmp/.dsv41f-flare-guard.pid

mkdir -p "${LOGDIR}" "${GUARD_DIR}"
if [[ -f "${LOGDIR}/${MOD_NAME}.log" ]]; then
  gzip -f "${LOGDIR}/${MOD_NAME}.log"
fi

log() {
  printf '%s [%s] %s\n' "$(date -Ins)" "${MOD_NAME}" "$*" | tee -a "${LOGDIR}/${MOD_NAME}.log"
}

log "${MOD_NAME} - ${MOD_DESCRIPTION}"
log "${MOD_MAINTAINER} as $(id -un) uid=$(id -u)"

if [[ "${DSV41F_GUARD:-1}" == "0" ]]; then
  log "DSV41F_GUARD=0; watcher disabled"
  exit 0
fi

if [[ -s ${PIDFILE} ]] && kill -0 "$(cat "${PIDFILE}")" 2>/dev/null; then
  log "watcher already running as pid $(cat "${PIDFILE}")"
  exit 0
fi

setsid bash "${MOD_DIR}/guard.sh" </dev/null >>"${GUARD_DIR}/guard.out" 2>&1 &
printf '%s\n' "$!" >"${PIDFILE}"
sleep 0.2
kill -0 "$(cat "${PIDFILE}")" 2>/dev/null || {
  log "FATAL: watcher did not survive startup; see ${GUARD_DIR}/guard.out"
  exit 1
}
log "watcher started pid $(cat "${PIDFILE}") -> ${GUARD_DIR}/guard.log"
log "Done."