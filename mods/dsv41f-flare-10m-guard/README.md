# dsv41f-flare-10m-guard

Per-rank memory/thermal watchdog for the 10M flare core. Runs inside the rank
container from `pre_exec`; `guard.sh` detaches with `setsid` so the hook
returns immediately and `flare run` is never delayed.

## Why

The 10M window rides the host-memory line. On 2026-12-12 an 8 GiB
MemAvailable floor SIGTERMed a true 10M prefill at 8.7-9.7M tokens; 6 GiB is
the floor that cleared, and the 2026-12-13 cold single bottomed out at
23.2 GiB with a 91 °C peak (ACPI throttles at 93-95 C). The lane had
`hf-guard` for this; sparkrun has no equivalent.

## Behaviour

Samples every 2 s (probe: `/proc/meminfo` + `/sys/class/thermal/thermal_zone*`):

- **mem** — SIGTERM after 2 consecutive samples at `MemAvailable <= 6 GiB`
- **thermal** — SIGTERM after 3 consecutive samples with the hottest ACPI zone
  `>= 95 C`

On a trip: forensics to `/cache/runtime/guard/forensics/<ts>-<reason>/`
(meminfo, thermal zones, per-rank status/wchan/cmdline, sample tail, stage
marker), SIGTERM to this rank only, 10 s grace, then SIGKILL. Peers end because
they lose this rank; the container stays up and the log survives. It fires
once, then only samples until the container is replaced.

Only the local rank is signalled — sparkrun's teardown remains the normal stop
path. GPU edge temp is ~20 °C below the ACPI zone that actually throttles, so
the zones are what get watched. No `dmesg`/kernel-line watch: the serving image
has no procps and a rootless container has no CAP_SYSLOG.

## Knobs

| var | default | meaning |
|---|---|---|
| `DSV41F_GUARD=0` | `1` | disable the watcher |
| `DSV41F_GUARD_FLOOR_GIB` | `6` | MemAvailable floor |
| `DSV41F_GUARD_FLOOR_SAMPLES` | `2` | consecutive low samples |
| `DSV41F_GUARD_TEMP_C` | `95` | hottest-zone ceiling |
| `DSV41F_GUARD_TEMP_SAMPLES` | `3` | consecutive hot samples |
| `DSV41F_GUARD_INTERVAL` | `2` | sample period, seconds |
| `DSV41F_GUARD_GRACE_S` | `10` | SIGTERM→SIGKILL grace |

## Verified

2026-12-14, spark1 in a real container under the recipe's `user: "0:0"` with a
live `flare run … --rank 0` and an artificially huge floor: the watcher found
pid 55, tripped on the second low sample, wrote forensics (`rank-55.txt`
included), and the rank was gone within the same second
(`dive-out complete in 0s; no rank left in this container`). A control run with
no `flare` process sampled at `ranks=none` and did not trip.

2026-12-14, first full recipe boot: the watcher armed on all four ranks and
stayed quiet — hosts settled at ~32 GiB MemAvailable, hottest zone 47-54 C,
`armed=1` through the load.