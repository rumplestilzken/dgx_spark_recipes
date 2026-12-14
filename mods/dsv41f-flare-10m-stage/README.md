# dsv41f-flare-10m-stage

Makes sure the 10M flare core is on the host before serve: verifies it when
present, downloads it from the Hub when not. Also stages flare's
`config.toml` and local-development trust profile inside the rank container.
Companion to
`recipes/4xSwitch/rumplestilzken--DeepSeek-V4.1-Flash-1017-abliterated-flare-10m.yaml`.

## Why this exists

The core is 471 GiB and normally already exists on every Spark at a
rank-specific path, but sparkrun needs one absolute `model:` directory per
host and does not follow per-rank paths. The recipe's only host prerequisite
is therefore `sudo install -d $HOME$/flare/packages/dsv41f-ablit-tp4-10m-b2048`;
the runtime identity-mounts that directory into the container, and this mod
fills or checks it:

- **present, right size** → verified (readable probe, exact
  `506,220,906,144` B, sha256 from the sidecar or the full file under
  `DSV41F_VERIFY=1`), never re-fetched
- **absent or short** → downloaded from
  `rumplestilzken/dsv41f-ablit-tp4-10m-b2048`

Download is the Hub's published six-part split: the parts ARE the model, and
the mod pieces them together. Parts stream concurrently into
`<package>/.parts` and resume per part; the manifest's total size and
top-level sha256 are pinned against the recipe's values before any byte
moves, each part is checked against its own sha256 before being appended in
order to `model.safetensors`, and the fully assembled file is checked against
the published sha256 before it is renamed into place. A verified download
writes the `.flare-verified.json` sidecar, so later boots take the cheap path.
A part that fails its hash is deleted and re-fetched once; one that still
fails after that stops the launch.

The mod also reproduces the two `$HOME/.config/flare` files the 10M lane mounted,
in the container's own `$HOME/.config/flare`: `config.toml` (memory reserve
12 GiB, autotune off — the 12-05 wedge fix) and the local-development
publisher profile. Both host files are `0600 root:root`, which is why the
recipe pins `user: "0:0"`; a serve user of 10001 can read neither them nor
write `$HOME`. The recipe passes the profile with `--publisher-keys` plus the
exact `--dangerously-approve-key` / `--dangerously-accept-publisher` pair, so
nothing is prompted inside a container.

## Budget and resume

A pre_exec hook is capped at `hooks.timeout_s` (3600 s default) and the Hub
link measures ~38 MB/s here, so a cold 471 GiB fetch cannot finish in one
hook. The mod keeps a `DSV41F_DOWNLOAD_BUDGET_S` budget (default 3000 s,
leaving room for part hashes and appends), stops before it, leaves `.parts`
and a state file on the host (they outlive the container), and exits 2 with
resume instructions. Re-run `sparkrun run` to continue; raise
`hooks.timeout_s` in `config.yaml` to spend longer per attempt. A file cut
short by an interrupted append is truncated back to the last whole verified
part on the next run — an unverified byte range is never served.

## Overrides

| var | meaning |
|---|---|
| `DSV41F_PKG` | package directory (default `$HOME/.cache/flare/packages/dsv41f-ablit-tp4-10m-b2048`; `$HOME` means the host home from sparkrun's `SPARKRUN_MODEL`, not the container's `/root`) |
| `DSV41F_VERIFY=1` | hash the full 471 GiB before serving a present file |
| `DSV41F_FORCE_DOWNLOAD=1` | re-download from scratch even when a complete file exists |
| `DSV41F_DOWNLOAD_BUDGET_S` | seconds this attempt may spend downloading (default 3000) |
| `DSV41F_DOWNLOAD_WORKERS` | concurrent part downloads (default 4) |
| `DSV41F_HF_TOKEN` | bearer token for a private Hub repo (public default) |
| `DSV41F_HOME` | config/trust home (default `$HOME/.config/flare`) |

Logs: `/cache/runtime/modlogs/dsv41f-flare-10m-stage.log`; a stage marker is
left at `/tmp/dsv41f-flare-stage.ok` for the guard's forensics.

## Verified

2026-12-14, real containers on spark1: a synthetic three-part repo over
`file://` exercised the whole path — cold download, required interruption at
the budget, resume from `.parts`, truncation back to the last verified part
after a mid-append cut, per-part hash enforcement with re-fetch, final sha256,
sidecar write, and the no-network fast path on the next boot. The real HF
manifest parses and streams (4 workers, ~3.1 GB in 75 s, resume state 0). The
real 10M file itself was exercised before via the direct-host source path,
and `flare run` accepted the staged profile and reached `Wait for
tensor-parallel hosts`.

2026-12-14, the real sparkrun boot on all four Sparks (sparkrun
0.4.4-alpha+g65f2d32, flare plugin 0.1.0): spark1 hardlinked its lane copy
(size-only path, no sidecar at the source), spark2-4 took the verified-sidecar
fast path, and all four reached `Done.` before serve. `flare run` came up
HTTP-ready in 30.6 s from container start, guards armed on every rank, and
chat inference answered on rank 0.