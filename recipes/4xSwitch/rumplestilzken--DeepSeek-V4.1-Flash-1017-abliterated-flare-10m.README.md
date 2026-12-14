# rumplestilzken--DeepSeek-V4.1-Flash-1017-abliterated-flare-10m

Serves the abliterated DeepSeek-V4.1-Flash 1017 pack at its full
**10,485,760-token window** on four DGX Sparks through
[sparkrun](https://github.com/spark-arena/sparkrun) and the flare runtime,
from the packed core published as
[`rumplestilzken/dsv41f-ablit-tp4-10m-b2048`](https://huggingface.co/rumplestilzken/dsv41f-ablit-tp4-10m-b2048).

This file is the operator-facing companion to
`rumplestilzken--DeepSeek-V4.1-Flash-1017-abliterated-flare-10m.yaml`. The
recipe carries the full contract in its header comments; this README covers
what it serves, how to launch it, what was verified, and what still does not
work.

## What it serves

| | |
|---|---|
| Runtime | flare, TP4 across 4 hosts, one turn at a time (`max_num_seqs: 1`) |
| Context | 10,485,760 tokens; prefill chunk 2,048; concurrency 1 |
| Core | `rumplestilzken/dsv41f-ablit-tp4-10m-b2048`, revision `e525f312039be19133964b87f3c5b5a8282746d9` |
| Core size | 506,220,906,144 B (471.45 GiB) |
| Core sha256 | `3f2de153a358f1266eeed9ce90c12efd6367a6ee1eace7c1997f3e5c1d6aa79c` |
| Signature | local-development publisher, fingerprint `d9491050…d734c7` (development key, accepted per run) |
| Served name | `DeepSeek-V4.1-Flash` |
| KV | paged MLA latent, 3,560 B/token over the TP4 group (890 B/rank); 34.77 GiB at full window |
| Export contract | YaRN ×160 carried in the export's config, MTP draft 7, Engram tables on disk, CSF expert-scale compression |
| Transport | one RoCE rail, `rocep1s0f1` (fabric A; the multi-rail collective has never completed on this driver) |

### Memory plan (estimate; the runtime verifies)

| | per GPU |
|---|---|
| Weights | 71.2 GiB (284.8 GiB nvfp4 over TP4) |
| KV demand | 34.8 GiB (replicated per rank) |
| Budget | 109.5 GiB (121.7 GiB × 90%) |
| Spare | 3.6 GiB |
| Fit | yes |

## How to run

Prerequisites: sparkrun ≥ 0.4.4 with the flare plugin, and the `switch`
cluster (10.0.0.133–136, 4 × GB10, driver 595.71.05).

```bash
# once per sparkrun install
sparkrun plugins add https://github.com/spark-arena/sparkrun-flare --enable

# once per checkout — writes the gitignored per-user local entry
bin/bootstrap-local-recipe

# dry run, then launch
sparkrun run recipes/4xSwitch/local-model.yaml --cluster switch --trust -n
sparkrun run recipes/4xSwitch/local-model.yaml --cluster switch --trust
```

`local-model.yaml` includes this recipe and overrides only what is
machine-local: `model:` becomes the invoking user's home — the package root
that `package_filename` hangs off — and the one-rail volume source becomes the
concrete `$HOME` path. Everything else, including the Hub id, is inherited.
The recipe header documents why the base file cannot be launched directly.

No local entry wanted? `bin/run-recipe <this-recipe.yaml> --cluster switch
--trust` renders the same values into a throwaway copy in the same directory.

`--trust` covers three separate gates: an untrusted registry recipe, host-path
mounts, and mods (`cap_add`).

Base URL once up: `http://10.0.0.133:8000/v1`, model `DeepSeek-V4.1-Flash`,
`max_model_len` 10,485,760.

## What happens on launch

1. **Stage mod** (`mods/dsv41f-flare-10m-stage`) verifies the 471 GiB core on
   each host. Present and right-sized → serve (sidecar sha256 unless
   `DSV41F_VERIFY=1`). Absent → anonymous download of the Hub's
   six-part split, resumable per part, with the manifest total and top-level
   sha256 pinned before any byte moves; a wrong-sized or half-pieced file is
   repaired, never served. It also stages flare's `config.toml` (12 GiB
   reserve, autotune off) and the local-development trust profile into the
   container's own `$HOME`.
2. **Guard mod** (`mods/dsv41f-flare-10m-guard`) runs a per-rank watcher:
   SIGTERM when MemAvailable ≤ 6 GiB twice or the hottest ACPI zone reaches
   95 °C three times in a row, 10 s grace, forensics under
   `/cache/runtime/guard/forensics/`. 6 GiB is the verified floor — an 8 GiB
   floor SIGTERMs a true 10M prefill at 8.7–9.7M tokens.
3. **Serve**: `flare run $HOME/.cache/flare/packages/dsv41f-ablit-tp4-10m-b2048/model.safetensors`
   with `--max-concurrency 1 --memory-limit=-16G --kv-cache-limit context
   --mtp-draft-tokens 7 --embedding-table-storage disk
   --embedding-table-cache-size 1G`, the dev profile via `--publisher-keys`
   plus the two explicit acceptance flags, one rail through the
   `infiniband` overlay.

Readiness: endpoint ready ≈30 s after container start on the warm path; the
recipe allows `port_timeout_s: 7200` / `health_timeout_s: 3600` for a cold
engine (the orbit lane measured ≈13 min to engine-ready).

## Verified 2026-12-14 (sparkrun path)

| Check | Result |
|---|---|
| Endpoint boots | six successful boots; HTTP-ready 30.07–30.67 s (launch totals 56.9–57.9 s on the recorded runs) |
| Chat completions | `READY`, `HOME`, `LOCALIZED-OK`, `HUB-ID-OK`, `LOCAL-ENTRY-OK` — all `finish_reason: stop` |
| `/v1/models` | `DeepSeek-V4.1-Flash`, root `10m`, `max_model_len` 10,485,760 |
| Mounts | model root identity-mounted; one-rail overlay at `/sys/class/infiniband`; HF cache |
| Guards | armed on all four ranks, no trip; MemAvailable ≈32.0–32.3 GiB/host idle, 47–54 °C |
| Stage mod | `host home: /home/nick (SPARKRUN_MODEL=/home/nick, HOME=/root)`, size-only or sidecar path |

From the orbit lane, 2026-12-13 (not through this recipe): a single
10,350,539-token prompt with needle `ZQ7-L952EU` at line 184,819 of 369,640 —
needle hit, first token 10,690 s, 610 tokens out at 41.0 tok/s, spark1 91 °C.
**No full-window single has been issued through the sparkrun path yet** —
that is the remaining qualification.

## Knobs

Environment (recipe `env:`, override with `-o env.KEY=value`):

| var | default | meaning |
|---|---|---|
| `DSV41F_GUARD` | `1` | run the per-rank watchdog |
| `DSV41F_GUARD_FLOOR_GIB` | `6` | MemAvailable floor |
| `DSV41F_GUARD_TEMP_C` | `95` | hottest-zone ceiling |
| `B12X_ROCE_HCA` | `rocep1s0f1` | preparation-side HCA pin (harmless at serve) |

Stage mod overrides (`DSV41F_PKG`, `DSV41F_VERIFY`, `DSV41F_FORCE_DOWNLOAD`,
`DSV41F_DOWNLOAD_BUDGET_S`, `DSV41F_DOWNLOAD_WORKERS`, `DSV41F_HF_TOKEN`,
`DSV41F_HOME`) and guard internals are documented in the two mod READMEs.

Serving defaults live in the recipe (`defaults:`): `max_num_seqs: 1`,
`kv_cache_limit: context`, `memory_limit: "-16G"`, `mtp_draft_tokens: 7`,
`embedding_table_storage: disk`, `embedding_table_cache_size: 1G`.

A cold download is ≈471 GiB at a measured ≈38 MB/s (≈4 h); a pre_exec hook is
capped at `hooks.timeout_s` (3600 s), so raise it in `config.yaml` or simply
re-run — the stage mod exits with resume instructions and picks up where it
left off.

## Files

| path | role |
|---|---|
| `rumplestilzken--DeepSeek-V4.1-Flash-1017-abliterated-flare-10m.yaml` | the recipe (canonical Hub id, `flare: {}`, mods, defaults, readiness) |
| `local-model.yaml` | generated per-user entry, gitignored (`bin/bootstrap-local-recipe`) |
| `bin/bootstrap-local-recipe` | writes the local entry from `$HOME` |
| `bin/run-recipe` | renders a throwaway copy instead of a local entry |
| `mods/dsv41f-flare-10m-stage` | verify-or-download the core; stage config/trust |
| `mods/dsv41f-flare-10m-guard` | per-rank memory/thermal watchdog |

## Troubleshooting

| error | cause | fix |
|---|---|---|
| `HF recipes manage local-export trust automatically; external packages use an absolute model directory` | the base recipe (or its registry ref) was launched directly: a bare Hub id selects managed ignition-export, which cannot consume this six-part core | launch `local-model.yaml` (checkout) — see below for the registry |
| `model must be an HF repository ID … or an absolute prepared package directory` | `model:` was a non-absolute value sparkrun does not expand (`$HOME`) | launch via `local-model.yaml`, or use `bin/run-recipe`, which renders the value |
| `launch preparation failed: … permission error` | container user can't read the staged `0600 root:root` files | keep `user: "0:0"` in `executor_config` |
| stage exits 2 with resume instructions | download budget spent | re-run the same command until the package completes |

## Known limitations

- **The registry reference does not work yet.** `sparkrun run
  @rumplestilzken/…` loads the recipe with sibling includes disabled, so the
  local entry cannot exist there; with the flare plugin at upstream HEAD
  (`f7b654d`) a Hub id can only mean managed export or a published download.
  The registry shape needs the core republished as a signed per-rank core
  (`publisher.json`, unpacked `weights/tp4/rank-N`, primary
  `model.safetensors`, production key) and `flare: {download: …}` in the
  recipe.
- **Per-user local entry.** The package lives under the operator's home, and
  sparkrun never expands `$HOME` in `model:` or `-v` sources; the generated
  sibling supplies both.
- **Home is mounted read-write as root.** The plugin joins `model:` and
  `package_filename`, so the model root is the whole home directory and the
  container (uid 0) can write it. The mods touch only
  `$HOME/.cache/flare/…`; treat the host home as reachable by the container.
- **Development signature.** Trust is accepted per run with the two
  `dangerously_*` flags; this core is not suitable for distribution as-is.
- **One rail, one turn.** Concurrency is baked at 1 (the core's 10M pool only
  closes at that width), and the second CX7 rail must stay hidden.
