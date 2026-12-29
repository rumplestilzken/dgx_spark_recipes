# rumplestilzken--deepseek-v4.1-flash-1214-tp4-flare-10m

Serves the abliterated DeepSeek-V4.1-Flash **1214** checkpoint at a
**10,485,760-token window** on four DGX Sparks through
[sparkrun](https://github.com/spark-arena/sparkrun) and the flare runtime — the
managed preparation path, concurrency **1**, prefill chunk **2048**.

This file is the operator-facing companion to
`rumplestilzken--deepseek-v4.1-flash-1214-tp4-flare-10m.yaml`. It states what
the lane is, the limits that make it work, the guards that refuse a wrong
(narrower) core, and what has been measured so far.

## What it serves

| | |
|---|---|
| Runtime | flare, TP4 across 4 hosts, one turn at a time (`max_num_seqs: 1`) |
| Context | **10,485,760 tokens**, baked at preparation (not settable at serve) |
| Prefill chunk | 2,048 (baked) |
| Concurrency | 1 (baked `max_active` 1; `max_num_seqs: 1`; `kv_cache_limit: context`) |
| Model | `rumplestilzken/DeepSeek-V4.1-Flash-1214-abliterated` @ `ef1fe2ca0f9934c1bb3518d932d01ea23c9255f0` |
| Served name | `rumplestilzken/DeepSeek-V4.1-Flash-1214-abliterated` |
| Core source | **prepared locally** 2026-12-29 — record `be2b51cd1140cc88fb99b8e40c948de2`, package `ed866c90fc731f7bda5e8dc963a74a35`, export `gb10-tp4-202612290456`, dev-signed core_id `d7b63a3f…`. Also published: `rumplestilzken/DeepSeek-V4.1-Flash-1214-abliterated-flare-10M` @ `4013b6ad…` (core_id `230309db…`). No `flare.download` block (see Published copy) |
| Config patch | derived config-only checkpoint: `text_config.max_position_embeddings: 10485760`, `rope_scaling.factor: 160` (YaRN ×160 over the 65,536 original window); weights are symlinked, untouched |
| Engine | `NVIDIA/hyperflare-inference` @ `80efef5b` (has `Recipe.inspect_replacement`) |
| Recipes tree | `rumplestilzken/hyperflare-recipes` @ `6037d9d0` (tenm-context fork: context ceiling 10,485,760 + `_inspect_replacement`) |
| Plugin | `rumplestilzken/sparkrun-flare` @ `2dc1528` (guarded fork, see Guards) |
| Speculation | DSpark, MTP draft 7, token capacity 128, graph budget 18, nvfp4 draft head, fp8 markov head |
| Memory | weights 300.35 GiB over TP4 (≈75.1 GiB/rank) + KV 34.77 GiB at full window (8.69 GiB/rank; 890 B/rank/token); `memory_limit: "-16G"`; Engram tables on disk, 1 GiB cache |
| Clock | 1600 MHz SM lock (`FLARE_CLOCK_MHZ=1600`) |
| Readiness | `inference: false`, port 7200 s, health 3600 s |

### Why the context has to be baked

Flare's serving flags have no context knob: the window is part of the core's
deployment contract (`max_sequence_tokens`), decided at export. This recipe
therefore pins a recipes tree whose DeepSeek V4.1 recipe takes the serving
window from the checkpoint's own `config.json` (`inspect_replacement`) and
raises the permitted ceiling to 10,485,760, and a `flare.prepare.checkpoint_config`
that changes exactly two numbers in that config (position cap and YaRN factor).
Everything else in the checkpoint is byte-identical to the 1M model.
`metadata.max_model_len` is advisory only and is not what makes the window
10M — the core's contract is.

## Measured — 2026-12-29

The first full-window rung through this recipe (prepared core, 1600 MHz lock,
`switch` cluster), 11:40–12:15 UTC: a single 10.47M-token prompt with five
needles.

| check | result |
|---|---|
| Prompt | 10,350,896 tokens (8,872,909 words; 10,350,922 counted), 0 cached |
| Needles | **5 / 5** — `ZQ7-1-NJGXZX` @ 0.10, `ZQ7-2-1LC5N2` @ 0.30, `ZQ7-3-UUJ62X` @ 0.50, `ZQ7-4-OMASTH` @ 0.70, `ZQ7-5-AT17E6` @ 0.90 |
| Prefill | **5,016.7 tok/s** server (`prompt_n` 10,350,896 / `prompt_ms` 2,063,268.18; 0.1993 ms/token) · 4,981.5 tok/s client-derived (2,077.85 s TTFT) |
| First token | 2,077.85 s; wall 2,079.27 s |
| Decode | 54.92 tok/s client (55.38 server); 79 tokens; `finish_reason: stop`; draft 80 / accepted 55 |
| Peaks | 77.0 / 74.0 / 73.0 / 73.0 °C host sensors (.133 / .134 / .135 / .136); ACPI 85 / 80 / 80 / 79 °C; MemAvailable minimum 23.7 GiB (.133) |
| Guards | no trip (`sw_slow` 0, `hw_slow` 0, `guard_reason` null) |

Prefill is 5.2× the 1017 10M lane's 968 tok/s (TTFT 10,690 s → 2,078 s; decode
41.0 → 54.9 tok/s) for a comparable prompt. The prompt stopped 134,864 tokens
below the 10,485,760 ceiling — the exact ceiling has not been issued yet.

## Published copy

The prepared 10M core was published, production-signed, on 2026-12-29
(10:38–11:27 AM EST):

| | |
|---|---|
| Repository | `rumplestilzken/DeepSeek-V4.1-Flash-1214-abliterated-flare-10M` @ `4013b6ad0ceec1d91ba2da4c181320cde8e9794d` (203 files) |
| Contract | `max_active` 1 · `max_sequence_tokens` 10,485,760 · `prefill_chunk_size` 2,048 · 18 pages × 128 tokens |
| Core | core_id `230309db9a25e8842576c977c9dd02ba86180963b7bc538a2610f85f40b940aa`, envelope `a32bac4a197ac88de5af57219bc91f033e0770638d83074e042b065153d147d5` |
| Publisher | namespace `rumplestilzken`, fingerprint `d9491050a6d8ca2125f530ca9568f6b8e0a9c6ac3b2e80e263ea513267d734c7` |
| Model card | states the c=1 limit |

This recipe has **no** `flare.download` block — the lane serves the locally
prepared core. To serve from the Hub instead, add the stanza and run with
`--source published`:

```yaml
flare:
  download:
    repository: rumplestilzken/DeepSeek-V4.1-Flash-1214-abliterated-flare-10M
    revision: main
    publisher_namespace: rumplestilzken
    publisher_fingerprint: d9491050a6d8ca2125f530ca9568f6b8e0a9c6ac3b2e80e263ea513267d734c7
```

## Limits (hard)

- **10,485,760 tokens is a ceiling baked at preparation.** It cannot be raised
  or lowered at serve; a different window means a fresh `--rebuild` prepare of
  an immutable new core.
- **One turn, concurrency 1.** Baked into the core (`max_active` 1), repeated
  at serve (`max_num_seqs: 1`, `kv_cache_limit: context`). A second concurrent
  request has no KV pages and no state rows to run in. Do not raise
  `max_num_seqs`.
- **`kv_cache_limit: context`.** The pool holds exactly one full window; the
  budget has no slack for a second sequence.
- **Prefill chunk 2,048.** The 10M lane is meant for one long prefill; a prompt
  over the window is refused by the server.
- **First-token latency is ~35 minutes at the top of the window.** The 1214
  10M rung measured 2,077.85 s to first token for a 10,350,896-token prompt
  (5,016.7 tok/s prefill), then 54.9 tok/s decode. The 1017 10M lane measured
  10,690 s / 41.0 tok/s for a comparable prompt. Plan clients for that (long
  request timeouts, one shot).
- **1600 MHz SM lock.** 1800 MHz failed at 2.13M tokens on the 1017 lane; both
  10M lanes carried the full prompt at 1600 MHz (1017 peak 91 °C; 1214 peak
  77 °C host sensor / 85 °C ACPI, MemAvailable 23.7 GiB minimum). Do not raise
  `FLARE_CLOCK_MHZ`.
- **`memory_limit: "-16G"`.** Host kernel/driver headroom is what a 10M
  prefill needs; the 1017 lane bottomed at 23.2 GiB MemAvailable.
- **Small speculative budget (128 / 18) on purpose.** 1214 weights leave
  ≈15.6 GiB less per rank than 1017 (75.1 vs 71.2 GiB), so the 10M lane cannot
  afford the 1M recipes' 256 / 80 graphs: those need KV pages the full window
  does not have.
- **Qualified on one rung.** One full-window prompt has been run through this
  recipe (2026-12-29, 5 needles, 5/5 hits). The exact 10,485,760-token ceiling
  has not been issued (the prompt was 10,350,896 tokens), and repeated runs /
  long uptime are not yet measured. The export shape, serve block, clock and
  guard values are carried from the working 1017 10M lane.

## Guards

| gate | what it checks | on failure |
|---|---|---|
| **Prepare contract** (plugin fork `2dc1528`) | the recipe declares `context 10485760`, `chunk 2048`, `concurrency 1` from `checkpoint_config.text_config.max_position_embeddings` / `prefill_chunk_size` / `max_concurrency`. Every `flare inspect --json` during preparation (head, per-rank, reuse path) must report `model.max_sequence_tokens >= 10485760`, `model.max_active >= 1`, `model.prefill_chunk_size == 2048` | preparation fails **before publish**; the narrow core is never written/registered |
| **Cached-core verify** (same plugin) | a reused local core is inspected again on serve (`artifacts.verify_local`) against the same declaration | serve refuses the cached core: a 1M core already in the cache cannot be served by this recipe |
| **Missing contract** | an inspection without a `model` block (engine too old) | fails; the guardrail never passes silently |
| **Endpoint check** (`post_commands` → `bin/flare-verify-context`) | after readiness, `GET /v1/models`: `max_model_len >= 10485760`, `flare.max_concurrency == 1`, `flare.prefill_chunk_size == 2048` | `sparkrun flare run` aborts with the mismatch printed |
| **Clock lock** (`post_commands` → `bin/flare-1214-clock-lock`) | pins all four hosts to min=max 1600 MHz (`FLARE_CLOCK_MHZ=1600`), arms a watcher that resets the clocks when the head container stops | lock fails the hook; watcher unlocks on `sparkrun stop` |

Not guarded / out of scope:

- The upstream `sparkrun-flare` plugin has **no** capacity check for prepared or
  cached cores (only published downloads). This recipe needs the fork pinned
  above; with the upstream plugin the 10M declaration would be ignored and a
  1M core served silently.
- No per-rank memory/thermal watchdog mod is wired into this managed recipe
  (the 1017 lane's `mods/dsv41f-flare-10m-guard` targets the pre-placed-core
  recipe). `memory_limit: "-16G"` and the 1600 MHz clock are the only
  protections; watch MemAvailable and temperatures on the head host for the
  first full-window prompt.
- `metadata.max_model_len` is a label, not evidence.

## How to run

Prerequisites: sparkrun ≥ 0.4.4 on the orchestration host, the `switch` cluster
(10.0.0.133–136, 4 × GB10), the guarded plugin fork installed, and the `rumplestilzken`
registry refreshed after this recipe is pushed.

```bash
# 1. guarded plugin (one-time). If flare is installed as a default-managed
#    plugin from spark-arena, remove it first: sparkrun plugins remove flare --yes
sparkrun plugins add https://github.com/rumplestilzken/sparkrun-flare \
  --ref 2dc15282bb2cf38cad437dd89729dc25c5435773 --trust --enable

# 2. refresh the recipe registry (so @rumplestilzken/... resolves)
sparkrun registry update rumplestilzken

# 3. prepare the 10M core (hours; no inference started). Path form works
#    straight from the checkout; --rebuild forces a fresh immutable core.
sparkrun flare prepare recipes/4xSwitch/rumplestilzken--deepseek-v4.1-flash-1214-tp4-flare-10m.yaml \
  --cluster switch --trust

# 4. serve through the registry name
sparkrun flare run @rumplestilzken/rumplestilzken--deepseek-v4.1-flash-1214-tp4-flare-10m \
  --cluster switch --trust
```

`--trust` is required: the `rumplestilzken` registry is untrusted, and
`post_commands` run on the control machine.

Base URL once up: `http://10.0.0.133:8000/v1`, model
`rumplestilzken/DeepSeek-V4.1-Flash-1214-abliterated`, `max_model_len`
10,485,760, `flare.max_concurrency` 1, `flare.prefill_chunk_size` 2048.

Expected preparation cost: hours of export on the four hosts; the 476 GiB
checkpoint is already in the head host's HF cache, so no download. The export
is at concurrency 1 with a 2048 chunk — expect a substantially longer capture
than the 1M c8 core. Done 2026-12-29: export `gb10-tp4-202612290456`, package
`ed866c90…`, record `be2b51cd…`.

## Knobs

| knob | default | meaning |
|---|---|---|
| `FLARE_CLOCK_MHZ` | `1600` (recipe `post_commands`) | SM clock lock for the lane; script default is 1800 for the 1M recipes |
| `EXPECT_CTX` | `10485760` | `bin/flare-verify-context` required `max_model_len` floor |
| `EXPECT_CONCURRENCY` | `1` | required `flare.max_concurrency` |
| `EXPECT_CHUNK` | `2048` | required `flare.prefill_chunk_size` |
| `flare.prepare.max_concurrency` | `1` | exported concurrency — do not raise |
| `flare.prepare.prefill_chunk_size` | `2048` | exported chunk — do not raise |
| `flare.prepare.checkpoint_config` | 10,485,760 / ×160 | the baked window; a new value needs a new core |

## Files

| path | role |
|---|---|
| `recipes/4xSwitch/rumplestilzken--deepseek-v4.1-flash-1214-tp4-flare-10m.yaml` | the recipe |
| `recipes/4xSwitch/rumplestilzken--deepseek-v4.1-flash-1214-tp4-flare-10m.README.md` | this file |
| `bin/flare-verify-context` | boot check of the served `/v1/models` contract |
| `bin/flare-1214-clock-lock` | 1600/1800 MHz clock lock + unlock watcher (`FLARE_CLOCK_MHZ`) |

## Troubleshooting

| error | cause | fix |
|---|---|---|
| `head: prepared core does not satisfy the recipe: max_sequence_tokens 1048576 is below the declared context 10485760` | the recipes tree or engine lacked the 10M hook (upstream pin `c585da83` or default plugin URL) | confirm `flare.build.recipes_git_url` / `recipes_git_revision` as pinned above, and the guarded plugin fork |
| `… inspection reported no deployment contract (engine too old to report model capacity)` | very old serve/preparation image | use engine pin `80efef5b` |
| `flare-verify-context: … max_model_len 1048576 < declared 10485760` | a 1M core is being served (wrong core in cache, or a run built without `--rebuild` after the pin changed) | re-run `prepare --rebuild` with this recipe and re-check `sparkrun flare inspect` |
| `flare.prefill_chunk_size 8192 != declared 2048` | the 1M/16-concurrency core was selected | prepare the 10M recipe's own core; the 1M cores are not interchangeable |
| `sparkrun plugins add … already installed` | upstream flare still installed | `sparkrun plugins remove flare --yes`, then add the fork pin |
