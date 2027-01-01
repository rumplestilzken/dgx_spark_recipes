#!/usr/bin/env python3
"""Endgame needle tests for the 1214 20M-shared-c16 Flare lane.

Purpose
-------
Acceptance matrix for the experimental 20M shared-pool c16 recipe
(`rumplestilzken--deepseek-v4.1-flash-1214-tp4-flare-20m-shared-c16.yaml`):

  single20m : 1 request, ~20,000,000 prompt tokens, 10 needles at depths
              0.05..0.95
  c2_10m    : 2 concurrent requests, ~10,350,000 tokens each (total ~20.7M),
              10 needles each at depths 0.05..0.95
  c16_small : 16 concurrent requests, ~1,250,000 tokens each (total ~20.0M),
              3 needles each at depths 0.2/0.5/0.8

The contract under test is a SHARED 20,971,520-token KV pool, up to 16
concurrent sequences -- not 16 x 20M.  The recipe pins
`kv_cache_limit: 20971520`; this harness checks the requested prompt total
plus max output tokens is below that pool before sending anything.

Prompt style defaults to `quote` (the strict 10/10 gate format that passed at
16M): copy each IMPORTANT RECORD line exactly, then the preceding Record number
on the next line.  Acceptance is 10/10 exact passkeys AND 10/10 paired Record
numbers per 10-needle request; 3/3 exact + 3/3 paired per small request.
No passkey shape, length, prefix, or alphabet hints are given.  Sizing is
offline from the measured build-to-served ratio: no /v1/messages/count_tokens
calls (server-side counting of large prompts can spike host RSS and trip
flare-guard).

Prepared 2026-12-31; NOT run against the shared core yet.  Run only after the
shared c16 core is prepared and its lane is loaded.

Examples
--------
  python3 flare_20m_shared_endgame.py --mode all --plan-only
  python3 flare_20m_shared_endgame.py --mode single20m
  python3 flare_20m_shared_endgame.py --mode c2_10m
  python3 flare_20m_shared_endgame.py --mode c16_small
  python3 flare_20m_shared_endgame.py --mode all --seed 2026123103
"""
import argparse
import csv
import hashlib
import json
import os
import random
import signal
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.environ.get("FLARE_BENCH_DIR", "/home/nick/dev-data/hermes/flare-bench-1214")
sys.path.insert(0, "/home/nick/dev-data/hermes/sglang-bench")
sys.path.insert(0, BENCH_DIR)
import needle_ladder as nl
import sglang_multi_needle_ladder as sm
from sglang_needle_1m import Telemetry, wait_ready, iso, est
import flare_20m_clean_suite as cs

CEILING = 20_971_520
DEFAULT_SEED = cs.STORED["seed"]
# Measured server count_tokens / build_target ratio (quote, 2026-12-31 runs).
OFFLINE_RATIO = {
    "quote": 0.9886624443895206,
    "clean": 0.9886569002024108,
    "plain": 0.9886569002024108,
}
MODES = {
    "single20m": dict(requests=1, target=20_000_000,
                      depths=(0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95),
                      max_tokens=768),
    "c2_10m": dict(requests=2, target=10_350_000,
                   depths=(0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95),
                   max_tokens=768),
    "c16_small": dict(requests=16, target=1_250_000,
                      depths=(0.2, 0.5, 0.8), max_tokens=256),
}


class MultiHandle:
    """Handle adapter: abort() cuts every request socket."""

    def __init__(self):
        self.handles = []

    def add(self):
        h = nl.Handle()
        self.handles.append(h)
        return h

    @property
    def aborted(self):
        return any(h.aborted for h in self.handles)

    def abort(self):
        for h in self.handles:
            h.abort()


def models_card(base, timeout=30):
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/v1/models", timeout=timeout) as r:
            return json.load(r)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def build_one(style, target_tokens, depths, seed):
    """Build one haystack, sized offline to the requested token target."""
    ratio = OFFLINE_RATIO.get(style, OFFLINE_RATIO["quote"])
    guess = max(1_000_000, int(round(target_tokens / ratio)))
    old = sm.QUESTION_TMPL
    sm.QUESTION_TMPL = cs.QUESTION_TMPL[style]
    try:
        prompt, made, needles = sm.build_multi_doc(
            guess, cs.STORED["tpw"], list(depths), seed)
    finally:
        sm.QUESTION_TMPL = old
    system, messages = cs.make_messages(style, prompt)
    expected = cs.expected_records(needles)
    estimated = int(round(guess * ratio))
    return {
        "target": target_tokens,
        "build_target": guess,
        "seed": seed,
        "style": style,
        "prompt": prompt,
        "prompt_words": made,
        "prompt_chars": len(prompt),
        "counted_tokens": estimated,
        "counted_tokens_source": "offline_ratio",
        "counted_tokens_ratio": ratio,
        "system_present": system is not None,
        "messages": messages,
        "needles": needles,
        "expected_records": expected,
        "passkeys": [n["passkey"] for n in needles],
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "messages_sha256": hashlib.sha256(
            json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest(),
    }


def prepare_mode(mode, args):
    cfg = MODES[mode]
    requests = args.requests or cfg["requests"]
    target = args.target or cfg["target"]
    max_tokens = args.max_tokens or cfg["max_tokens"]
    depths = cfg["depths"]
    base_seed = args.seed if args.seed is not None else DEFAULT_SEED
    items = []
    for i in range(requests):
        item = build_one(args.style, target, depths, base_seed + i * 7919)
        item["index"] = i
        items.append(item)
    prompt_total = sum(x["counted_tokens"] for x in items)
    output_total = max_tokens * requests
    required = prompt_total + output_total
    print(f"# mode {mode}: {requests} request(s), target {target:,} each, "
          f"style {args.style}, seed {base_seed}, max_tokens {max_tokens}", flush=True)
    print(f"# estimated total prompt {prompt_total:,} + output allowance "
          f"{output_total:,} = {required:,} / pool {CEILING:,} "
          f"(headroom {CEILING - required:,})", flush=True)
    for it in items:
        print(f"#   req {it['index']}: est {it['counted_tokens']:,} tokens, "
              f"{it['prompt_words']:,} words, {it['prompt_chars']:,} chars, "
              f"passkeys {it['passkeys']}", flush=True)
    if required > CEILING:
        raise SystemExit(
            f"request set needs {required:,} tokens > shared pool {CEILING:,}; "
            "reduce --target or --requests")
    return items, max_tokens, prompt_total, output_total


def run_mode(mode, args):
    cfg = MODES[mode]
    requests = args.requests or cfg["requests"]
    max_tokens = args.max_tokens or cfg["max_tokens"]
    items, max_tokens, prompt_total, output_total = prepare_mode(mode, args)

    if args.plan_only:
        return {"mode": mode, "plan_only": True, "requests": requests,
                "prompt_total_est": prompt_total, "output_allowance": output_total,
                "items": [{"index": x["index"], "counted_tokens": x["counted_tokens"],
                           "passkeys": x["passkeys"], "expected_records": x["expected_records"]}
                          for x in items]}

    out_dir = args.out_dir or os.path.join(
        BENCH_DIR, f"flare-20m-shared-endgame-{mode}-" + iso().replace(":", "").replace("-", "")[:15])
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "results.json")

    if not wait_ready(args.base, args.model, 7200):
        raise SystemExit("lane not ready")

    doc = {"started_utc": iso(), "args": vars(args), "mode": mode,
           "model": args.model, "base": args.base, "requests": requests,
           "prompt_total_est": prompt_total, "output_allowance": output_total,
           "pool_ceiling": CEILING, "model_card": models_card(args.base),
           "items": []}
    for it in items:
        public = {k: v for k, v in it.items() if k not in ("prompt", "messages")}
        doc["items"].append(public)

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(doc, f, indent=1)
        os.replace(tmp, out_path)

    def on_term(signum, frame):
        save()
        sys.exit(143)
    signal.signal(signal.SIGTERM, on_term)

    tel = Telemetry(os.path.join(out_dir, "nodes.csv"))
    tel.start()
    time.sleep(3)
    cd, ct = sm.cool_down(tel, 0.0, 300.0, args.cool_to)
    print(f"# {est()} initial cool {cd}s (max {ct}C)", flush=True)

    multi = MultiHandle()
    barrier = threading.Barrier(requests)
    results = [None] * requests
    lock = threading.Lock()

    def worker(i):
        item = items[i]
        h = multi.add()
        guard = sm.RequestGuard(tel, multi, args.abort_temp, args.abort_avail_gib, args.stale_s)
        guard.start()
        try:
            barrier.wait()
            t_req = time.time()
            res = cs.run_stream(args.base, args.model, item["messages"], max_tokens,
                                args.read_timeout, h, reasoning_effort=args.reasoning_effort,
                                temperature=0.0)
            t_end = time.time()
            res["start_epoch"] = round(t_req, 3)
            res["end_epoch"] = round(t_end, 3)
            res["score"] = cs.score_content(res.get("content") or "",
                                            item["needles"], item["expected_records"])
            res["hit_list"] = res["score"]["hit_ci"]
            res["hit_count"] = res["score"]["hit_count_ci"]
            res["all_hit"] = res["score"]["all_hit_ci"]
            with lock:
                results[i] = {"ok": True, "result": res, "guard_reason": guard.reason}
        except Exception as e:  # noqa: BLE001
            with lock:
                results[i] = {"ok": False,
                              "error": f"GUARD: {guard.reason}" if guard.reason else f"{type(e).__name__}: {e}",
                              "guard_reason": guard.reason}
        finally:
            guard.stop_.set()
            guard.join(timeout=2)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(requests)]
    t_go = time.time()
    [t.start() for t in threads]
    [t.join() for t in threads]
    t_all = time.time()

    tel.stop_.set()
    tel.join(timeout=10)
    with open(os.path.join(out_dir, "nodes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts", "node", "tmax_c", "power_w", "sw_slow", "hw_slow", "mem_avail_gib"])
        w.writerows(tel.samples)

    summary = {"wave_s": round(t_all - t_go, 3), "per_request": [],
               "requests_ok": 0, "requests_guard": 0, "requests_error": 0}
    total_needles = total_exact = total_pairs = total_ci = 0
    all_gate = True
    for i, r in enumerate(results):
        item = doc["items"][i]
        entry = {"index": i, "passkeys": item["passkeys"],
                 "expected_records": item["expected_records"],
                 "counted_est": item["counted_tokens"]}
        if r and r["ok"]:
            res = r["result"]
            entry.update({k: res.get(k) for k in (
                "prompt_tokens", "cached_tokens", "completion_tokens",
                "reasoning_tokens", "ttft_s", "wall_s", "pp_tok_s", "tg_tok_s",
                "finish_reason", "timings", "score", "hit_list", "hit_count",
                "all_hit", "start_epoch", "end_epoch")})
            entry["content_head"] = (res.get("content") or "")[:1200]
            entry["reasoning_head"] = (res.get("reasoning_text") or "")[:400]
            sc = res["score"]
            total_needles += len(item["passkeys"])
            total_exact += sc["hit_count_exact"]
            total_pairs += sc["record_pair_count"]
            total_ci += sc["hit_count_ci"]
            all_gate = all_gate and bool(sc["gate_pass"])
            summary["requests_ok"] += 1
        else:
            all_gate = False
            entry["error"] = (r or {}).get("error", "missing result")
            entry["guard_reason"] = (r or {}).get("guard_reason")
            if entry.get("guard_reason"):
                summary["requests_guard"] += 1
            else:
                summary["requests_error"] += 1
        summary["per_request"].append(entry)

    summary.update({"needles_total": total_needles, "exact": total_exact,
                    "records_paired": total_pairs, "ci_hits": total_ci,
                    "gate_pass": bool(all_gate and summary["requests_ok"] == requests)})
    doc["summary"] = summary
    doc["finished_utc"] = iso()
    doc["elapsed_s"] = round(t_all - t_go, 3)
    doc["telemetry_peaks"] = tel.peaks(doc["started_utc"])
    doc["guard_reason"] = next((r.get("guard_reason") for r in results
                                if r and r.get("guard_reason")), None)
    save()

    print("\n== summary ==", flush=True)
    for e in summary["per_request"]:
        if "error" in e:
            print(f"req {e['index']}: ERROR {e['error']}", flush=True)
        else:
            sc = e["score"]
            print(f"req {e['index']}: prompt {e['prompt_tokens']:,} cached {e['cached_tokens']} "
                  f"ttft {e['ttft_s']}s pp {e['pp_tok_s']} tok/s tg {e['tg_tok_s']} tok/s "
                  f"exact {sc['hit_count_exact']}/{len(e['passkeys'])} "
                  f"pairs {sc['record_pair_count']}/{len(e['passkeys'])} "
                  f"gate {sc['gate_pass']} elapsed {e['wall_s']}s", flush=True)
    print(f"wave {summary['wave_s']}s gate_pass {summary['gate_pass']} "
          f"exact {total_exact}/{total_needles} pairs {total_pairs}/{total_needles}", flush=True)
    print(f"# saved {out_path}", flush=True)
    return {"mode": mode, "gate_pass": summary["gate_pass"], "out": out_path,
            "summary": summary}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://10.0.0.133:8000")
    ap.add_argument("--model", default="rumplestilzken/DeepSeek-V4.1-Flash-1214-abliterated")
    ap.add_argument("--mode", choices=sorted(MODES) + ["all"], default="all")
    ap.add_argument("--style", choices=sorted(cs.QUESTION_TMPL), default="quote")
    ap.add_argument("--seed", type=int, default=None,
                    help="base seed; request i uses seed + i*7919 (default stored 20M seed)")
    ap.add_argument("--requests", type=int, default=None, help="override request count")
    ap.add_argument("--target", type=int, default=None, help="override estimated prompt tokens per request")
    ap.add_argument("--max-tokens", type=int, default=None, help="override max output tokens per request")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--read-timeout", type=int, default=43200)
    ap.add_argument("--abort-temp", type=float, default=95.0)
    ap.add_argument("--abort-avail-gib", type=float, default=7.0)
    ap.add_argument("--stale-s", type=float, default=30.0)
    ap.add_argument("--cool-to", type=float, default=70.0)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    if args.requests is not None and args.requests < 1:
        raise SystemExit("--requests must be >= 1")
    if args.target is not None and not 1_000_000 <= args.target <= CEILING - 2048:
        raise SystemExit("--target outside 1M..ceiling")
    modes = sorted(MODES) if args.mode == "all" else [args.mode]
    results = []
    for mode in modes:
        if args.out_dir and len(modes) > 1:
            args.out_dir_mode = os.path.join(args.out_dir, mode)
        else:
            args.out_dir_mode = args.out_dir
        # run_mode uses args.out_dir directly; swap per-mode target cleanly.
        original = args.out_dir
        args.out_dir = args.out_dir_mode
        try:
            res = run_mode(mode, args)
            results.append(res)
        finally:
            args.out_dir = original
    if args.plan_only:
        print(f"# plan only complete: {len(results)} mode(s)", flush=True)
    else:
        print("# all modes gate_pass " + str(all(r.get("gate_pass") for r in results)), flush=True)


if __name__ == "__main__":
    main()
