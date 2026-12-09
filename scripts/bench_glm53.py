#!/usr/bin/env python3
"""Streaming benchmark for GLM-5.3-Flash on DGX Spark (OpenAI-compatible /v1/chat/completions)."""

import argparse
import concurrent.futures
import json
import random
import statistics
import sys
import time
import urllib.request
from typing import Any


PROSE_TOPICS = [
    "the history of mechanical marine chronometers and how John Harrison solved the longitude problem",
    "how deep-sea hydrothermal vent ecosystems survive without sunlight through chemosynthesis",
    "the architectural engineering behind Roman concrete aqueducts and why they still stand",
    "how migrating Arctic terns navigate pole-to-pole using Earth's magnetic field and celestial cues",
    "the evolution of alpine mountaineering gear from hemp ropes to modern ultralight composites",
    "how ancient Polynesian wayfinders navigated across thousands of miles of open Pacific Ocean",
    "the physics and craft of traditional Japanese wood joinery without nails or adhesives",
    "how high-altitude atmospheric rivers form and deliver extreme winter precipitation",
]

FILLER_PARAGRAPHS = [
    "In 1735, the clockmaker unveiled his first sea clock, a massive brass mechanism weighing seventy-five pounds that used counterbalanced bar balances connected by helical springs to cancel out the pitching and rolling of a wooden vessel on heavy swells.",
    "Along the mid-ocean ridges where tectonic plates pull apart, superheated mineral-rich fluids erupt through basaltic chimneys into near-freezing abyssal water, precipitating sulfides that support dense colonies of giant tube worms and blind shrimp.",
    "Hydraulic engineers mixed volcanic ash from Pozzuoli with quicklime and seawater, producing calcium-aluminum-silicate-hydrate binders that continued to crystallize and heal micro-fractures centuries after the wooden formwork was stripped away.",
    "Every autumn, flocks depart their Arctic breeding grounds along meandering wind corridors, riding prevailing gyres down the Atlantic basin to forage near Antarctic pack ice before looping north again for the brief polar summer.",
    "Early guides carried ash-wood alpenstocks and hobnailed leather boots over crevassed glaciers, gradually adopting forged steel crampons, kernmantle nylon ropes, and dynamic belay systems that absorbed high fall factors safely.",
    "Navigators memorized star compasses on rising and setting azimuths, tracked intersecting ocean swell refractions off unseen atolls, and read the flight bearings of noddy terns returning to land at dusk.",
    "Master carpenters planed cedar beams to tolerances measured in fractions of a millimeter, cutting interlocking mortises, dovetails, and scarf joints that flexed during seismic tremors without shearing apart.",
    "Warm tropical moisture plumes narrow into corridors a few hundred kilometers wide above the boundary layer, transporting more water vapor than the discharge of major continental rivers until coastal mountain ranges force rapid condensation.",
]


def stream_request(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    top_k: int | None = None,
    timeout: int = 600,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if top_k is not None:
        payload["top_k"] = top_k

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t_start = time.perf_counter()
    t_first_token = None
    t_first_content = None
    chunks_with_delta = 0
    reasoning_chars = 0
    content_chars = 0
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue

            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]

            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_txt = delta.get("content") or ""
                if r_txt or c_txt:
                    now = time.perf_counter()
                    if t_first_token is None:
                        t_first_token = now
                    if c_txt and t_first_content is None:
                        t_first_content = now
                    chunks_with_delta += 1
                    reasoning_chars += len(r_txt)
                    content_chars += len(c_txt)

    t_end = time.perf_counter()
    ttft = (t_first_token - t_start) if t_first_token is not None else (t_end - t_start)
    total_s = t_end - t_start
    decode_s = max(t_end - (t_first_token or t_start), 1e-6)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or chunks_with_delta)
    cached_tokens = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    )
    gen_tps = (max(completion_tokens - 1, 1) / decode_s) if completion_tokens > 1 else 0.0

    return {
        "t_start": t_start,
        "t_first_token": t_first_token,
        "t_end": t_end,
        "ttft_s": ttft,
        "total_s": total_s,
        "decode_s": decode_s,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "gen_tps": gen_tps,
        "reasoning_chars": reasoning_chars,
        "content_chars": content_chars,
        "finish_reason": finish_reason,
        "timings": timings,
    }


def run_decode_sweep(
    base_url: str,
    model: str,
    concurrencies: list[int],
    max_tokens: int,
    enable_thinking: bool,
    temperature: float,
    top_k: int,
    run_tag: str,
) -> list[dict[str, Any]]:
    results = []
    for n in concurrencies:
        nonce = f"{run_tag}-c{n}-{int(time.time()*1000)}"

        def _one(idx: int) -> dict[str, Any]:
            topic = PROSE_TOPICS[idx % len(PROSE_TOPICS)]
            prompt = (
                f"[Bench run {nonce} slot {idx}] "
                f"Write a detailed, well-structured multi-paragraph essay about {topic}. "
                f"Include concrete historical or technical details and keep writing smoothly."
            )
            return stream_request(
                base_url=base_url,
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                enable_thinking=enable_thinking,
                top_k=top_k,
            )

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            futs = [ex.submit(_one, i) for i in range(n)]
            per_stream = [f.result() for f in futs]
        t1 = time.perf_counter()

        wall_s = t1 - t0
        first_tok_min = min(r["t_first_token"] or r["t_start"] for r in per_stream)
        last_tok_max = max(r["t_end"] for r in per_stream)
        decode_wall_s = max(last_tok_max - first_tok_min, 1e-6)
        total_out = sum(r["completion_tokens"] for r in per_stream)
        avg_per_stream_tps = statistics.mean(r["gen_tps"] for r in per_stream)
        sum_per_stream_tps = sum(r["gen_tps"] for r in per_stream)
        agg_wall_tps = total_out / decode_wall_s
        avg_ttft_ms = statistics.mean(r["ttft_s"] for r in per_stream) * 1000.0

        row = {
            "concurrency": n,
            "enable_thinking": enable_thinking,
            "aggregate_wall_tps": round(agg_wall_tps, 2),
            "sum_stream_tps": round(sum_per_stream_tps, 2),
            "avg_per_stream_tps": round(avg_per_stream_tps, 2),
            "avg_ttft_ms": round(avg_ttft_ms, 1),
            "total_completion_tokens": total_out,
            "wall_s": round(wall_s, 2),
            "streams": [
                {
                    "prompt_tokens": r["prompt_tokens"],
                    "completion_tokens": r["completion_tokens"],
                    "ttft_ms": round(r["ttft_s"] * 1000.0, 1),
                    "gen_tps": round(r["gen_tps"], 2),
                    "finish_reason": r["finish_reason"],
                }
                for r in per_stream
            ],
        }
        results.append(row)
        print(
            f"  [decode thinking={'on' if enable_thinking else 'off'} x{n}] "
            f"agg={agg_wall_tps:.1f} tok/s (sum={sum_per_stream_tps:.1f}) | "
            f"per-stream={avg_per_stream_tps:.1f} tok/s | "
            f"TTFT={avg_ttft_ms:.0f} ms | out={total_out} tok in {wall_s:.1f}s",
            flush=True,
        )
    return results


def build_prompt_for_tokens(target_tokens: int, seed: int, tokens_per_para: float) -> str:
    rng = random.Random(seed)
    n_paras = max(1, int(round(target_tokens / tokens_per_para)))
    parts = [f"Document ID {seed}-{int(time.time()*1000)}: Reference Archive.\n"]
    for i in range(n_paras):
        p = FILLER_PARAGRAPHS[(i + rng.randint(0, len(FILLER_PARAGRAPHS) - 1)) % len(FILLER_PARAGRAPHS)]
        parts.append(f"[Section {i+1:04d} / ref {rng.randint(10000, 99999)}] {p}\n")
    parts.append("\nSummarize the main theme of this archive in one short sentence.")
    return "".join(parts)


def calibrate_tokens_per_para(base_url: str, model: str) -> float:
    sample = build_prompt_for_tokens(1000, seed=42, tokens_per_para=55.0)
    n_paras = sample.count("[Section ")
    res = stream_request(
        base_url=base_url,
        model=model,
        messages=[{"role": "user", "content": sample}],
        max_tokens=8,
        temperature=0.0,
        enable_thinking=False,
    )
    pt = res["prompt_tokens"]
    tpp = max(pt / max(n_paras, 1), 10.0)
    print(f"  [calibrate] {n_paras} paragraphs -> {pt} prompt tokens ({tpp:.2f} tok/para)", flush=True)
    return tpp


def run_prefill_sweep(base_url: str, model: str, targets: list[int]) -> list[dict[str, Any]]:
    tpp = calibrate_tokens_per_para(base_url, model)
    results = []
    for idx, target in enumerate(targets):
        prompt = build_prompt_for_tokens(target, seed=1000 + idx * 97, tokens_per_para=tpp)
        res = stream_request(
            base_url=base_url,
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=16,
            temperature=0.0,
            enable_thinking=False,
            timeout=900,
        )
        pt = res["prompt_tokens"]
        ttft = res["ttft_s"]
        pp_tps = pt / max(ttft, 1e-6)
        row = {
            "target": target,
            "prompt_tokens": pt,
            "cached_tokens": res["cached_tokens"],
            "ttft_s": round(ttft, 3),
            "prefill_tps": round(pp_tps, 1),
            "completion_tokens": res["completion_tokens"],
        }
        results.append(row)
        print(
            f"  [prefill {target//1024}K] prompt={pt} tok (cached={res['cached_tokens']}) | "
            f"TTFT={ttft:.2f} s | prefill={pp_tps:.1f} tok/s",
            flush=True,
        )
    return results


def run_cache_test(base_url: str, model: str) -> dict[str, Any]:
    tpp = calibrate_tokens_per_para(base_url, model)
    base_doc = build_prompt_for_tokens(16384, seed=77777, tokens_per_para=tpp)
    r1 = stream_request(
        base_url=base_url,
        model=model,
        messages=[{"role": "user", "content": base_doc + "\nAnswer with one word: ready."}],
        max_tokens=16,
        temperature=0.0,
        enable_thinking=False,
    )
    r2 = stream_request(
        base_url=base_url,
        model=model,
        messages=[{"role": "user", "content": base_doc + "\nNow list two themes from the archive in one short sentence."}],
        max_tokens=32,
        temperature=0.0,
        enable_thinking=False,
    )
    out = {
        "cold_prompt_tokens": r1["prompt_tokens"],
        "cold_cached_tokens": r1["cached_tokens"],
        "cold_ttft_s": round(r1["ttft_s"], 3),
        "warm_prompt_tokens": r2["prompt_tokens"],
        "warm_cached_tokens": r2["cached_tokens"],
        "warm_ttft_s": round(r2["ttft_s"], 3),
        "speedup_x": round(r1["ttft_s"] / max(r2["ttft_s"], 1e-6), 2),
    }
    print(
        f"  [prompt-cache ~16K] cold TTFT={r1['ttft_s']:.2f}s (cached={r1['cached_tokens']}) -> "
        f"warm TTFT={r2['ttft_s']:.2f}s (cached={r2['cached_tokens']}) | speedup={out['speedup_x']}x",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--model", default="GLM-5.3-Flash")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--prefill-targets", default="4096,8192,16384,32768,65536")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    print(f"=== Benchmarking {args.model} at {args.base_url} ===", flush=True)
    # Warmup
    print("Running warmup...", flush=True)
    w = stream_request(
        base_url=args.base_url,
        model=args.model,
        messages=[{"role": "user", "content": "Say hello in five words."}],
        max_tokens=32,
        temperature=0.0,
        enable_thinking=False,
    )
    print(f"  warmup ok: {w['completion_tokens']} tok, TTFT={w['ttft_s']*1000:.0f} ms, {w['gen_tps']:.1f} tok/s", flush=True)

    print("\n--- Decode sweep: thinking ON (temp=0.7, top_k=20, max_tokens=%d) ---" % args.max_tokens, flush=True)
    dec_on = run_decode_sweep(
        args.base_url, args.model, [1, 2, 3, 4], args.max_tokens, True, 0.7, 20, "thinkon"
    )

    print("\n--- Decode sweep: thinking OFF (temp=0.7, top_k=20, max_tokens=%d) ---" % args.max_tokens, flush=True)
    dec_off = run_decode_sweep(
        args.base_url, args.model, [1, 2, 3, 4], args.max_tokens, False, 0.7, 20, "thinkoff"
    )

    targets = [int(x) for x in args.prefill_targets.split(",") if x.strip()]
    print("\n--- Prefill sweep (temp=0, thinking OFF) ---", flush=True)
    prefill = run_prefill_sweep(args.base_url, args.model, targets)

    print("\n--- Prompt cache prefix hit (~16K) ---", flush=True)
    cache = run_cache_test(args.base_url, args.model)

    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decode_thinking_on": dec_on,
        "decode_thinking_off": dec_off,
        "prefill": prefill,
        "prompt_cache": cache,
    }
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved JSON to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
