"""Measure the local candidate with synthetic, repeatable token sequences."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import random
import statistics
import time
from urllib.request import Request, urlopen


def generate(port, prompt, limit, *, cache_salt=None):
    request = Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps({
            "model": "deepseek-v4.1-flash",
            "prompt": prompt,
            "temperature": 0,
            "max_tokens": limit,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
            **({"cache_salt": cache_salt} if cache_salt else {}),
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    first = last = None
    usage = None
    chunks = []
    gaps = []
    finished = False
    with urlopen(request, timeout=1200) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            body = line[6:].strip()
            if body == b"[DONE]":
                finished = True
                break
            event = json.loads(body)
            if "error" in event:
                raise RuntimeError(event["error"])
            choice = next(iter(event["choices"]), {})
            if text := choice.get("text"):
                arrived = time.monotonic()
                if last is not None:
                    gaps.append(arrived - last)
                last = arrived
                first = last if first is None else first
                chunks.append(text)
            usage = event.get("usage") or usage
    if not finished or not usage or first is None:
        raise RuntimeError("Incomplete inference response")
    count = usage["completion_tokens"]
    if count != limit:
        raise RuntimeError(f"Expected {limit} output tokens, received {count}")
    decode_time = last - first
    details = usage.get("prompt_tokens_details") or {}
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": count,
        "cached_tokens": details.get("cached_tokens"),
        "ttft_s": first - start,
        "wall_s": time.monotonic() - start,
        "decode_tps": (count - 1) / decode_time if decode_time > 0 else None,
        "max_stream_gap_s": max(gaps, default=0),
        "text": "".join(chunks)[:240],
    }


def token_prompt(length, seed):
    rng = random.Random(seed)
    return [rng.randrange(400, 15000) for _ in range(length)]


def matched_single_stream(port):
    """Measure five independent 128-in/128-out natural-text completions."""
    topic = [
        "a faulty tide gauge",
        "a delayed night train",
        "a broken museum clock",
        "an abandoned hilltop observatory",
        "a mislabeled crate at a harbor",
    ]
    passage = (
        "The assignment asks for a scene told from a single point of view. "
        "Begin with two ordinary, observable details. Give the central character "
        "a practical reason to stay while everyone else is leaving. Let a small, "
        "plausible mistake force the character to reconsider a previous decision. "
        "Develop the scene through dialogue and concrete actions, without explaining "
        "the character's feelings. The setting should affect what people can do and "
        "what they can see. The final paragraph should leave one question unanswered. "
        "Use modern, plain English and write continuously for several paragraphs. "
        "The story begins with a station attendant walking to a window while the "
        "rain makes it difficult to see the street below and hear the people outside."
    )
    rows = []
    for subject in topic:
        request = Request(
            f"http://127.0.0.1:{port}/tokenize",
            data=json.dumps({
                "model": "deepseek-v4.1-flash",
                "prompt": f"Write a new story about {subject}. {passage}",
                "add_special_tokens": False,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=10) as reply:
            prompt = json.load(reply)["tokens"][:128]
        if len(prompt) != 128:
            raise RuntimeError("Matched probe requires exactly 128 input tokens")
        row = generate(port, prompt, 128)
        if row["prompt_tokens"] != 128 or row["cached_tokens"]:
            raise RuntimeError("Matched probe observed another input length or a cache hit")
        row["wall_output_tps"] = 128 / row["wall_s"]
        rows.append(row)
    return {
        "runs": rows,
        "median_wall_output_tps": statistics.median(row["wall_output_tps"] for row in rows),
        "median_decode_tps": statistics.median(row["decode_tps"] for row in rows),
        "median_ttft_s": statistics.median(row["ttft_s"] for row in rows),
    }


def run(args):
    with urlopen(f"http://127.0.0.1:{args.port}/health", timeout=3) as ready:
        assert ready.status == 200
    result = {"started_at": datetime.now(timezone.utc).isoformat(), "profile": args.profile}
    result["arithmetic"] = generate(args.port, "7 × 8 = ", 12)
    if not result["arithmetic"]["text"].lstrip().startswith("56"):
        raise RuntimeError(f"Unexpected arithmetic reply: {result['arithmetic']['text']!r}")
    if args.profile == "smoke":
        return result
    if args.profile == "matched":
        result["single_stream"] = matched_single_stream(args.port)
        return result

    if args.profile == "quick":
        result["prose"] = generate(args.port, "Write a short story about a mountain railway.\n", 128)
        result["code"] = generate(args.port, "# Python merge sort implementation\ndef merge_sort(items):\n", 128)
        with ThreadPoolExecutor(max_workers=4) as pool:
            launched = time.monotonic()
            streams = list(pool.map(
                lambda i: generate(args.port, token_prompt(1024, i), 128), range(4)
            ))
            result["concurrent"] = {
                "streams": streams,
                "output_tps_total": sum(row["output_tokens"] for row in streams) / (time.monotonic() - launched),
            }

    length = 524000 if args.profile == "long" else 16384
    seed = 1671 if args.profile == "long" else 671
    prompt = token_prompt(length, seed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        long_request = pool.submit(generate, args.port, prompt, 1)
        time.sleep(1)
        short_request = pool.submit(generate, args.port, token_prompt(1024, seed + 1), 8)
        result["short_during_prefill"] = short_request.result()
        result["cold_prefill"] = long_request.result()
        result["short_arrival_after_long_s"] = 1
    if result["cold_prefill"]["cached_tokens"]:
        raise RuntimeError("Cold prefill reused an existing cached prefix")
    result["prefix_revisit"] = generate(args.port, prompt + token_prompt(256, seed + 2), 1)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18968)
    parser.add_argument("--profile", choices=("smoke", "quick", "long", "matched"), default="quick")
    print(json.dumps(run(parser.parse_args()), indent=2))
