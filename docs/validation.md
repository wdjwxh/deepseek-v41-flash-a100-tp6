# Validation on A100-SXM4 80 GB

## Shared image and launcher

The two profiles use the same pinned amd64 image and official 1017 checkpoint. The image was built on the test host. A dry run compared the generated vLLM arguments with the inspected TP6 and TP8 vision containers. GPU counts, NUMA list lengths, profile selection, and the legacy six-GPU text invocation were checked separately. Hardware measurements used the corresponding site image. The public launcher omits site-specific logging and gateway configuration.

| Setting | TP6 vision | TP8 vision |
| --- | --- | --- |
| GPU count / PP | 6 / 1 | 8 / 1 |
| Heads and output groups | 96 / 12 after padding | 64 / 8 native |
| Engram WKV width | 25,728 trimmed to 25,600 | 25,600 |
| Storage rows in vocabulary per rank | 21,568 | 16,160 |
| CPU NUMA example | 0,0,0,1,1,1 | 0,0,0,0,1,1,1,1 |
| Scheduler profile | [16 active](../config/profile.json) | [64 active](../config/tp8/profile.json) |

The scheduler reads `SITE_TP6_CONTROLS` at both TP sizes for compatibility with existing builds. The launcher selects the profile directory. For eight GPUs the loader leaves the native heads and groups intact, including the DSpark draft. Host memory registration stays segmented for both profiles.

The CPU-only check below exercises the real attention-sink loader across six and eight ranks, virtual groups, FP8 and UE8M0 padding, and Engram projection slicing. It requires no model files.

```bash
docker run --rm --network none \
  -v "$PWD/verify_padding.py:/tmp/verify_padding.py:ro" \
  --entrypoint python3 deepseek-v41-flash-a100:local /tmp/verify_padding.py
```

The 64-active TP8 engine reported 22.20 GiB per GPU for KV, 11,548,345 KV tokens and 1.87 GiB per GPU for graph capture. Both 64-stream waves reached 64 running requests, with all 128 requests completed across the two waves. The engine reported zero preemptions. Chat, Responses, Anthropic Messages, streaming, tool round trips, image input with tools, JSON Schema and batch chat passed. A 67-image conversation (66 prior images and one new 896 × 896 image) used 34,129 input tokens and correctly identified the final image. The 68-image request returned HTTP 400.

See [measurements](benchmarks.md) for timing, concurrency limits and the earlier 16- and 32-active runs.

## Original TP6 text profile

The tested runtime used six NVLink-connected GPUs, pure TP6, the official 1017 weights, the published scheduler profile, 512K context and DSpark K=5. CPU NUMA binding used `0,0,0,1,1,1`. The engine reported 5,415,265 KV tokens (about ten independent full 512K sequences by capacity). The scheduler admits at most 16 live sequences.

### Controlled local-argmax comparison

Throughput below includes prompt processing, first-token latency and request completion. Costs vary with the output and speculative acceptance. The single-stream figures are medians of five fixed text samples. The concurrent figures are medians of three waves per setting.

| Workload | Local argmax off | Local argmax on |
| --- | ---: | ---: |
| C1, 128 in / 128 out | 127.16 tok/s | 147.60 tok/s |
| C4, natural text tasks, 512 out per request | 589.61 tok/s | 536.38 tok/s |
| C8, natural text tasks, 512 out per request | 750.69 tok/s | 813.30 tok/s |
| C16, 1K in / 768 out per request | 1308.13 tok/s | 1299.09 tok/s |

With concurrent decode, the 64K cold prompt reached first token in 5.30 s and the inserted 1K request in 0.24 s in both configurations. Gains are strongest for the measured C1 and C8 workloads.

### Correctness and build checks

- The final running configuration recovered 16/16 fields on a 511,696-token input and completed in 32.03 s.
- SparkDash QA scored 149/150, arithmetic chains scored 200/200, and all nine fidelity corpus documents completed. Compared with local argmax off, the 32,056 corpus positions gave a token-weighted NLL change of +0.0004 and 96.4% top-1 agreement.
- The packaged Dockerfile was built on the test host from the pinned base. Its nine patched Python modules matched the running engine apart from the sanitized comment and log strings. A dry run of the launcher reproduced the running vLLM arguments and scheduler profile.
