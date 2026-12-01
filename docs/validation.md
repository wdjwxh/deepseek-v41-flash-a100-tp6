# Validation on 6× A100-SXM4 80 GiB

The tested runtime used six NVLink-connected GPUs, pure TP6, the official 1017 weights, the published scheduler profile, 512K context and DSpark K=5. CPU NUMA binding used `0,0,0,1,1,1`. The engine reported 5,415,265 KV tokens (about ten independent full 512K sequences by capacity). The scheduler admits at most 16 live sequences.

## Controlled local-argmax comparison

Throughput below includes prompt processing, first-token latency and request completion. Costs vary with the output and speculative acceptance. The single-stream figures are medians of five fixed text samples. The concurrent figures are medians of three waves per setting.

| Workload | Local argmax off | Local argmax on |
| --- | ---: | ---: |
| C1, 128 in / 128 out | 127.16 tok/s | 147.60 tok/s |
| C4, natural text tasks, 512 out per request | 589.61 tok/s | 536.38 tok/s |
| C8, natural text tasks, 512 out per request | 750.69 tok/s | 813.30 tok/s |
| C16, 1K in / 768 out per request | 1308.13 tok/s | 1299.09 tok/s |

With concurrent decode, the 64K cold prompt reached first token in 5.30 s and the inserted 1K request in 0.24 s in both configurations. Gains are strongest for the measured C1 and C8 workloads.

## Correctness and build checks

- The final running configuration recovered 16/16 fields on a 511,696-token input and completed in 32.03 s.
- SparkDash QA scored 149/150, arithmetic chains scored 200/200, and all nine fidelity corpus documents completed. Compared with local argmax off, the 32,056 corpus positions gave a token-weighted NLL change of +0.0004 and 96.4% top-1 agreement.
- The packaged Dockerfile was built on the test host from the pinned base. Its nine patched Python modules matched the running engine apart from the sanitized comment and log strings. A dry run of the launcher reproduced the running vLLM arguments and scheduler profile.
- The CPU loader check exercised all six attention-sink slices, FP8/UE8M0 padding and zeroed virtual groups, plus Engram projection padding and slicing. Run it with:

```bash
docker run --rm --network none \
  -v "$PWD/verify_padding.py:/tmp/verify_padding.py:ro" \
  --entrypoint python3 deepseek-v41-flash-a100-tp6:local /tmp/verify_padding.py
```
