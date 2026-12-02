# DeepSeek V4.1 Flash 1017 on 6× A100

Single-host deployment of the official DeepSeek V4.1 Flash 1017 checkpoint on six 80 GiB A100 GPUs using vLLM and pure tensor parallelism (`TP=6, PP=1`). The recipe includes Engram host-memory offload, a 512K context, DSpark and a systemd boot unit.

这套配方已在一台 x86-64、6× A100-SXM4 80 GiB 的 NVLink/NVSwitch 服务器上验收。模型仍使用官方 1017 权重，由加载器补齐 TP6 的形状。推理默认监听 `127.0.0.1:18968`，适合接本机客户端或代理。

## Benchmark

**默认档实测单流 147.60 tok/s 端到端、167.38 tok/s 解码，16 路聚合端到端 1,299.09 tok/s。** 上下文为 524,288 tokens，KV 池实测 5,415,265 tokens。最终档在 511,696-token 输入中找回全部 16 个目标字段。

### 测试环境

| 项目 | 配置 |
| --- | --- |
| GPU | 单机 6× A100-SXM4 80 GiB，NVLink/NVSwitch，TP6 / PP1 |
| 主机 | x86-64，Intel Xeon Gold 6348，1 TiB RAM，六 rank 的 CPU NUMA 绑定为 `0,0,0,1,1,1` |
| 软件 | vLLM SM80 backport，驱动 550.144.03，CUDA 13.0.3 兼容库 |
| 模型 | 官方 DeepSeek V4.1 Flash 1017 权重，Engram 约 189 GiB 放在主机内存 |
| 推理 | CUDA Graph 解码，DSpark K=5，NVFP4 MLA KV cache，前缀缓存开启 |
| 调度 | [运行档](config/profile.json)设为最多 16 条活跃序列、4096 token 批次。有解码请求时，长 prefill 分块 2048 tokens，decode stride 3 |
| 显存 | 启动预算 85%。默认档实测 KV 池按容量约能容纳 10 条互不共享前缀的满 512K 序列，实际并发还受请求长度和调度限制 |

### 默认档与本地 argmax 对照

同一镜像、权重和 512K 调度配置，只切换本地 argmax，默认开启。单流取五个 128 输入 / 128 输出文本请求的中位数，并发取每档三轮的中位数。端到端吞吐以整次请求或整轮并发的总耗时计，涵盖等待和 prefill。纯解码从首个输出 token 开始计时。TTFT 是从发出请求到首个输出 token 的时间。

| 负载 | argmax 关 | argmax 开（默认） | 变化 |
| --- | ---: | ---: | ---: |
| 单流 128/128，端到端 tok/s | 127.16 | 147.60 | +16.1% |
| 单流 128/128，纯解码 tok/s | 141.86 | 167.38 | +18.0% |
| 单流 128/128，TTFT | 111 ms | 109 ms | −2 ms |
| 4 路自然文本，每路 512 输出，聚合端到端 tok/s | 589.61 | 536.38 | −9.0% |
| 8 路自然文本，每路 512 输出，聚合端到端 tok/s | 750.69 | 813.30 | +8.3% |
| 16 路，每路 1K 输入 / 768 输出，聚合端到端 tok/s | 1,308.13 | 1,299.09 | −0.7% |
| 已有两路解码时，冷 64K 请求 TTFT | 5.304 s | 5.305 s | +0.001 s |
| 同场景中途插入 1K 请求 TTFT | 0.241 s | 0.241 s | 持平 |

调度本身也做过独立对照。在相同引擎、开启本地 argmax 之前，将活跃序列上限从 8 提到 16，并调节批次、分块和解码优先级，16 路 1K/768 的聚合端到端吞吐从 960.74 提至 1,254.42 tok/s，首字延迟中位数从 2.221 降至 0.730 s。长短混合负载中，中途插入的 1K 请求首字从 0.341 降至 0.236 s，同场景的冷 64K 首字从 4.365 增至 5.291 s。

### SparkDash 固定题解码

SparkDash 2.91.0，16 路调度档，本地 argmax 关闭。散文和代码分别使用固定短提示词，温度 0，每路生成 512 tokens，所有请求均完成。表中为整组聚合解码吞吐和各路 TTFT 中位数。固定题的输出模式会改变 DSpark 草稿接受率，复测时应使用相同题目和生成设置。

| 并发 | 散文聚合 tok/s | 散文 TTFT | 代码聚合 tok/s | 代码 TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 241.45 | 121 ms | 392.95 | 117 ms |
| 2 | 384.19 | 181 ms | 634.69 | 173 ms |
| 4 | 638.27 | 242 ms | 1,017.43 | 237 ms |
| 8 | 1,016.06 | 256 ms | 1,411.56 | 249 ms |
| 16 | 1,619.99 | 272 ms | 2,387.05 | 276 ms |

### 冷 prefill 与前缀缓存

同一 SparkDash 运行档，本地 argmax 关闭，缓存命中数为 0。吞吐采用 SparkDash 的 TTFT 开销校正。4K 档被 SparkDash 标为低置信度。

| 目标长度 | 实际输入 tokens | 样本数 | Prefill 输入 tok/s | TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 4K | 4,117 | 3 | 21,915.26 | 0.304 s |
| 16K | 16,407 | 3 | 19,465.40 | 0.959 s |
| 64K | 65,555 | 2 | 19,403.81 | 3.495 s |
| 128K | 131,091 | 2 | 18,942.17 | 7.037 s |
| 256K | 262,160 | 1 | 18,196.19 | 14.524 s |

独立流式测试覆盖接近 512K 的输入。冷 prefill、插入短请求和缓存复用测于 argmax 关闭时。末行是在默认 argmax 开启后复测的长文召回。

| 用例 | 结果 |
| --- | --- |
| 524,000-token 冷输入 | TTFT 31.849 s，零缓存命中 |
| 长请求发出 1 秒后插入独立 1,024-token 请求 | 短请求 TTFT 0.503 s |
| 给原 524,000-token 提示追加 256 tokens | 命中前缀 523,904 tokens，TTFT 0.342 s |
| 511,696-token 长上下文召回 | 16/16 个字段正确，端到端 32.03 s |

### 正确性

SparkDash 2.91.0 全量运行共 13 类、2,254 项，测试时本地 argmax 关闭。生成类综合分 **93.4%**（95% CI 91.6%–94.8%），按已评分的生成类别通过率平均。19 个达到输出上限的生成项单列，Fidelity 和 Divergence 单独评分。

| 类别 | 通过 / 已评分 | 截断未评分 |
| --- | ---: | ---: |
| QA | 149 / 150 | 0 |
| 推理 | 190 / 200 | 0 |
| 算术链 | 200 / 200 | 0 |
| 状态跟踪 | 199 / 200 | 0 |
| GSM8K Platinum | 187 / 187 | 1 |
| MMLU-Pro | 257 / 285 | 15 |
| MATH-500 | 413 / 497 | 3 |
| MMLU | 271 / 285 | 0 |
| 指令遵循 | 35 / 40 | 0 |
| 长上下文召回 | 18 / 18 | 0 |
| Tokenizer 类题目 | 34 / 44 | 0 |

- 长上下文的 18 道题共找回 288/288 个字段。Fidelity 覆盖 9 份语料、32,056 个评分位置，token 加权 NLL 为 1.2914。
- Divergence 的 110 个非工具用例通过 108 个，JSON 15/15，两道数学题达到输出上限。另有 10 个自动工具调用用例全部返回 HTTP 400。测试运行档未配置 vLLM 的自动工具选择与 tool parser，工具调用需单独验收。
- 默认为开启的本地 argmax 复测了 QA（149/150）、算术链（200/200）、长文召回和 Fidelity。同一批 32,056 个位置的 ΔNLL 为 +0.0004（95% CI −0.0010 至 +0.0023），Top-1 一致率 96.4%。

### 复现

模型就绪后，在空闲实例上运行仓库自带的 [bench.py](bench.py)。默认端口 18968，自定义端口可传 `--port`。

```bash
python3 bench.py --profile matched
python3 bench.py --profile quick
python3 bench.py --profile long
```

- `matched` 以温度 0 运行相同的五条 128/128 文本，输出 TTFT、端到端和解码吞吐中位数。创建对照容器时用 `DS41F_LOCAL_ARGMAX=0` 关闭该功能，其余参数保持一致。
- `quick` 做单流文本、代码和四路短压测，并用 16K 输入检查长短请求同跑。`long` 使用固定种子的 524,000-token 提示做冷 prefill、短请求与前缀复用。复测冷 prefill 时请使用该提示尚未缓存的实例。
- 固定题解码、冷 prefill 扫描和全量正确性由 SparkDash 2.91.0 采集。对照配置和构建校验见 [验证记录](docs/validation.md)。

## 准备

- 六张空闲 SM80 80 GiB GPU。先用 `nvidia-smi topo -p2p n` 确认所选 GPU 之间的 NVLink P2P 状态为 `OK`。NVSwitch 机器要先启动 NVIDIA Fabric Manager。
- Linux x86-64、Docker 和 NVIDIA Container Toolkit。已验收 NVIDIA 驱动 550.144.03，使用基础镜像内的 CUDA 13.0.3 兼容库。
- 实测主机为 1 TiB RAM。Engram 表约占 189 GiB 主机内存，启动脚本要求至少 448 GiB 可用内存，并预留至少 128 GiB 给主机。官方快照约 510 GB，另预留镜像和编译缓存空间。

## 构建和启动

先准备 [官方 1017 快照](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170)。以下示例使用已安装的 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)。

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 \
  --local-dir /srv/models/DeepSeek-V4.1-Flash-1017

docker build --platform linux/amd64 -t deepseek-v41-flash-a100-tp6:local .

DS41F_MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1017 \
DS41F_GPU_IDS=0,1,2,3,4,5 \
bash launch.sh
```

将 GPU 编号换成已验证的六张卡。跨双路 CPU 时可以按 GPU 顺序设置 `DS41F_NUMA_NODES`，例如 `0,0,0,1,1,1`。容器、端口、缓存和 CPU 限额可用 `DS41F_CONTAINER`、`DS41F_PORT`、`DS41F_CACHE_DIR`、`DS41F_CPUS` 配置。脚本提交 Docker 命令后会返回，实测冷启动约 12 分钟。

```bash
docker logs -f deepseek-v41-flash-a100-tp6
curl -fsS http://127.0.0.1:18968/health
curl -fsS http://127.0.0.1:18968/v1/models
python3 bench.py --profile smoke
```

默认配置为 512K 上下文、16 活跃序列、8192 token 启动批次上限，可热调的 [运行档](config/profile.json) 将实际批次设为 4096。保留 Engram CPU offload、CUDA Graph decode、DSpark K=5 和本地 argmax。设置 `DS41F_LOCAL_ARGMAX=0` 可用于对照，在创建容器时生效。公开配方以文本模式验收，自动工具调用需要单独配置 vLLM parser。

## 开机自启

先按上面创建容器并确认 API 就绪，再让 systemd 管理这个容器。使用自定义容器名时，将实例名换成相同的名字。

```bash
sudo install -m 0644 systemd/deepseek-a100-tp6@.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now deepseek-a100-tp6@deepseek-v41-flash-a100-tp6.service
systemctl status deepseek-a100-tp6@deepseek-v41-flash-a100-tp6.service
```

服务在 Docker 和 Fabric Manager 之后调用 `docker start`，复用已有的容器配置。systemd 显示 `active (exited)` 代表 Docker 已接受启动，模型就绪以 `/health` 为准。此配置管理主机开关机。若引擎在启动后退出，可查 `docker logs` 后由 systemd 重启该实例。

## 适配与数据

- 64 头、8 输出组在加载时补齐到 96 头、12 组。虚拟输出组归零，Engram WKV 裁回逻辑宽度，主模型和 DSpark 共享 TP6 布局。
- Engram 使用连续主机虚拟地址，以 128 MiB 为一段注册到 CUDA。SM80 Marlin、NVFP4 MLA KV 和 fused Markov 来自固定的 vLLM backport 基础镜像。
- 完整实测数据、测量口径和复现命令见 [Benchmark](#benchmark)。
- 来源与许可证见 [NOTICE](NOTICE) 和 [Apache-2.0](LICENSE)。模型权重由 DeepSeek 单独发布，遵循模型仓库的 MIT 许可。
