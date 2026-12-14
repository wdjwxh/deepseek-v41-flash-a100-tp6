# DeepSeek V4.1 Flash 1017 on A100 · TP6 & TP8

Run the official 1017 checkpoint on **six or eight A100-SXM4 80 GB GPUs** with a pinned SM80 vLLM backport, 512K context, host-resident Engram tables and DSpark. Both profiles use a single host and pure tensor parallelism (PP1). TP8 uses the native checkpoint layout and supports up to 64 active sequences.

一份镜像，两套运行档。六卡用加载时补齐，八卡用官方原生切分。两套都支持图像输入、推理字段分离和自动工具调用。原有六卡文本启动命令继续可用。

| 参数 | [TP6](config/profile.json) | [TP8](config/tp8/profile.json) |
| --- | --- | --- |
| GPU | 6 × A100 80 GB | 8 × A100 80 GB |
| 注意力头 / 输出组 | 64/8 → 96/12，虚拟输出归零 | 原生 64/8，每卡 8 头、1 组 |
| 集合通信 | NCCL | vLLM Custom All-Reduce + NCCL |
| 活跃序列 / Decode 抓图上限 | 16 / 16 | 64 / 64 |
| 调度批次 / 启动批次上限 | 4096 / 8192 | 8192 / 8192 |
| CPU NUMA 示例 | `0,0,0,1,1,1` | `0,0,0,0,1,1,1,1` |
| 默认模式 | 文本，显存预算 0.85 | 视觉与工具，显存预算 0.90 |
| 上下文 / 草稿 | 524,288 / DSpark K=5 | 524,288 / DSpark K=5 |

## Benchmark

**八卡 TP8，当前 64 路档**。64 路同时运行时，散文聚合解码 **3,610.85 tok/s**，代码 **5,074.66 tok/s**。两组均成功完成 64/64 路。KV 池 11,548,345 tokens，按容量约能容纳 22 条独立满 512K 序列。

使用 SparkDash 2.91.0 固定题，温度 0，关闭思考，每路输出 512 tokens。聚合解码从最早首字计到最晚末字。C64 为当前配置的单批验收，直接调用 SparkDash 的 `runConcurrencyWave`。C1–C32 为此前 32 路活跃与抓图上限下的三次中位数。

| 客户端并发 | 散文 tok/s | 代码 tok/s | 散文首字中位数 | 代码首字中位数 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 339.79 | 571.67 | 110 ms | 110 ms |
| 4 | 942.82 | 1,435.14 | 237 ms | 239 ms |
| 8 | 1,444.48 | 2,036.14 | 255 ms | 258 ms |
| 16 | 2,168.33 | 3,093.00 | 293 ms | 283 ms |
| 24 | 2,447.79 | 3,467.08 | 317 ms | 318 ms |
| 32 | 2,795.86 | 3,894.62 | 329 ms | 371 ms |
| **64** | **3,610.85** | **5,074.66** | **535 ms** | **719 ms** |

32 路活跃档的单路冷 Prefill 在 64K、128K、256K 输入下分别为 **24,843、24,398、23,173 输入 tok/s**，256K 首字 11.42 秒。开启推理、温度 1、固定 1024 输出的短代码持续负载下，128 个客户端请求在 32 个活跃槽位上测得 1,853.04 输出 tok/s，平均 96 路等待。两种测试的计时窗口和采样参数见[实测详情](docs/benchmarks.md)。

**六卡 TP6**。文本档 128 输入 / 128 输出单流端到端 147.60 tok/s，纯解码 167.38 tok/s。16 路 1024 输入 / 768 输出聚合端到端 1,299.09 tok/s。视觉档与早期 TP8 的同口径数据、各阶段配置及 512K 召回见[六卡与八卡对照](docs/benchmarks.md)和[原 TP6 验收](docs/tp6-benchmarks.md)。

## 准备

- Linux x86-64、Docker、NVIDIA Container Toolkit。实测 NVIDIA 驱动 550.144.03，镜像内 CUDA 13.0.3 兼容库。NVSwitch 机器先启动 NVIDIA Fabric Manager。
- 使用 `nvidia-smi topo -m` 和 `nvidia-smi topo -p2p n` 确认所选 GPU 间的 NVLink 和 P2P。按拓扑填写 GPU 序号和对应 CPU NUMA 节点。
- 实测主机为双路 Intel Xeon Gold 6348、1 TiB RAM。Engram 表约占 189 GiB 主机内存，以 128 MiB 为一段注册到 CUDA。脚本要求至少 448 GiB 可用内存，给主机预留 128 GiB。官方快照约 510 GB，另需镜像及编译缓存空间。

## 构建镜像

准备 [官方 1017 快照](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170)。两套配置共用同一个镜像，启动时按 TP 选择加载路径。

```bash
export DS41F_MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1017
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 \
  --local-dir "$DS41F_MODEL_DIR"

docker build --platform linux/amd64 -t deepseek-v41-flash-a100:local .
```

## 选择一套启动

在导出了 `DS41F_MODEL_DIR` 的同一个 shell 运行。下面两组示例都开启视觉和工具，默认监听 `127.0.0.1:18968`，模型名 `deepseek-v4.1-flash`。每请求最多 67 张图片，历史消息中重发的图片也占用额度。

### TP6 · 六卡

```bash
DS41F_TP=6 DS41F_VISION=1 \
DS41F_GPU_IDS=0,1,2,3,4,5 \
DS41F_NUMA_NODES=0,0,0,1,1,1 \
bash launch.sh deepseek-v41-flash-a100:local
```

### TP8 · 八卡

```bash
DS41F_TP=8 \
DS41F_GPU_IDS=0,1,2,3,4,5,6,7 \
DS41F_NUMA_NODES=0,0,0,0,1,1,1,1 \
bash launch.sh deepseek-v41-flash-a100:local
```

- `DS41F_TP` 默认 6。省略镜像参数时使用原镜像名 `deepseek-v41-flash-a100-tp6:local`。容器默认名为 `deepseek-v41-flash-a100-tp6` 或 `deepseek-v41-flash-a100-tp8`。
- `DS41F_VISION=1` 启用视觉编码器数据并行、DeepSeek V4.1 tokenizer、推理与工具解析器和自动工具选择。`DS41F_VISION=0` 使用原文本模式。两种模式均使用只读模型、前缀缓存、NVFP4 MLA KV、FULL_DECODE_ONLY 和本地 argmax。可用 `DS41F_LOCAL_ARGMAX=0` 创建对照实例。
- `DS41F_NUMA_NODES` 可省略。指定时每个 GPU 对应一个节点。容器的内存策略权限受限时，vLLM 可仅绑定 CPU。
- 容器、端口、缓存和 CPU 限额由 `DS41F_CONTAINER`、`DS41F_PORT`、`DS41F_CACHE_DIR`、`DS41F_CPUS` 设置。自定义 `DS41F_CONTROLS_DIR` 应指向含 `profile.json` 的绝对路径。调低 `active` 和 `batch` 可在线生效，提升引擎与抓图上限需要重建容器。
- 两档长块 2048，decode stride 3。单独长请求可用完整批次。可同时容纳的上下文总量取决于 KV 容量和前缀复用，64 路活跃上限适用于有足够 KV 空间的请求。

## 健康检查与开机自启

首次加载需要约 13 分钟。将下例的 `tp` 设为所选卡数，自定义容器名时替换 `name`。以 `/health` 返回 200 判断模型就绪。

```bash
tp=8
name="deepseek-v41-flash-a100-tp$tp"
docker logs --tail 40 "$name"
curl -fsS http://127.0.0.1:18968/health
curl -fsS http://127.0.0.1:18968/v1/models
python3 bench.py --profile smoke
```

确认服务可用后安装对应模板。systemd 在 Docker 和 Fabric Manager 之后通过 `docker start` 复用已有容器。此 oneshot 服务管理主机开关机，`active (exited)` 表示启动命令成功。

```bash
sudo install -m 0644 "systemd/deepseek-a100-tp$tp@.service" /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now "deepseek-a100-tp$tp@$name.service"
systemctl status "deepseek-a100-tp$tp@$name.service"
```

[构建与运行验收](docs/validation.md) · [测试详情](docs/benchmarks.md) · [来源](NOTICE) · [Apache-2.0](LICENSE)。权重由 DeepSeek 单独发布，遵循模型仓库许可。
