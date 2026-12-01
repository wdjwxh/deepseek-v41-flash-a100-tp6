# DeepSeek V4.1 Flash 1017 on 6× A100

Single-host deployment of the official DeepSeek V4.1 Flash 1017 checkpoint on six 80 GiB A100 GPUs using vLLM and pure tensor parallelism (`TP=6, PP=1`). The recipe includes Engram host-memory offload, a 512K context, DSpark and a systemd boot unit.

这套配方已在一台 x86-64、6× A100-SXM4 80 GiB 的 NVLink/NVSwitch 服务器上验收。模型仍使用官方 1017 权重，由加载器补齐 TP6 的形状。推理默认监听 `127.0.0.1:18968`，适合接本机客户端或代理。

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
- 可运行 `python3 bench.py --profile matched`、`--profile quick` 或 `--profile long`。测试与原始数据口径见 [验证记录](docs/validation.md)。
- 来源与许可证见 [NOTICE](NOTICE) 和 [Apache-2.0](LICENSE)。模型权重由 DeepSeek 单独发布，遵循模型仓库的 MIT 许可。
