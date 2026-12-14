# DIP 最小实验原型

实现范围：**按模态分段 + 独立视觉分批 + 确定性就绪调度**。代码和实验输出均位于本目录，未修改目录外的 Bridge/MCore 函数。

`run.py` 是可训练的固定分辨率 ViT → projector → dense causal LM，使用真实张量执行 attention、反向和 optimizer step。每张图像池化为一个视觉 token，并按 `(样本编号, token 位置)` 插入文本。

`run_omni.py` 另提供 workspace 大模型适配：Qwen3-Omni 配置的 vision 3B + audio 3B + dense LM 9B，支持 TP/PP/DP。两种入口均使用合成数据和随机初始化，没有加载 pretrained 权重；性能只说明各自指定的工作负载。

## 代码对应关系

| 文件 | 内容 |
|---|---|
| `model.py` | 完整模型、按模态分片、图像位置映射及全局有效 token loss |
| `schedule.py` | 按图像数构造 sub-microbatches、依赖 DAG、FIFO 和 1F1B 就绪队列 |
| `runtime.py` | 分片前后向、特征回传、梯度拆分、P2P、图像分批粒度校准 |
| `megatron_adapter.py` | 对同一个模型调用真正的 MCore 标准 1F1B 调度器 |
| `run.py` | 正确性、训练、计时与每个 rank 的显存记录 |
| `test_gpu.py` | GPU 数值测试和调度约束测试，无额外测试依赖 |
| `launch.sh` / `gpu.sbatch` | 复用已有环境的独立启动与 Slurm 提交入口 |

支持四种模式：

- `mixed`：视觉占前若干物理 ranks，语言占后续 ranks；本目录实现的标准 warmup/1F1B/cooldown。
- `separated`：视觉和语言分别铺满全部 PP ranks，视觉 batch 不拆分。
- `dip`：在 separated 基础上独立切分视觉 batch，图像数变化时重新生成任务列表。
- `megatron`：与 mixed 相同的模型放置，调用 MCore 原始 `forward_backward_pipelining_without_interleaving`，作为正式对照。

`run.py --mode all --include-megatron` 依次运行四种模式，初始权重和输入一致。Megatron 对照复用了其调度器及 P2P；计算层在所有模式中均为同一份 PyTorch 实现。这个小模型入口固定 **TP=DP=CP=1**，world size 就是 PP；mixed/megatron 要求至少 2 个 ranks。标准 interleaved 1F1B 在这里未接入：本原型的两种模态具有不同张量形状和分批数。

## GPU 验证

先进入本目录并创建日志目录。`gpu.sbatch` 不写死账户或 QoS，提交时传集群参数：

```bash
mkdir -p artifacts
sbatch --account=<account> --qos=<qos> gpu.sbatch
```

默认执行 9 项定向测试，再用 2 GPU 分别验证多图像、零图像、尾块，以及纯文本输入；四种模式均比较完整模型的 loss、所有本地参数梯度及一次 SGD 更新。任一失败，作业立即退出。

验证通过后提交性能作业：

```bash
sbatch --account=<account> --qos=<qos> --export=ALL,DIP_JOB_KIND=benchmark gpu.sbatch
```

性能作业包含固定/波动图像数两个场景，每种模式预热 5 步，随后测 3 组、每组 30 步。记录最慢 rank 的端到端耗时、有效 tokens/s、images/s、各 rank 峰值 allocated/reserved 显存。计时包含调度生成、特征组装、通信和 AdamW 更新；输入构造和搬运在计时外，各模式一致。预热与测量步连续训练，每种模式从相同权重开始。

补充检查和离线粒度校准使用同一提交脚本：

```bash
# BF16、异构 hidden size、单 microbatch 在途窗口，以及校准入口 smoke check
sbatch --account=<account> --qos=<qos> --export=ALL,DIP_JOB_KIND=extended gpu.sbatch

# 相同性能模型的离线视觉粒度校准及 3×30 步计时
sbatch --account=<account> --qos=<qos> --export=ALL,DIP_JOB_KIND=tuned gpu.sbatch
```

实测结果与限制见 [RESULTS.md](RESULTS.md)。原始 JSON 和日志位于 `artifacts/`，该目录不纳入源码。

所有机器路径从脚本位置推导。默认只读取仓库已有的 `workspace/env.sh`。也可指定外部环境入口、Python 和 uv：

```bash
export DIP_ENV_FILE=/path/to/existing/runtime.sh
export DIP_PYTHON=/path/to/existing/python
export DIP_UV=/path/to/existing/uv
bash launch.sh --mode all --include-megatron --verify-only
```

`launch.sh` 使用 `uv run --no-project`，不修改仓库依赖、锁文件或已有 Python 环境。找不到 PATH 上的 uv 时，使用本目录 `.tools/uv`（该工具和缓存不纳入源码）。从已分配的单节点 GPU allocation 启动时，可直接 `srun --ntasks=1 bash launch.sh ...`；多节点启动不在首版范围。

## 调整工作负载

```bash
# 图像分批上限为 8；最终不足 8 张的尾块保留，图像数为零时跳过视觉计算。
bash launch.sh --mode dip --image-counts 0,8,2,24 --vision-batch-size 8 \
  --vision-layers 8 --language-layers 8 --vision-hidden 512 --language-hidden 512 \
  --heads 8 --image-size 128 --patch-size 16 --seq-length 256 \
  --microbatches 16 --max-inflight 4 --output artifacts/dip.json

# 离线测实际视觉分片的 forward+backward，选择达到峰值吞吐 95% 的最小粒度。
bash launch.sh --mode dip --tune --tune-candidates 1,2,4,8,16 \
  --output artifacts/dip_tuned.json
```

`--max-inflight` 限制同时在途的完整 LM microbatches（包含各自视觉子任务）。它限制激活图数量，不是显存字节数硬上限；更多图像/更大分辨率仍需看实测显存。mixed/megatron 使用标准 1F1B 自身的 warmup 和在途数量。

每个逻辑边及方向使用独立 FIFO 通信通道，避免 PP=2 时视觉、语言、回传特征和梯度共用相同 peers 引发消息错配。边界处显式 detach，语言入口等该 microbatch 全部图像特征齐备后组装，反向再拆回各视觉子任务。所有 ranks 用同一份确定性 DAG，实际执行依据张量到达情况等待；不依赖模拟时间保证正确性。

图像任务互不耦合，模型没有 dropout/BatchNorm；因此独立视觉分批保留本模型的训练语义。接入其他模型时，需要单独处理随机数、视觉位置编码、跨图像运算和额外损失。本目录的 `StageModel`/`Pipeline` 提供了独立接入边界，没有向完整 Bridge DDP、分布式优化器或 pretrained provider 自动注入替换逻辑。

首版未实现论文的 MCTS、在线搜索服务、算子模拟器和逐层内存优化。吞吐是否改善以 GPU 对比结果为准。

## Workspace 3B + 3B + 9B：GBS 扫描

```bash
mkdir -p artifacts/omni
sbatch --account=<account> --qos=<qos> omni.sbatch
```

作业使用 4 节点、每节点 4 张 A100。固定 TP=4、PP=2、DP=2、MBS=1、seq=1024；GBS 依次为 8、16、32、64、128。保持 workspace 的 448×448 图像、15 秒音频、分布式 Adam、BF16、FP32 梯度归约，以及无重计算/无状态卸载设置。每项 3 步预热、5 步测量。

- `omni_model.py`：在当前目录重载 provider 构造，为视觉/音频建立连续的 PP 层分片；DeepStack 特征随视觉隐状态跨段传递，音频只有首段执行卷积、末段执行最终归一化/投影。
- `omni_runtime.py`：视觉、音频分别铺到全部 PP ranks，再送入语言段；显式安排通信与计算顺序，避免延后的 NCCL 发送阻塞后续 TP 通信。复用 Bridge 的 DDP、optimizer、loss 和梯度归约逻辑。在途 microbatches 为 2；MBS=1 时每个模态子批次都是 1 个样本。
- `run_omni.py`：仅在当前进程内覆盖模型构造和 schedule selector，运行结束后恢复 selector。内部 `--mode native` 用于读取相同的基线配置，实际训练由 `OmniSchedule` 执行，结果标签为 `dip`。
- `omni_bootstrap.py`：在导入 torch 前隔离每个 rank 的 Triton/Inductor 缓存。
- `omni_audit.py`：在预热阶段检查所有 rank 的三个模态分片都有非零梯度；训练结束验证实际权重更新。
- `summarize_omni.py`：核对五份结果的模型、GBS、seq、FLOPs、finite 状态和权重更新，再生成 [OMNI_RESULTS.md](OMNI_RESULTS.md)。

汇总报告给出整体 samples/s、padded tokens/s、TFLOP/s/GPU、MFU，以及所有 ranks 上最大的 PyTorch peak allocated/reserved 显存。原始 JSON 和日志保留在 `artifacts/omni/`。MFU 沿用 workspace 的完整视觉 + 音频 + 语言模型 FLOPs，以 A100 dense BF16 峰值 312 TFLOP/s/GPU 为分母。
