# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate completed workspace-size DIP measurements and emit the final table."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path


logger = logging.getLogger(__name__)
DIRECTORY = Path(__file__).resolve().parent


def main() -> None:
    """Require all five finite, audited 16-GPU runs before reporting final results."""
    rows = []
    for gbs in (8, 16, 32, 64, 128):
        path = DIRECTORY / "artifacts" / "omni" / f"gbs{gbs}.json"
        result = json.loads(path.read_text())
        if (
            result["metadata"]["mode"] != "dip"
            or result["metadata"]["model"] != "qwen3_omni_benchmark_3b-3b-9b"
            or result["workload"]["global_batch_size"] != gbs
            or result["workload"]["seq_length"] != 1024
            or result["world_size"] != 16
            or not result["loss_and_grad_finite_on_all_ranks"]
            or not result["all_modality_slices_updated"]
        ):
            raise ValueError(f"Incomplete or mismatched measurement: {path.name}")
        for field in ("samples_per_second", "padded_tokens_per_second", "mfu", "max_peak_allocated_gib"):
            if not math.isfinite(result[field]) or result[field] <= 0:
                raise ValueError(f"Invalid {field} in {path.name}")
        if not math.isclose(result["mfu"], result["model_tflops_per_gpu"] / 312, rel_tol=1e-10):
            raise ValueError("MFU peak must match workspace A100 BF16 dense 312 TFLOP/s")
        rows.append((gbs, result))
    base_flops = rows[0][1]["flops_per_iteration"] / rows[0][0]
    if any(not math.isclose(result["flops_per_iteration"] / gbs, base_flops) for gbs, result in rows):
        raise ValueError("Per-sample useful model FLOPs changed between GBS cases")
    lines = [
        "# DIP：workspace 模型 GBS 扫描",
        "",
        "日期：2026-11-20。以下为 Slurm GPU 实测，无 CPU 训练或估算吞吐。",
        "",
        "模型为 workspace 的 Qwen3-Omni `3b-3b-9b`：vision 3B + audio 3B + dense LM 9B；随机初始化，mock image+audio 数据。",
        "每个样本 1 张 448×448 图像、1 段 15 秒音频，序列长度 1024。16×A100-PCIE-40GB，BF16，TP=4、PP=2、DP=2、SP 开启；",
        "分布式 Adam，FP32 gradient reduce，MBS=1，encoder sub-microbatch=1，DIP 在途窗口=2。关闭激活重计算及状态卸载。",
        "",
        "视觉、音频、语言各自遍历同一 PP ranks；视觉 DeepStack 特征及音频梯度均跨段回传。GBS/DP 即每个 replica 的 microbatch 数。",
        "每项 3 步预热、5 步测量，与 workspace 统计窗口相同；吞吐覆盖完整前后向、通信、DP 梯度同步与 Adam 更新。",
        "",
        "| GBS | step (s) | samples/s | tokens/s（padded） | TFLOP/s/GPU | MFU | peak alloc / reserved (GiB/GPU) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for gbs, result in rows:
        lines.append(
            f"| {gbs} | {result['step_seconds']:.3f} | {result['samples_per_second']:.3f} "
            f"| {result['padded_tokens_per_second']:.1f} | {result['model_tflops_per_gpu']:.2f} "
            f"| {100 * result['mfu']:.2f}% | {result['max_peak_allocated_gib']:.3f} / {result['max_peak_reserved_gib']:.3f} |"
        )
    lines.extend(
        [
            "",
            "MFU = 模型训练 FLOPs / 测量时间 / 16 / (312×10¹²)，沿用 workspace 的 `omni_flops_per_iteration`，包含完整视觉、音频和语言计算。",
            "tokens/s = samples/s × 1024，表示 padded LM token 吞吐；没有把图像 patch 或音频帧重复计为 LM tokens。",
            "peak memory 为各 rank 的 PyTorch 历史峰值取最大值，分别报告 allocated 和 reserved，单位 GiB；不是 16 张卡显存求和，也不等同于 nvidia-smi 峰值。",
            "",
            "五项运行均要求 loss/grad finite，且各 rank 的视觉、音频、语言层有非零梯度及实际权重更新。原始 JSON 保留逐 rank 显存、模型配置、版本与审计结果。",
            "",
            "重跑：在本目录 `mkdir -p artifacts/omni`，执行 `sbatch --account=<account> --qos=<qos> omni.sbatch`。",
            "原始记录：" + "、".join(f"[GBS={gbs}](artifacts/omni/gbs{gbs}.json)" for gbs, _ in rows) + "。",
            "",
            "这是当前最小 DIP 核心机制在 workspace 工作负载上的结果，未实现论文的 MCTS、在线搜索或逐层内存优化。",
        ]
    )
    output = DIRECTORY / "OMNI_RESULTS.md"
    output.write_text("\n".join(lines) + "\n")
    logger.info("%s", "\n".join(lines))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
