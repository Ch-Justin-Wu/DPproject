# 小缺陷定位结果对标注掩码预处理的敏感性——基于Real-IAD两个产品类别的固定预测对照

2026 年秋季研究生《深度学习》课程设计

**同一批预测热图，只改缺陷轮廓的划法，两个模型的排名会变吗？** 在 Real-IAD 的 `toy` 上，按各自原生掩码评估时 Dinomaly 领先 0.34 个百分点。让两模型共用同一套掩码后，三种做法都得到 INP-Former 领先约 1.92 个百分点。`toy_brick` 上四次比较均为 INP-Former 领先。

## 快速离线核验

在仓库根目录运行以下命令。只需 Python 3.8 及以上的标准库，无需下载数据、安装依赖或连接 GPU。

```bash
python3 scripts/verify_offline.py
```

脚本按样本 ID 对齐 7,545 张测试图，从逐图记录重算面积、整图 AUROC、热点覆盖率和缺陷分层，核对原生日志、表 2–5、三个案例与图 1。全部通过时打印 `PASS` 并返回 0。像素 AP 的核验使用已导出的全精度结果和分解统计量。要重新排序每个像素的分数，需按下文从完整热图计算。

![Figure 1](figures/figure1_0088_0092.png)

**图 1　固定 Dinomaly 热图，切换三种标注轮廓。** 上排 `toy_0088_NG_HS_C4` 的热点命中数从 80 降到 40，但标注面积从 110 缩到 45，覆盖率反而从 72.73% 升至 88.89%。下排 `toy_brick_0092_NG_QS_C2` 的后两张掩码同为 137 像素，边界位置不同，命中数分别为 11 和 10。

## 表 3　统一精确像素 AP 后的模型排序

每个模型在同一批 256×256 浮点热图上切换掩码。每类汇集全部测试图的像素，包括正常图和裁剪后标注为空的图，同分像素一起计入。下表列出 **INP-Former 减 Dinomaly** 的 AP 差值，单位为百分点（pp），先相减再舍入。

| 类别 | 各用原生掩码 | 统一 `>0` | 统一 `>0.5` | 统一 Shared-NN |
|---|---:|---:|---:|---:|
| `toy` | **−0.34** | **+1.92** | **+1.92** | **+1.92** |
| `toy_brick` | +1.85 | +1.55 | +1.97 | +1.96 |

Dinomaly 原生使用 `>0`（`nonzero`），INP-Former 使用 `>0.5`（`gt05`）。两者对同一张双线性缩放、中心裁剪并采样后的 8 位灰度图，分别保留灰度大于 0 和大于 127 的像素。Shared-NN（`shared_nn`）先在原图按灰度大于 127 二值化，再用最近邻插值。三种做法的裁剪范围相同。

[汇总结果](results/summary.csv)中 AP 的取值范围是 0–1。[原始日志](reference/native/)供追溯，INP-Former 历史记录采用 ADEval 1.1.0 的 200 箱梯形积分，表 3 所有数值均用[精确 AP](results/stage2/pixel_ap.csv)重算。

## 表 5　从 `>0` 改为 `>0.5`，AP 为什么变化

| 类别 | 模型 | 改标比例 | 选择收益 (pp) | TP→FP 惩罚 (pp) | ΔAP (pp) |
|---|---|---:|---:|---:|---:|
| `toy` | Dinomaly | 28.66% | +1.687 | −3.951 | **−2.264** |
| `toy` | INP-Former | 28.66% | +1.746 | −4.003 | **−2.257** |
| `toy_brick` | Dinomaly | 18.84% | +2.459 | −2.580 | **−0.121** |
| `toy_brick` | INP-Former | 18.84% | +2.722 | −2.420 | **+0.302** |

提高阈值会把一圈边缘像素从正例改为负例。剔除旧精度较低的边缘带来选择收益，高分边缘转成假正例又会拉低保留像素所在排名处的精度。两项相加就是 [AP 净变化](results/stage2/decomposition.csv)。`toy` 改标比例更高，边缘与核心的旧精度又更接近，选择收益只抵消了部分惩罚。

表 4 的热点取每张图分数最高的 655 个像素。按类别用原始异常标注面积占比的第 25 百分位数划分小缺陷组（≤Q25）和其余组（>Q25），再排除空掩码，分别计算逐图覆盖率均值。每个工件有五个视角，[置信区间](results/stage2/bootstrap.csv)按工件整组有放回重抽 10,000 次，种子为 20261212。只重跑这部分和[同工件配对](results/stage2/within_objects.csv)时，另装 NumPy 即可。

```bash
python3 scripts/stage2/stage2_server_analysis.py --part proposal_b --out ../stage2-replay
```

## 在 Linux 服务器上重算

使用独立的新克隆。完整重算会写入该副本的 `results/`。受数据使用条件和文件体积限制，仓库不分发 Real-IAD 原图与标注、训练权重、`panels.npz` 或 `maps.npy`。原始记录中的 `/ssd/…` 是历史 Linux 路径，离线核验只读取仓库相对路径。

1. 准备官方数据根目录（含 `realiad_1024/` 和 `realiad_jsons/realiad_jsons/`），按 [环境记录](config/environments.json) 检出两个模型的代码版本并分别配置解释器。准备 DINOv2 骨干和原实验的 Dinomaly 第 50,000 步、INP-Former 第 200 轮权重。[原生指标记录](results/native_metric_reference.json)列出这两份权重的 SHA-256，导出前会核对。其他训练得到的权重不能保证复现本表。
2. 下列命令中，`DATA` 是数据根目录，`D_PY`、`I_PY` 是两个解释器，`D_CODE`、`I_CODE` 是模型仓库，`D_CKPT`、`I_CKPT` 是权重文件。将它们设为本机绝对路径。用 `nvidia-smi` 核实空闲设备后，把 `GPU_UUID` 设为一张空闲 RTX 3090 的完整 UUID。原实验限定物理 0 或 1，进程中映射为 `cuda:0`。依次执行两次样例导出，重建本机的 `reference/jobs.json`、逐图分数与每类 8 张配对样例。

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$D_PY" reference/export_samples.py dinomaly \
  --data-root "$DATA" --code "$D_CODE" --checkpoint "$D_CKPT"
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$I_PY" reference/export_samples.py inp \
  --data-root "$DATA" --code "$I_CODE" --checkpoint "$I_CKPT"
```

3. 生成表 1 的三套掩码，核对原生变换，补齐热图。随后在 CPU 上从数组重算表 2–4。`--recompute` 确保重新读取热图，避免沿用已有的指标文件。

```bash
export CUDA_VISIBLE_DEVICES=''
"$D_PY" scripts/prepare_masks.py
"$D_PY" scripts/verify_metrics.py --preflight
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$D_PY" scripts/export_maps.py dinomaly
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$I_PY" scripts/export_maps.py inp
"$D_PY" scripts/analyze_predictions.py --recompute
"$D_PY" scripts/verify_metrics.py
```

4. 先生成原案例画布，再运行排名交叉核验、表 5 分解、工件重抽样和图 1 绘制。输出目录放在仓库外。报告选用的是 `figures/figure1_label_proof_0088_0092.png`，其哈希见 [Stage 2 记录](results/stage2/stage2_results.json) 的 `figure.alternate_sha256`。`case_details.json` 保留早期案例，最终两例的记录在 `figure.rows`。原始脚本哈希对应实验时的版本，发布版调整了目录、设备及重算入口。

```bash
"$D_PY" scripts/case_figure.py
"$D_PY" scripts/stage2/stage2_server_analysis.py --data-root "$DATA" --out ../stage2-full
```

要单独核对历史指标实现，可在样例导出和掩码预检完成后，用 INP-Former 环境执行 `CUDA_VISIBLE_DEVICES='' "$I_PY" scripts/native_metric_reference.py`。该命令会更新本地的 `results/native_metric_reference.json`。16 张样例的 CPU 分箱结果只用于检查算法差异，原始全量结果见 `reference/native/`。

## 数据、代码与工具

- [Real-IAD](https://realiad4ad.github.io/Real-IAD/)（Wang 等，CVPR 2024）提供官方测试划分与标注，`toy` 3,775 张，`toy_brick` 3,770 张。
- [Dinomaly](https://github.com/guojiajeremy/Dinomaly)（Guo 等，CVPR 2025）与 [INP-Former](https://github.com/luow23/INP-Former)（Luo 等，CVPR 2025）使用作者代码和前期复现实验保存的权重。
- 评估脚本编写、统计复核、图表绘制与报告润色使用了 AI 编程助手 Codex 与 Antigravity。
