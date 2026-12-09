# 长尾甲骨文字识别 · Oracle Bone Character Recognition

本项目在 HUST-OBC 已释读单字数据集上研究如何提升低频字的召回率，并量化这种提升对总体准确率和常见字识别的影响。

## Research Motivation

在实验划分中，训练图像不超过 20 张的字约占全部类别的 **37%**，只占测试图像的约 **12%**。按图像计分的总体准确率容易掩盖这些字的漏认。研究围绕以下三个问题展开。

1. 固定 ResNet-18 的特征，只调整决策规则，能挽回多少低频字，又会损失多少常见字？
2. 在验证集尾类召回接近时，训练期校正与预测期校正会改错多少原本识别正确的字？
3. 用笔画方向与空间位置重排前五候选，收益落在哪些频段？

## Methodology

| 实验 | 方法 |
| --- | --- |
| 固定特征的决策比较 | 同一 ResNet-18 检查点分别使用原分类头、预测期先验校正和最近类均值。先验校正从每类 logit 中减去 `τ × log(训练类频率)`，按验证集平衡准确率选择 `τ`。最近类均值使用训练特征构建类别原型，按余弦相似度分类。 |
| 训练期与预测期校正 | 在交叉熵损失中加入对数先验，重新微调整个网络。对照使用同划分、同种子的普通模型。在验证集尾类召回达到训练期模型水平的校正强度中，选择总体准确率最高者，再在测试集比较救回与误改。 |
| 前五候选字形重排 | 对预测期校正后的前五候选，用训练图像构建 HOG 类别模板，以余弦相似度调整候选分数。比较保留方向和位置的空间 HOG 与仅保留方向统计的 HOG。 |
| 传统基线 | 在训练集拟合 HOG + PCA + kNN，验证集选择 PCA 维数与近邻数，每个划分评估一次。 |

## Experimental Setup

| 项目 | 设置 |
| --- | --- |
| 数据 | HUST-OBC 已释读单字。精确重复与近重复图像按组划分，剔除不足三组的类别后，纳入 **76,870 张图像、1,466 类**。 |
| 划分与重复 | 训练、验证、测试的目标比例为 70/15/15，划分种子 42、43、44，每个划分使用训练种子 0、1、2，共 9 次主实验。 |
| 训练 | ImageNet 预训练 ResNet-18，输入 96 × 96，AdamW，学习率 3 × 10⁻⁴，权重衰减 10⁻⁴，批量 64，训练 60 轮。按验证集平衡准确率选取检查点。 |
| 频段 | 按各划分的训练图像数分组。头类 ≥80 张，中类 21–79 张，尾类 ≤20 张。 |
| 评价 | 总体准确率按图像计分，平衡准确率对全部类别的召回率等权平均，尾类召回仅对尾类等权平均。模型切换另统计错变对的救回数和对变错的误改数。 |

## Main Results

测试结果均以百分比表示。深度方法先在每个划分内平均三个训练种子，再对三个划分等权平均。各划分的波动见报告表 1。

| 方法 | 总体准确率 | 平衡准确率 | 头类召回 | 中类召回 | 尾类召回 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 原分类头 | **91.03** | 85.17 | **92.65** | **91.70** | 73.99 |
| 预测期先验校正 | 90.11 | **87.55** | 89.30 | 91.23 | **81.88** |
| 最近类均值 | 89.60 | 86.18 | 89.63 | 90.52 | 79.15 |
| HOG + PCA + kNN | 76.48 | 71.86 | 74.98 | 78.41 | 61.77 |

相对原分类头，预测期先验校正使尾类召回提高 **7.89 个百分点**，平衡准确率提高 **2.38 个百分点**，总体准确率下降 **0.92 个百分点**。

## Key Findings

- **先验校正的变化集中在头尾两端。** 9 次配对测试的尾类召回均提升，增幅为 5.48–10.63 个百分点。逐图统计中，尾类累计救回 602 次、误改 19 次，头类累计救回 15 次、误改 1,039 次。
- **总体准确率会掩盖模型切换中的误改。** 在 36 组配对中，训练期校正让原分类头答对的头中类样本更容易被改错，误改率比匹配的预测期对照高 1.34–3.47 个百分点。最高训练强度下，训练期模型的总体准确率高 0.09 个百分点，头中类误改率仍高 2.20 个百分点。
- **字形重排的总体收益来自头中类。** 保留方向和位置的空间 HOG 在九次测试中净增 329 次正确预测，其中尾类净减 6 次。仅用方向时尾类净增 13 次。两种描述在同一权重下产生的分数扰动幅度不同，因此这组实验无法单独确定位置信息的影响。

三套测试划分有重叠，九次运行共计 104,598 次预测，涉及 29,722 个不同图像路径。以上结论适用于本文的 1,466 类闭集识别设置。

## Reproduction

### 1. 安装依赖

```bash
git clone https://github.com/JoshuaZ16/oracle-bone-recognition.git
cd oracle-bone-recognition
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

Apple Silicon 的 Python 3.9 环境记录在 `requirements-local-lock.txt`。GPU 训练可参考 `requirements-gpu.txt`，并使用与主机 CUDA 驱动兼容的 PyTorch。

### 2. 获取数据并生成划分

将下载的 `HUST-OBC.zip` 保存到 `data/raw/HUST-OBC.zip`。脚本会提取已释读子集，生成图像清单和近重复分组，再按实验种子划分。[HUST-OBC 数据下载](https://github.com/Pengjie-W/HUST-OBC#hust-obc-dataset)

```bash
python scripts/prepare_data.py
python scripts/check_data.py
for seed in 42 43 44; do
  python scripts/make_splits.py --split-seed "$seed" \
    --out-dir "data/meta/splits/split_s${seed}" --tail-max 20 --head-min 80
done
```

### 3. 运行 CPU 检查或传统基线

CPU 流程从主训练集抽取小样例，用于检查训练、评估和汇总。样例每类只有两张训练图，评估所需的频段文件因此把样例标签全部列为尾类。首次运行会下载 torchvision 的 ResNet-18 预训练权重。

```bash
export TORCH_HOME="$PWD/data/cache/torch"
python -c 'from torchvision.models import ResNet18_Weights; ResNet18_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)'
python scripts/prepare_smoke.py
python - <<'PY'
import csv
import json
from pathlib import Path

smoke = Path("data/meta/smoke")
with (smoke / "split.csv").open() as table:
    labels = sorted({int(row["label"]) for row in csv.DictReader(table)})
groups = {"head": [], "medium": [], "tail": labels}
(smoke / "groups.json").write_text(json.dumps(groups), encoding="utf-8")
PY
python -m pytest -q
```

使用完整划分可运行 HOG + PCA + kNN 的验证集基线。

```bash
python scripts/run_baseline.py --config experiments/configs/baseline_hog.yaml --split-seed 42
```

公开仓库提供数据处理、模型训练、评估代码和实验配置。论文主表的完整复算还需要与原实验冻结协议匹配的源码版本、模型检查点和导出的预测。补充实验还使用训练特征和已冻结的比较配置。[正式训练配置](experiments/configs/resnet18_main_v2.yaml) · [补充实验代码](experiments/extensions/)

## Paper / Technical Report

张家豪，《长尾甲骨文字识别中的先验校正与字形重排——少见字召回的收益与代价》。报告包含完整方法、配对结果、字形案例和局限讨论。[阅读技术报告（PDF）](docs/technical-report.pdf)
