# 长尾甲骨文字识别

本项目使用 HUST-OBC 已释读单字，研究如何提升低频字的召回率，以及这一提升对总体准确率的影响。主实验以 ResNet-18 为基础，比较原分类头、预测期先验校正和最近类均值分类，并以 HOG + PCA + kNN 为传统基线。扩展实验考察训练期先验校正和前五候选字形重排。

在正式实验中，预测期先验校正将尾类平均召回从 73.99% 提升至 81.88%，总体准确率从 91.03% 降至 90.11%。实验协议、方法和进一步结果见 [Technical Report](docs/technical-report.pdf)。

## 安装

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

`requirements-local-lock.txt` 记录 Apple Silicon 上的 Python 3.9 实验环境。CUDA 训练使用 `requirements-gpu.txt`，并需要与主机驱动兼容的 PyTorch 安装。

## 数据准备

从 [HUST-OBC 作者仓库](https://github.com/Pengjie-W/HUST-OBC) 获取 `HUST-OBC.zip`，存到 `data/raw/HUST-OBC.zip`。在仓库根目录执行以下命令，解出已释读图像、检查重复样本，并生成三套分组划分。

```bash
python scripts/prepare_data.py
python scripts/check_data.py
for seed in 42 43 44; do
  python scripts/make_splits.py --split-seed "$seed" \
    --out-dir "data/meta/splits/split_s${seed}" --tail-max 20 --head-min 80
done
```

## 运行与测试

生成小规模集成样例后，可在 CPU 上检查数据加载、训练、评估和汇总代码。首次运行需要获取 torchvision 的 ResNet-18 预训练权重。

```bash
export TORCH_HOME="$PWD/data/cache/torch"
python -c 'from torchvision.models import ResNet18_Weights; ResNet18_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)'
python scripts/prepare_smoke.py
python -m pytest -q
```

运行 HOG + PCA + kNN 的验证集基线：

```bash
python scripts/run_baseline.py --config experiments/configs/baseline_hog.yaml --split-seed 42
```

正式实验配置在 `experiments/configs/`。正式训练入口会校验冻结协议中的源码哈希，部分扩展实验还依赖历史运行导出的特征和模型。复算论文结果需要原实验的冻结协议和对应产物。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/obc_lt/` | 数据处理、模型训练、分类决策、评估和分析 |
| `scripts/` | 数据准备、训练、评估和汇总命令 |
| `experiments/configs/` | 基线、短程测试和正式实验配置 |
| `experiments/extensions/` | 补充实验代码、配置和补丁 |
| `tests/` | 单元测试和集成测试 |
| `docs/technical-report.pdf` | 技术报告 |
