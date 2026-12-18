# 口罩佩戴状态识别：特征表示、模型结构与注意力机制研究

**作者：檀柔、葛纳**  
**学院：数学学院（珠海）**

## 项目简介

本项目面向口罩佩戴状态五分类任务，研究人工特征表示、传统分类器、神经网络模型及注意力机制对分类性能的影响。类别包括正确佩戴、只遮住下巴、只遮住嘴巴和下巴、只遮住鼻子和嘴巴以及未佩戴口罩。

项目采用由特征表示对照、分类器比较、卷积网络比较和多随机种子重复验证组成的实验设计。评价指标包括 Accuracy、Macro-F1、Balanced Accuracy 和逐类别 Recall。

## 研究方法

### 1. 特征表示对照
比较 HOG、LBP、HOG+LBP，以及加入 Hu 矩、DCT 和小波特征后的表示方法。

### 2. 分类器比较
在 HOG+LBP 特征输入下比较 SVM、决策树、随机森林、AdaBoost、KNN 和 MLP。

### 3. 深度模型与注意力机制
比较 MobileNetV2 与加入 CBAM 通道和空间注意力模块后的模型。

### 4. 多随机种子重复验证
在固定分层抽样数据上，使用随机种子 42、123、2025 进行重复实验。SVM 包含三种特征条件，每种三个种子；MLP、MobileNetV2 和 MobileNetV2+CBAM 各运行三个种子，共 18 组运行。

## 数据集

数据集包含五类图像。数据整理后共统计 12,724 张图像，类别分布如下：

| 类别 | 图像数量 |
|---|---:|
| 正确佩戴（`mask_correct`） | 3,322 |
| 只遮下巴（`mask_chin`） | 324 |
| 嘴巴与下巴（`mask_mouth_chin`） | 4,764 |
| 鼻子与嘴巴（`mask_nose_mouth`） | 478 |
| 未佩戴（`no_mask`） | 3,836 |
| **合计** | **12,724** |

重复验证实验按类别比例抽取 5,000 张图像，抽样随机种子为 2026。每个训练随机种子下，数据按 70%/15%/15% 划分为训练集、验证集和测试集。

**原始图片不随仓库上传。** 请按照 [`dataset/README.md`](dataset/README.md) 获取并放置数据，遵守数据集来源的许可和引用要求。

## 主要实验结果

下表为三个随机种子重复实验的均值 ± 样本标准差。

| 方法 | Accuracy | Macro-F1 |
|---|---:|---:|
| SVM-HOG | 0.9613 ± 0.0119 | 0.9269 ± 0.0204 |
| SVM-LBP | 0.5356 ± 0.0100 | 0.4360 ± 0.0169 |
| SVM-HOG+LBP | 0.9658 ± 0.0124 | 0.9304 ± 0.0195 |
| MLP | 0.9636 ± 0.0102 | 0.9350 ± 0.0184 |
| MobileNetV2 | 0.9862 ± 0.0015 | 0.9572 ± 0.0047 |
| MobileNetV2+CBAM | 0.9858 ± 0.0020 | 0.9578 ± 0.0049 |

完整指标、逐类 Recall、抽样清单和三个随机种子的数据划分见 [`results/`](results/)。

## 环境配置

建议使用 Python 3.12。Windows PowerShell 中从仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 运行实验

先进行快速流程检查（仅用于检查代码，不作为正式实验结果）：

```powershell
python code/run_experiments.py --quick
```

快速检查通过后运行正式实验：

```powershell
python code/run_experiments.py
```

首次运行 MobileNetV2 特征提取时，需要下载 ImageNet 预训练权重。实验采用冻结的 MobileNetV2 骨干，重复训练分类头；CBAM 条件下同时训练注意力模块。

运行结果默认写入仓库根目录的 `results_seed_runs/`。

## 仓库目录

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── code/
│   ├── run_experiments.py
│   ├── README.md
│   └── models/
│       ├── svm_classifier.py
│       ├── mobilenetv2_classifier.py
│       └── mobilenetv2_cbam.py
├── dataset/
│   └── README.md
├── report/
│   ├── research_report.pdf
│   └── research_report.tex
├── results/
│   ├── tables/
│   ├── figures/
│   ├── data_splits/
│   ├── sample_manifest.csv
│   └── experiment_config.json
├── presentation/
└── docs/
```

## 结果文件说明

- `results/tables/feature_ablation.csv`：特征表示对照结果；
- `results/tables/classifier_comparison.csv`：分类器比较结果；
- `results/tables/cnn_attention_comparison.csv`：MobileNetV2 与 CBAM 对照结果；
- `results/tables/seed_results.csv`：每个随机种子下的单次结果；
- `results/tables/summary_mean_std.csv`：均值和标准差；
- `results/tables/per_class_recall_mean_std.csv`：逐类别 Recall 汇总；
- `results/data_splits/`：三个随机种子对应的数据划分记录；
- `results/figures/`：实验图表。

## 实验说明

不同实验组的数据划分和测试样本规模可能不同，因此各组结果分别报告，不将不同实验组的指标直接合并计算。重复验证实验中的 CNN 使用冻结的 ImageNet 预训练骨干，结论适用于当前数据集、抽样规模和训练设置。

## 参考文献

相关方法文献列于 [`report/research_report.pdf`](report/research_report.pdf) 的参考文献部分。
